#include "LoopDependence.h"
#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include <array>

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace mlir::triton::gpu {
namespace {
// The host assigns distinct positive ids to disjoint
// components of backing storage at binding time. Unknown roots fail closed.
static Value stripAddress(Value ptr) {
  while (auto *def = ptr.getDefiningOp()) {
    if (!isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp,
             tt::ReshapeOp, ttg::ConvertLayoutOp>(def))
      break;
    ptr = def->getOperand(0);
  }
  return ptr;
}

static int64_t storageRegion(Value ptr, scf::ForOp loop) {
  auto arg = dyn_cast<BlockArgument>(stripAddress(ptr));
  if (!arg)
    return 0;
  if (arg.getOwner() == loop.getBody()) {
    if (!arg.getArgNumber())
      return 0;
    unsigned idx = arg.getArgNumber() - 1;
    if (stripAddress(loop.getYieldedValues()[idx]) != arg)
      return 0;
    arg = dyn_cast<BlockArgument>(stripAddress(loop.getInitArgs()[idx]));
    if (!arg)
      return 0;
  }
  auto fn = dyn_cast<tt::FuncOp>(arg.getOwner()->getParentOp());
  if (!fn || arg.getOwner() != &fn.getBody().front())
    return 0;
  auto region = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                 "tt.experiment_region");
  return region ? region.getInt() : 0;
}

// Private-state promotion admits one store and pure reductions only.
static bool singleWriter(scf::ForOp loop, int64_t &write) {
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      auto id = storageRegion(load.getPtr(), loop);
      if (load.getIsVolatile() || id <= 0)
        return false;

    } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
      if (write)
        return false;
      write = storageRegion(store.getPtr(), loop);
      if (write <= 0)
        return false;
    } else if (auto reduction = dyn_cast<tt::ReduceOp>(op)) {
      for (Operation &combiner :
           reduction->getRegion(0).front().without_terminator())
        if (combiner.getName().getDialectNamespace() != "arith" ||
            !isMemoryEffectFree(&combiner))
          return false;
    } else if (op.getNumRegions() || !isMemoryEffectFree(&op) ||
               !(isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp,
                     tt::ExpandDimsOp, tt::ReshapeOp, tt::MakeRangeOp,
                     ttg::ConvertLayoutOp>(op) ||
                 op.getName().getDialectNamespace() == "arith" ||
                 op.getName().getDialectNamespace() == "math")) {
      return false;
    }
  }
  return write > 0;
}

// Follow addresses, masks and fallback values, including loop backedges. A
// read-only gather can still pull a state read earlier through its index.
static bool needsInLoopLoad(tt::LoadOp load, scf::ForOp loop) {
  SmallVector<Value> worklist(load->getOperands());
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (arg.getOwner() == loop.getBody() && arg.getArgNumber())
        worklist.push_back(loop.getYieldedValues()[arg.getArgNumber() - 1]);
      continue;
    }
    Operation *def = value.getDefiningOp();
    if (def->getBlock() != loop.getBody())
      continue;
    if (isa<tt::LoadOp>(def))
      return true;
    llvm::append_range(worklist, def->getOperands());
  }
  return false;
}

// For the ordered mode, exclude any region written anywhere in the kernel
// from the read-only set. The binding contract also excludes external mutation,
// aliases via other virtual mappings and unmodelled cross-program protocols.
static bool collectWrites(scf::ForOp loop, DenseSet<int64_t> &writes) {
  auto fn = loop->getParentOfType<tt::FuncOp>();
  if (!fn ||
      ttg::TritonGPUDialect::getNumCTAs(loop->getParentOfType<ModuleOp>()) != 1)
    return false;
  return !fn.walk([&](Operation *op) {
              if (op->hasAttr(kWarpSpecializeAttrName))
                return WalkResult::interrupt();
              if (auto store = dyn_cast<tt::StoreOp>(op)) {
                auto region = storageRegion(store.getPtr(), loop);
                if (region <= 0)
                  return WalkResult::interrupt();
                writes.insert(region);
              } else if (auto load = dyn_cast<tt::LoadOp>(op)) {
                if (load.getIsVolatile())
                  return WalkResult::interrupt();
              } else if (!isa<tt::FuncOp, tt::ReturnOp, scf::ForOp, scf::IfOp,
                              scf::YieldOp, ttg::BarrierOp>(op) &&
                         (!isMemoryEffectFree(op) || op->getNumRegions())) {
                return WalkResult::interrupt();
              }
              return WalkResult::advance();
            }).wasInterrupted();
}

// Infer disjoint active tiles from the pointer and mask, without assuming
// independence for accesses through the same argument. Domain variables are
// [program x,y,z, induction variable, logical row, logical column]. A logical
// tensor coordinate is independent of the GPU layout that stores its values.
namespace tile_dependence {
using namespace mlir::presburger;
constexpr unsigned D = 6;
using Form = std::array<int64_t, D + 1>;
using Axes = SmallVector<int, 2>;

struct Footprint {
  scf::ForOp loop;
  Value root;
  Form lo{}, hi{};
  SmallVector<Form> predicates;
  unsigned budget = 512;

  // Accept only exact non-wrapping signed arithmetic. Restrict all forms to
  // signed 32-bit ranges (even after extension), so temporary products fit
  // int64_t and the bounds can be accumulated exactly in 128 bits.
  bool fits(const Form &v) const {
    __int128 min = v[D], max = v[D];
    for (unsigned i = 0; i < D; ++i) {
      if (v[i] < -INT32_MAX || v[i] > INT32_MAX)
        return false;
      min += v[i] * (v[i] >= 0 ? lo[i] : hi[i]);
      max += v[i] * (v[i] >= 0 ? hi[i] : lo[i]);
    }
    return v[D] >= -INT32_MAX && v[D] <= INT32_MAX && min >= -INT32_MAX &&
           max <= INT32_MAX;
  }

  // Map result coordinates back to the logical operand dimensions.
  static bool project(Operation *op, Axes &axes) {
    if (isa<tt::SplatOp>(op)) {
      axes.clear();
    } else if (auto expand = dyn_cast<tt::ExpandDimsOp>(op)) {
      if (expand.getAxis() >= axes.size())
        return false;
      axes.erase(axes.begin() + expand.getAxis());
    } else if (isa<tt::BroadcastOp>(op)) {
      auto src = cast<RankedTensorType>(op->getOperand(0).getType());
      if (src.getRank() != int64_t(axes.size()))
        return false;
      for (unsigned i = 0; i < axes.size(); ++i)
        if (src.getDimSize(i) == 1)
          axes[i] = -1;
    } else if (!isa<ttg::ConvertLayoutOp>(op)) {
      return false;
    }
    return true;
  }

  // Decompose an integer value, or an element offset relative to root.
  bool linear(Value v, Axes axes, Form &f) {
    if (!budget)
      return false;
    --budget;
    f = {};
    if (v == root)
      return true;
    Type type = getElementTypeOrSelf(v.getType());
    bool ptr = isa<tt::PointerType>(type);
    if (!ptr && !type.isInteger(32) && !type.isInteger(64))
      return false;
    if (v == loop.getInductionVar()) {
      f[3] = 1;
      return true;
    }
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (arg.getOwner() != loop->getBlock() || !type.isInteger(32))
        return false;
      auto fn = loop->getParentOfType<tt::FuncOp>();
      auto val = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                  "tt.experiment_scalar");
      if (!val || !val.getType().isInteger(32))
        return false;
      f[D] = val.getInt();
      return fits(f);
    }
    auto *op = v.getDefiningOp();
    if (!op)
      return false;
    if (auto pid = dyn_cast<tt::GetProgramIdOp>(op)) {
      f[pid.getAxisAsInt()] = 1;
    } else if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      if (axes.size() != 1 || range.getStart() != 0 ||
          range.getEnd() > INT32_MAX)
        return false;
      if (axes.front() >= 0)
        f[axes.front()] = 1;
    } else if (isa<arith::ConstantOp>(op)) {
      APInt value;
      if (!matchPattern(v, m_ConstantInt(&value)))
        return false;
      f[D] = value.getSExtValue();
    } else if (isa<arith::ExtSIOp>(op) || project(op, axes)) {
      return linear(op->getOperand(0), axes, f);
    } else if (isa<tt::AddPtrOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
                   arith::DivSIOp>(op)) {
      Form rhs;
      if (!linear(op->getOperand(0), axes, f) ||
          !linear(op->getOperand(1), axes, rhs))
        return false;
      if (isa<arith::MulIOp, arith::DivSIOp>(op)) {
        auto constant = [](const Form &a) {
          return llvm::all_of(ArrayRef<int64_t>(a.data(), D),
                              [](int64_t c) { return c == 0; });
        };
        if (isa<arith::DivSIOp>(op)) {
          if (!constant(f) || !constant(rhs) || rhs[D] <= 0)
            return false;
          f[D] /= rhs[D];
          return fits(f);
        }
        if (!constant(rhs))
          std::swap(f, rhs);
        if (!constant(rhs))
          return false;
        for (auto &x : f)
          x *= rhs[D];
      } else {
        int sign = isa<arith::SubIOp>(op) ? -1 : 1;
        for (unsigned i = 0; i <= D; ++i)
          f[i] += sign * rhs[i];
      }
    } else {
      return false;
    }
    return fits(f);
  }

  // Dropping an unsupported mask conjunct only enlarges the access domain.
  void constrain(Value mask, Axes axes) {
    if (!mask || !budget)
      return;
    --budget;
    auto *op = mask.getDefiningOp();
    if (!op)
      return;
    if (project(op, axes)) {
      constrain(op->getOperand(0), axes);
    } else if (auto both = dyn_cast<arith::AndIOp>(op)) {
      constrain(both.getLhs(), axes);
      constrain(both.getRhs(), axes);
    } else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      Form lhs, rhs;
      if (cmp.getPredicate() == arith::CmpIPredicate::slt &&
          linear(cmp.getLhs(), axes, lhs) && linear(cmp.getRhs(), axes, rhs)) {
        for (unsigned i = 0; i <= D; ++i)
          rhs[i] -= lhs[i];
        --rhs[D];
        predicates.push_back(rhs);
      }
    }
  }

  bool prove(Value ptr, Value mask, bool stationary) {
    auto fn = loop->getParentOfType<tt::FuncOp>();
    auto arg = dyn_cast<BlockArgument>(root);
    auto ty = dyn_cast<RankedTensorType>(ptr.getType());
    if (!fn || !arg || arg.getOwner() != &fn.getBody().front() ||
        loop->getBlock() != arg.getOwner() || !ty || ty.getRank() > 2 ||
        !isa<tt::PointerType>(arg.getType()))
      return false;
    auto fact = [&](StringRef key) -> int64_t {
      auto value = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), key);
      return value && value.getType().isInteger(32) ? value.getInt() : 0;
    };
    hi[0] = fact("tt.experiment_grid_x") - 1;
    hi[1] = fact("tt.experiment_grid_y") - 1;
    hi[2] = fact("tt.experiment_grid_z") - 1;
    int64_t elements = fact("tt.experiment_elements");
    if (elements <= 0 || hi[0] < 0 || hi[1] < 0 || hi[2] < 0)
      return false;
    if (stationary) {
      if (!loop.isDefinedOutsideOfLoop(ptr) ||
          (mask && !loop.isDefinedOutsideOfLoop(mask)))
        return false;
    } else {
      Form ub;
      if (!matchPattern(loop.getLowerBound(), m_One()) ||
          !matchPattern(loop.getStep(), m_One()) ||
          !loop.getUpperBound().getType().isInteger(32) ||
          !linear(loop.getUpperBound(), {}, ub) || ub[D] <= 1 ||
          !llvm::all_of(ArrayRef<int64_t>(ub.data(), D),
                        [](int64_t c) { return c == 0; }))
        return false;
      lo[3] = 1;
      hi[3] = ub[D] - 1;
    }
    Axes axes;
    for (int i = 0; i < ty.getRank(); ++i) {
      if (ty.getDimSize(i) <= 0 || ty.getDimSize(i) > INT32_MAX)
        return false;
      hi[i + 4] = ty.getDimSize(i) - 1;
      axes.push_back(i + 4);
    }
    Form offset;
    if (!linear(ptr, axes, offset))
      return false;
    constrain(mask, axes);

    IntegerPolyhedron domain(PresburgerSpace::getSetSpace(D));
    for (unsigned i = 0; i < D; ++i) {
      domain.addBound(BoundType::LB, i, lo[i]);
      domain.addBound(BoundType::UB, i, hi[i]);
    }
    for (auto &ineq : predicates)
      domain.addInequality(ineq);
    // All accessed elements must fit the bound allocation, even at tails.
    auto below = domain, above = domain;
    below.addBound(BoundType::UB, offset, -1);
    above.addBound(BoundType::LB, offset, elements);
    if (!below.isIntegerEmpty() || !above.isIntegerEmpty())
      return false;

    // Seek two distinct active tuples with equal addresses. Both copies
    // obey identical constraints, so testing one direction is sufficient.
    IntegerPolyhedron pair(PresburgerSpace::getSetSpace(2 * D));
    using Pair = std::array<int64_t, 2 * D + 1>;
    Pair equal{};
    for (unsigned i = 0; i < D; ++i) {
      equal[i] = offset[i];
      equal[D + i] = -offset[i];
    }
    pair.addEquality(equal);
    for (unsigned k : {0u, D}) {
      for (unsigned i = 0; i < D; ++i) {
        pair.addBound(BoundType::LB, k + i, lo[i]);
        pair.addBound(BoundType::UB, k + i, hi[i]);
      }
      for (const auto &pred : predicates) {
        Pair ineq{};
        std::copy_n(pred.begin(), D, ineq.begin() + k);
        ineq.back() = pred[D];
        pair.addInequality(ineq);
      }
    }
    for (unsigned i = 0; i < D; ++i) {
      if (hi[i] == lo[i])
        continue;
      auto collision = pair;
      Pair distinct{};
      distinct[i] = 1;
      distinct[i + D] = -1;
      distinct.back() = -1;
      collision.addInequality(distinct);
      if (!collision.isIntegerEmpty())
        return false;
    }
    return true;
  }
};

static bool injective(Value ptr, Value mask, scf::ForOp loop,
                      bool stationary = false) {
  Footprint access{loop, stripAddress(ptr), {}, {}, {}};
  return access.prove(ptr, mask, stationary);
}
} // namespace tile_dependence

// The default experimental path proves exclusive ownership from the
// active addresses. The forwarding-only control can instead take an
// explicit ownership certificate. Both still require exact SSA matches.
static bool forwardTile(scf::ForOp &loop, bool allowCertificate) {
  auto fn = loop->getParentOfType<tt::FuncOp>();
  if (!fn || !fn.getBody().hasOneBlock() ||
      loop->getBlock() != &fn.getBody().front() ||
      ttg::TritonGPUDialect::getNumCTAs(loop->getParentOfType<ModuleOp>()) !=
          1 ||
      loop.getNumRegionIterArgs() || loop->hasAttr(kNumStagesAttrName) ||
      loop->hasAttr(kWarpSpecializeAttrName) ||
      !matchPattern(loop.getStep(), m_One()))
    return false;

  // Checks the single ordinary store, all load origins and non-volatility,
  // and an allowlist of computations including pure arithmetic reductions.
  int64_t written = 0;
  if (!singleWriter(loop, written) || written <= 0)
    return false;

  tt::StoreOp init, update;
  for (Operation &op : fn.getBody().front()) {
    if (&op == loop.getOperation() || isa<tt::ReturnOp>(op))
      continue;
    if (auto store = dyn_cast<tt::StoreOp>(op)) {
      if (init || !store->isBeforeInBlock(loop.getOperation()))
        return false;
      init = store;
    } else if (op.getNumRegions() || !isMemoryEffectFree(&op) ||
               isa<tt::LoadOp>(op)) {
      // No other users of intermediate storage, nested control or fences.
      return false;
    }
  }
  if (!init)
    return false;
  auto arg = dyn_cast<BlockArgument>(stripAddress(init.getPtr()));
  if (!arg || arg.getOwner() != &fn.getBody().front() ||
      storageRegion(init.getPtr(), loop) != written)
    return false;
  auto owned = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                "tt.experiment_owned_tile");
  if ((!allowCertificate || !owned || owned.getInt() != 1) &&
      !tile_dependence::injective(init.getPtr(), init.getMask(), loop,
                                  /*stationary=*/true))
    return false;

  tt::LoadOp read;
  bool hasInput = false;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (storageRegion(load.getPtr(), loop) == written) {
        if (read)
          return false;
        read = load;
      } else {
        // Never advance even disjoint loads whose addresses, predicates or
        // fallback values depend on another load (in particular the state).
        if (needsInLoopLoad(load, loop))
          return false;
        hasInput = true;
      }
    } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
      update = store;
    }
  }
  if (!read || !update || !hasInput || !read->isBeforeInBlock(update) ||
      read.getPtr() != init.getPtr() || update.getPtr() != init.getPtr() ||
      read.getMask() != init.getMask() || update.getMask() != init.getMask() ||
      (read.getMask() && !read.getOther()) || read.getCachePolicyAttr() ||
      init.getCachePolicyAttr() || update.getCachePolicyAttr() ||
      init->hasAttr("ignore_cta") || update->hasAttr("ignore_cta"))
    return false;

  // Identical storage/value types and layouts. Preserve any explicit casts
  // already applied by the source before the store. No widening of state.
  auto ty = dyn_cast<RankedTensorType>(read.getResult().getType());
  if (!ty || !(ty.getElementType().isF32() || ty.getElementType().isF64()) ||
      init.getValue().getType() != ty || update.getValue().getType() != ty)
    return false;

  // All checks precede mutation. Splicing the body retains op handles.
  OpBuilder builder(loop);
  loop = mlir::addIterArgsToLoop(builder, loop, init.getValue());
  Value state = loop.getRegionIterArgs().front();
  if (read.getMask()) {
    builder.setInsertionPoint(read);
    state = arith::SelectOp::create(builder, read.getLoc(), read.getMask(),
                                    state, read.getOther());
  }
  read.getResult().replaceAllUsesWith(state);
  read.erase();
  mlir::appendToForOpYield(loop, {update.getValue()});
  update.erase();
  // Retain the initializer store as the single final store, so a zero-trip
  // loop still writes the original initializer with the original mask.
  init->moveAfter(loop.getOperation());
  init.getValueMutable().assign(loop.getResult(0));
  return true;
}

namespace row_forward {

// Both scalar i32 constants and dense splats occur in TTGIR.
static bool equals(Value value, int64_t n) {
  APInt bits;
  return value && matchPattern(value, m_ConstantInt(&bits)) &&
         bits.getBitWidth() == 32 && bits.getSExtValue() == n;
}

static bool syncAll(Operation *op) {
  auto barrier = dyn_cast<ttg::BarrierOp>(op);
  return barrier && barrier.getScope() == ttg::BarrierScope::CTA &&
         barrier.getAddrSpace() == ttg::AddrSpace::All;
}

// Decompose addptr(splat(row), lane) without crossing a layout conversion.
static bool address(Value ptr, Value &row, Value &lane) {
  auto add = ptr.getDefiningOp<tt::AddPtrOp>();
  if (!add)
    return false;
  auto splat = add.getPtr().getDefiningOp<tt::SplatOp>();
  if (!splat)
    return false;
  row = splat.getSrc();
  lane = add.getOffset();
  return true;
}

// Recognize the same row stride and exact IV relationship in both addresses.
static bool timeIndex(Value row, Value base, Value iv, int64_t width,
                      bool previous) {
  auto add = row.getDefiningOp<tt::AddPtrOp>();
  if (!add || add.getPtr() != base)
    return false;
  auto mul = add.getOffset().getDefiningOp<arith::MulIOp>();
  if (!mul || !equals(mul.getRhs(), width))
    return false;
  if (!previous)
    return mul.getLhs() == iv;
  auto sub = mul.getLhs().getDefiningOp<arith::SubIOp>();
  return sub && sub.getLhs() == iv && equals(sub.getRhs(), 1);
}

// Each active read must select a lane written by the same CTA. A masked
// gather still needs a well-defined index on *every* lane. Also require
// lane zero for invalid shifts, so no negative index can reach tt.gather.
static bool covered(Value index, Value mask, Value lanes, Value stored,
                    int64_t width) {
  if (index == lanes)
    return mask == stored;
  auto choose = index.getDefiningOp<arith::SelectOp>();
  if (!choose || !equals(choose.getFalseValue(), 0))
    return false;
  auto sub = choose.getTrueValue().getDefiningOp<arith::SubIOp>();
  auto cmp = choose.getCondition().getDefiningOp<arith::CmpIOp>();
  auto both = mask.getDefiningOp<arith::AndIOp>();
  if (!sub || sub.getLhs() != lanes || !cmp || cmp.getLhs() != lanes ||
      cmp.getPredicate() != arith::CmpIPredicate::sgt || !both)
    return false;
  APInt shift;
  if (!matchPattern(sub.getRhs(), m_ConstantInt(&shift)) ||
      shift.getBitWidth() != 32 || shift.getSExtValue() < 1 ||
      shift.getSExtValue() >= width ||
      !equals(cmp.getRhs(), shift.getSExtValue() - 1))
    return false;
  return (both.getLhs() == stored && both.getRhs() == cmp) ||
         (both.getRhs() == stored && both.getLhs() == cmp);
}

} // namespace row_forward

static bool forwardRows(scf::ForOp &loop, bool allowCertificate) {
  namespace rf = row_forward;
  auto fn = loop->getParentOfType<tt::FuncOp>();
  DenseSet<int64_t> writes;
  APInt upper;
  if (!fn || loop->getBlock() != &fn.getBody().front() ||
      loop.getNumRegionIterArgs() || loop->hasAttr(kNumStagesAttrName) ||
      loop->hasAttr(kWarpSpecializeAttrName) ||
      !rf::equals(loop.getLowerBound(), 1) || !rf::equals(loop.getStep(), 1) ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) ||
      upper.getBitWidth() != 32 || upper.getSExtValue() <= 1 ||
      !collectWrites(loop, writes))
    return false;

  tt::StoreOp next;
  unsigned barriers = 0;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions())
      return false;
    if (auto store = dyn_cast<tt::StoreOp>(op)) {
      if (next)
        return false;
      next = store;
    } else if (isa<ttg::BarrierOp>(op)) {
      if (!next || !rf::syncAll(&op))
        return false;
      ++barriers;
    }
  }
  if (!next || !next.getMask() || barriers != 1)
    return false;
  int64_t region = storageRegion(next.getPtr(), loop);
  auto root = dyn_cast<BlockArgument>(stripAddress(next.getPtr()));
  if (!root || region <= 0 || root.getOwner() != loop->getBlock())
    return false;

  // Width is inferred from the exact active-lane comparison. The generic
  // launch facts bound the largest address relative to this argument.
  auto limit = next.getMask().getDefiningOp<arith::CmpIOp>();
  APInt bound;
  if (!limit || limit.getPredicate() != arith::CmpIPredicate::slt ||
      !matchPattern(limit.getRhs(), m_ConstantInt(&bound)) ||
      bound.getBitWidth() != 32 || bound.getSExtValue() <= 0)
    return false;
  int64_t width = bound.getSExtValue();
  auto fact = [&](StringRef key) -> int64_t {
    auto attr = fn.getArgAttrOfType<IntegerAttr>(root.getArgNumber(), key);
    return attr && attr.getType().isInteger(32) ? attr.getInt() : 0;
  };
  int64_t batches = fact("tt.experiment_grid_x");
  int64_t times = upper.getSExtValue();
  if (!allowCertificate || batches) {
    if (batches < 1 || fact("tt.experiment_grid_y") != 1 ||
        fact("tt.experiment_grid_z") != 1 ||
        width * times > fact("tt.experiment_elements") / batches)
      return false;
  } else {
    // Original controlled-launch API also certifies the exact allocation.
    batches = fact("tt.experiment_batch_count");
    if (width != fact("tt.experiment_row_width") || batches <= 0 ||
        width * times > INT32_MAX / batches)
      return false;
  }

  // There must be one unconditional initialization before the loop and
  // exactly one recurrence store. Reject aliases and all other writes.
  tt::StoreOp init;
  if (fn.walk([&](tt::StoreOp store) {
          if (store == next || storageRegion(store.getPtr(), loop) != region)
            return WalkResult::advance();
          if (init || store->getBlock() != loop->getBlock() ||
              !store->isBeforeInBlock(loop))
            return WalkResult::interrupt();
          init = store;
          return WalkResult::advance();
        }).wasInterrupted() ||
      !init || !init.getMask())
    return false;
  bool synced = false;
  for (auto *op = init->getNextNode(); op != loop; op = op->getNextNode())
    synced |= rf::syncAll(op);
  if (!synced)
    return false;

  Value base, lanes, row, index;
  if (!rf::address(init.getPtr(), base, lanes) ||
      !rf::address(next.getPtr(), row, index) || limit.getLhs() != index ||
      !rf::timeIndex(row, base, loop.getInductionVar(), width, false))
    return false;
  auto add = base.getDefiningOp<tt::AddPtrOp>();
  if (!add || add.getPtr() != root)
    return false;
  auto slab = add.getOffset().getDefiningOp<arith::MulIOp>();
  if (!slab || !rf::equals(slab.getRhs(), times * width))
    return false;
  auto pid = slab.getLhs().getDefiningOp<tt::GetProgramIdOp>();
  if (!pid || pid.getAxis() != tt::ProgramIDDim::X)
    return false;

  // The coalescer can give stores a distinct blocked layout. Compare the
  // logical ranges and masks, not lane ownership by a particular thread.
  // A convert_layout is an identity on the logical tensor.
  auto range = lanes.getDefiningOp<tt::MakeRangeOp>();
  auto dest = index.getDefiningOp<tt::MakeRangeOp>();
  auto initLimit = init.getMask().getDefiningOp<arith::CmpIOp>();
  auto tile = dyn_cast<RankedTensorType>(init.getValue().getType());
  if (!range || !dest || range.getStart() != 0 || dest.getStart() != 0 ||
      range.getEnd() != dest.getEnd() || range.getEnd() < width ||
      range.getEnd() > INT32_MAX || !tile || tile.getRank() != 1 ||
      !tile.getElementType().isF32() || tile.getDimSize(0) != range.getEnd() ||
      !isa_and_nonnull<ttg::BlockedEncodingAttr>(tile.getEncoding()) ||
      !initLimit || initLimit.getPredicate() != arith::CmpIPredicate::slt ||
      initLimit.getLhs() != lanes || !rf::equals(initLimit.getRhs(), width))
    return false;
  Value produced = next.getValue();
  if (produced.getType() != tile) {
    auto cvt = produced.getDefiningOp<ttg::ConvertLayoutOp>();
    if (!cvt || cvt.getSrc().getType() != tile)
      return false;
    produced = cvt.getSrc();
  }

  SmallVector<std::pair<tt::LoadOp, Value>> reads;
  for (auto load : loop.getBody()->getOps<tt::LoadOp>()) {
    auto id = storageRegion(load.getPtr(), loop);
    if (id <= 0)
      return false;
    if (id != region)
      continue;
    if (!load->isBeforeInBlock(next) || !load.getMask() || !load.getOther() ||
        load.getType() != tile || !rf::address(load.getPtr(), row, index) ||
        !rf::timeIndex(row, base, loop.getInductionVar(), width, true) ||
        !rf::covered(index, load.getMask(), lanes, init.getMask(), width))
      return false;
    reads.emplace_back(load, index);
  }
  if (reads.empty())
    return false;

  OpBuilder builder(loop);
  loop = addIterArgsToLoop(builder, loop, {init.getValue()});
  Value carry = loop.getRegionIterArgs().front();
  loop.getBody()->getTerminator()->setOperands(ValueRange{produced});
  for (auto [load, lane] : reads) {
    builder.setInsertionPoint(load);
    Value value = carry;
    if (lane != lanes)
      value = tt::GatherOp::create(builder, load.getLoc(), tile, carry, lane,
                                   /*axis=*/0u);
    value = arith::SelectOp::create(builder, load.getLoc(), load.getMask(),
                                    value, load.getOther());
    load.getResult().replaceAllUsesWith(value);
    load.erase();
  }
  return true;
}

// Call after forwardRows. Check nonemptiness and every memory fact again.
// Loads are moved as-is, including all original masks and fallback values.
static void hoistRowInputs(scf::ForOp loop) {
  APInt upper;
  DenseSet<int64_t> writes;
  if (!row_forward::equals(loop.getLowerBound(), 1) ||
      !row_forward::equals(loop.getStep(), 1) ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) ||
      upper.getBitWidth() != 32 || upper.getSExtValue() <= 1 ||
      !collectWrites(loop, writes))
    return;
  for (Operation &op : llvm::make_early_inc_range(*loop.getBody())) {
    if (!llvm::all_of(op.getOperands(),
                      [&](Value v) { return loop.isDefinedOutsideOfLoop(v); }))
      continue;
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      int64_t id = storageRegion(load.getPtr(), loop);
      if (id <= 0 || writes.contains(id) || load.getIsVolatile())
        continue;
    } else if (!isa<arith::CmpIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp>(
                   op)) {
      continue;
    }
    op.moveBefore(loop);
  }
}

// Expose independent reads in a
// small unrolled group, while retaining source order for every state update.
// The launch contract requires non-negative trip counts and valid indexing.
static bool groupReads(scf::ForOp loop, unsigned factor, bool forwarded,
                       bool analyze) {
  DenseSet<int64_t> writes;
  unsigned stores = 0;
  if (factor < 1 || factor > 16 ||
      (loop.getNumRegionIterArgs() && !forwarded) ||
      loop->hasAttr(kNumStagesAttrName) ||
      loop->hasAttr(kWarpSpecializeAttrName) ||
      !matchPattern(loop.getStep(), m_One()))
    return false;
  {
    if (!matchPattern(loop.getLowerBound(), m_One()) ||
        !collectWrites(loop, writes))
      return false;
    unsigned barriers = 0;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (isa<ttg::BarrierOp>(op)) {
        if (!row_forward::syncAll(&op))
          return false;
        ++barriers;
      } else if (isa<tt::StoreOp>(op))
        ++stores;
      else if (auto load = dyn_cast<tt::LoadOp>(op)) {
        if (storageRegion(load.getPtr(), loop) <= 0)
          return false;
      } else if (!(isa<tt::AddPtrOp, tt::SplatOp, tt::BroadcastOp,
                       tt::ExpandDimsOp, tt::ReshapeOp, tt::MakeRangeOp,
                       ttg::ConvertLayoutOp>(op) ||
                   (forwarded && isa<tt::GatherOp>(op)) ||
                   op.getName().getDialectNamespace() == "arith" ||
                   op.getName().getDialectNamespace() == "math"))
        return false;
    }
    if (barriers != 1 || !stores)
      return false;
  }
  bool disjoint = false;
  if (analyze && stores == 1) {
    auto store = *loop.getBody()->getOps<tt::StoreOp>().begin();
    disjoint =
        tile_dependence::injective(store.getPtr(), store.getMask(), loop);
  }
  auto canGroup = [&](tt::LoadOp load, scf::ForOp scope) {
    int64_t id = storageRegion(load.getPtr(), scope);
    if (id <= 0 || needsInLoopLoad(load, scope) ||
        scope.isDefinedOutsideOfLoop(load.getPtr()))
      return false;
    if (!writes.contains(id))
      return true;
    if (analyze) {
      if (!disjoint)
        return false;
      // Each unrolled iteration has one store. A read of that exact tile
      // before the store cannot see an earlier iteration's write.
      for (auto *op = load->getNextNode(); op; op = op->getNextNode())
        if (auto store = dyn_cast<tt::StoreOp>(op))
          return store.getPtr() == load.getPtr() &&
                 store.getMask() == load.getMask();
      return false;
    }
    return false;
  };
  bool hasStream = false, hasState = forwarded;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions())
      return false;
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      hasStream |= canGroup(load, loop);
      hasState |= writes.contains(storageRegion(load.getPtr(), loop));
    }
  }
  if (!hasStream || !hasState)
    return false;

  scf::ForOp main = loop;
  if (factor > 1) {
    auto unrolled =
        loopUnrollByFactor(loop, factor, nullptr,
                           /*shouldPromoteIfSingleIteration=*/false);
    if (failed(unrolled))
      return false;
    if (!unrolled->mainLoopOp)
      return true;
    main = *unrolled->mainLoopOp;
  }
  Block *body = main.getBody();
  DenseSet<Operation *> early;
  SmallVector<Operation *> worklist;
  for (Operation &op : body->without_terminator())
    if (auto load = dyn_cast<tt::LoadOp>(op); load && canGroup(load, main))
      worklist.push_back(&op);

  // Include the pure address arithmetic and masks, preserving their order.
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (!early.insert(op).second)
      continue;
    for (Value operand : op->getOperands())
      if (auto *def = operand.getDefiningOp(); def && def->getBlock() == body)
        worklist.push_back(def);
  }
  Operation *anchor = nullptr;
  for (Operation &op : llvm::make_early_inc_range(*body)) {
    if (!early.contains(&op)) {
      if (!anchor)
        anchor = &op;
    } else if (anchor) {
      op.moveBefore(anchor);
    }
  }
  return true;
}

} // namespace

bool scheduleMemoryLoop(scf::ForOp &loop, int numStages, StringRef mode) {
  // Keep all experimental behavior opt-in. The caller ensures ordinary,
  // valid accesses, nonnegative trip counts and no hidden synchronization
  // or alternative mappings. The mode is part of Triton's compilation key.
  bool single = mode == "forward";
  bool automatic = mode.consume_front("auto.");
  bool licm = automatic || mode.consume_front("rowslicm.");
  bool rows = licm || mode.consume_front("rows.");
  bool analyze = automatic || mode.consume_front("analyze.");
  bool grouped = rows || analyze || mode.consume_front("ordered.");
  unsigned factor = 0;
  if (!single &&
      (!grouped || mode.getAsInteger(10, factor) || factor < 1 || factor > 16))
    return false;
  if (rows && forwardRows(loop, /*allowCertificate=*/!automatic)) {
    if (licm)
      hoistRowInputs(loop);
    if (factor > 1)
      groupReads(loop, factor, /*forwarded=*/true, /*analyze=*/false);
    return true;
  }
  if (grouped && (!rows || automatic) &&
      groupReads(loop, factor, /*forwarded=*/false, analyze))
    return true;
  // Promotion leaves only independent inputs. Use the ordinary non-dot
  // pipeline on those inputs after removing the in-loop store.
  if ((single || automatic) && forwardTile(loop, /*allowCertificate=*/single))
    loop->setAttr(
        kNumStagesAttrName,
        IntegerAttr::get(IntegerType::get(loop.getContext(), 32), numStages));
  return false;
}

} // namespace mlir::triton::gpu
