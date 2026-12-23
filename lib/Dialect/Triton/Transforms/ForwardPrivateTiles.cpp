// Opt-in TTIR experiment. Invocation must be race free, with ordinary flat
// memory, no aliasing virtual mappings and one CTA per program. The caller
// must establish any experimental argument contracts it supplies. A nonzero
// grid-x is a launch specialization, valid only for that exact x dimension.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "triton/Analysis/GlobalMemoryEffects.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include <algorithm>
#include <cstdint>
#include <optional>

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONFORWARDPRIVATETILES
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

namespace {
// An injective contiguous range, relative to a common scalar SSA pointer.
// Track only live elements, since adjacent padded vectors can overlap in
// their inactive tails. Only one constant i32 pointer displacement is peeled.
struct Slice {
  Value origin;
  int64_t start;
  int64_t end;
};

std::optional<Slice> describe(Value ptr, Value mask) {
  auto add = ptr.getDefiningOp<AddPtrOp>();
  if (!add)
    return {};
  auto splat = add.getPtr().getDefiningOp<SplatOp>();
  auto range = add.getOffset().getDefiningOp<MakeRangeOp>();
  if (!splat || !range || range.getStart() != 0 || range.getEnd() <= 0)
    return {};
  Value base = splat.getSrc();
  auto ty = dyn_cast<PointerType>(base.getType());
  if (!ty || ty.getAddressSpace() != PtrAddrSpace::Global ||
      !ty.getPointeeType().isIntOrFloat())
    return {};
  unsigned bits = ty.getPointeeType().getIntOrFloatBitWidth();
  if (bits != 16 && bits != 32 && bits != 64)
    return {};
  int64_t count = range.getEnd();
  if (mask) {
    auto cmp = mask.getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        cmp.getLhs() != add.getOffset())
      return {};
    auto c = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
    if (!c)
      return {};
    auto limit = dyn_cast<DenseIntElementsAttr>(c.getValue());
    if (!limit || !limit.isSplat() || !limit.getElementType().isInteger(32))
      return {};
    count = std::min(count, limit.getSplatValue<APInt>().getSExtValue());
    if (count <= 0)
      return {};
  }
  int64_t start = 0;
  if (auto shift = base.getDefiningOp<AddPtrOp>()) {
    if (auto c = shift.getOffset().getDefiningOp<arith::ConstantIntOp>()) {
      if (!c.getType().isInteger(32))
        return {};
      start = c.value();
      base = shift.getPtr();
    }
  }
  return Slice{base, start, start + count};
}

// Only flat TTIR and pure reductions. The loop variant retains each original
// store and CTA barrier, and also permits pure elementwise math calls.
bool eligibleBlock(Block &block, scf::ForOp loop) {
  for (auto &op : block) {
    if (loop && (&op == loop || isa<gpu::BarrierOp, scf::YieldOp>(op)))
      continue;
    if (auto ext = dyn_cast<ExternElementwiseOp>(op);
        loop && ext && ext.getPure())
      continue;
    if (auto reduce = dyn_cast<ReduceOp>(op)) {
      if (!llvm::hasSingleElement(reduce.getRegion()))
        return false;
      for (auto &nested : reduce.getRegion().front())
        if (nested.getNumRegions() ||
            (!isa<ReduceReturnOp>(nested) &&
             nested.getName().getDialectNamespace() != "arith") ||
            !isMemoryEffectFree(&nested))
          return false;
    } else if (op.getNumRegions() || op.getNumSuccessors() ||
               (!isa<LoadOp, StoreOp, ReturnOp, MakeRangeOp, GetProgramIdOp,
                     GetNumProgramsOp, AddPtrOp, SplatOp, BroadcastOp,
                     ExpandDimsOp>(op) &&
                (op.getName().getDialectNamespace() != "arith" &&
                 op.getName().getDialectNamespace() != "math"))) {
      return false;
    }
  }
  return true;
}

bool eligible(FuncOp fn, scf::ForOp loop = {}) {
  if (!fn.isPublic() || !llvm::hasSingleElement(fn.getBody()) ||
      !GlobalMemoryEffects::hasOnlyOrdinaryEffects(fn, bool(loop)))
    return false;
  auto uses = SymbolTable::getSymbolUses(fn, fn->getParentOp());
  return uses && uses->empty() && eligibleBlock(fn.getBody().front(), loop) &&
         (!loop || eligibleBlock(*loop.getBody(), loop));
}

// For a complete set of P >= 3 programs, two densely written arrays with
// unequal row sizes are disjoint under DRF. Say the smaller rows start at S
// with width W and the larger at X with width B. If S < X and they overlap,
// some positive-ID small row touches large row zero. Otherwise, small row
// zero must fit in large row zero, so S-X <= B-W. The last small row would
// start at or before X+B+(P-2)W < X+(P-1)B, in a different program's row.
// Neither argument allows holes. Compute coverage before eliminating stores.
using Rows = DenseMap<Value, int64_t>;
Rows findCompleteRows(FuncOp fn, unsigned gridX) {
  Rows rows;
  if (gridX < 3)
    return rows;
  DenseMap<Value, SmallVector<std::pair<int64_t, int64_t>>> coverage;
  for (auto store : fn.getBody().front().getOps<StoreOp>()) {
    auto part = describe(store.getPtr(), store.getMask());
    if (part && part->start >= 0)
      coverage[part->origin].emplace_back(part->start, part->end);
  }
  for (auto &[origin, spans] : coverage) {
    auto add = origin.getDefiningOp<AddPtrOp>();
    if (!add || !isa<BlockArgument>(add.getPtr()))
      continue;
    auto mul = add.getOffset().getDefiningOp<arith::MulIOp>();
    if (!mul || !mul.getType().isInteger(32))
      continue;
    auto pid = mul.getLhs().getDefiningOp<GetProgramIdOp>();
    auto stride = mul.getRhs().getDefiningOp<arith::ConstantIntOp>();
    if (!pid || pid.getAxis() != ProgramIDDim::X || !stride ||
        stride.value() <= 0 || stride.value() * int64_t(gridX) > INT32_MAX)
      continue;
    int64_t width = stride.value(), end = 0;
    llvm::sort(spans);
    for (auto [lo, hi] : spans) {
      if (lo > end)
        break;
      end = std::max(end, hi);
    }
    if (end >= width)
      rows[origin] = width;
  }
  return rows;
}

int64_t coveredBytes(const Rows &rows, const Slice &part) {
  int64_t width = rows.lookup(part.origin);
  if (part.start < 0 || part.end > width)
    return 0;
  auto ptr = cast<PointerType>(part.origin.getType());
  return width * (ptr.getPointeeType().getIntOrFloatBitWidth() / 8);
}

struct Entry {
  StoreOp store;
  Slice slice;
  bool observed;
};

void forward(FuncOp fn, bool intervals, bool eraseStores, unsigned gridX) {
  if (!eligible(fn))
    return;
  GlobalMemoryEffects effects(fn);
  const Rows rows = findCompleteRows(fn, gridX);
  SmallVector<Entry> live;
  for (auto &op : llvm::make_early_inc_range(fn.getBody().front())) {
    auto read = dyn_cast<LoadOp>(op);
    auto write = dyn_cast<StoreOp>(op);
    if (!read && !write)
      continue;
    Value ptr = read ? read.getPtr() : write.getPtr();
    Value mask = read ? read.getMask() : write.getMask();
    auto slice = describe(ptr, mask);
    auto matches = [&](Entry &e) {
      return e.store.getPtr() == ptr && e.store.getMask() == mask;
    };
    auto disjoint = [&](Entry &e) {
      if (intervals && slice && slice->origin == e.slice.origin)
        return slice->end <= e.slice.start || e.slice.end <= slice->start;
      if (slice && !rows.empty()) {
        auto x = coveredBytes(rows, e.slice), y = coveredBytes(rows, *slice);
        if (x && y && x != y)
          return true;
      }
      return !effects.mayAlias(e.store.getPtr(), ptr);
    };
    if (read) {
      auto it = llvm::find_if(live, matches);
      if (it != live.end() && (!mask || read.getOther()) &&
          it->store.getValue().getType() == read.getType()) {
        Value value = it->store.getValue();
        if (mask) {
          OpBuilder builder(read);
          value = arith::SelectOp::create(builder, read.getLoc(), mask, value,
                                          read.getOther());
        }
        read.getResult().replaceAllUsesWith(value);
        read.erase();
      } else {
        // A surviving load may observe an earlier store, even if that store
        // will be completely overwritten later. It does not change memory.
        for (Entry &e : live)
          if (!disjoint(e))
            e.observed = true;
      }
      continue;
    }
    // DRF excludes observers in other unordered programs. Locally, a later
    // exact overwrite makes an unobserved store dead. Any other possibly
    // overlapping store kills availability, even on partial overlap.
    llvm::erase_if(live, [&](Entry &e) {
      if (disjoint(e))
        return false;
      if (eraseStores && !e.observed && matches(e))
        e.store.erase();
      return true;
    });
    if (slice)
      live.push_back({write, *slice, false});
  }
}

// An iteration of a signed scf.for necessarily satisfies iv < upper.
// Recognize a fixed mask even if the frontend also tests this condition
// inside a scalar conjunction underneath a splat.
bool sameMask(Value inner, Value outer, scf::ForOp loop, unsigned depth = 8) {
  if (inner == outer)
    return true;
  if (!depth || !inner || !outer || inner.getType() != outer.getType())
    return false;
  if (auto s = inner.getDefiningOp<SplatOp>()) {
    auto t = outer.getDefiningOp<SplatOp>();
    return t && sameMask(s.getSrc(), t.getSrc(), loop, depth - 1);
  }
  auto a = inner.getDefiningOp<arith::AndIOp>();
  if (!a)
    return false;
  auto isEntry = [&](Value value) {
    auto test = value.getDefiningOp<arith::CmpIOp>();
    return test && test.getPredicate() == arith::CmpIPredicate::slt &&
           test.getLhs() == loop.getInductionVar() &&
           test.getRhs() == loop.getUpperBound();
  };
  if (isEntry(a.getRhs()))
    return sameMask(a.getLhs(), outer, loop, depth - 1);
  if (isEntry(a.getLhs()))
    return sameMask(a.getRhs(), outer, loop, depth - 1);
  auto b = outer.getDefiningOp<arith::AndIOp>();
  return b && sameMask(a.getLhs(), b.getLhs(), loop, depth - 1) &&
         sameMask(a.getRhs(), b.getRhs(), loop, depth - 1);
}

// Keep all writes and barriers in place. A write after the read and before
// the exact overwrite can alias: the next read only sees that overwrite.
// Across the backedge, however, any unproven clobber blocks forwarding.
void forwardLoop(FuncOp fn, scf::ForOp loop) {
  if (loop.getNumResults() || loop.getUnsignedCmp() ||
      !loop.getStep().getType().isInteger(32) ||
      !loop->getDiscardableAttrs().empty() || !eligible(fn, loop))
    return;
  auto last = dyn_cast_if_present<LoadOp>(loop->getNextNode());
  if (!last || !describe(last.getPtr(), {}))
    return;
  auto ptr = last.getPtr(), mask = last.getMask(), fill = last.getOther();
  if (mask && (!fill || !loop.isDefinedOutsideOfLoop(fill)))
    return;
  GlobalMemoryEffects effects(fn);
  StoreOp init, write;
  LoadOp read;
  for (auto *op = loop->getPrevNode(); op; op = op->getPrevNode()) {
    auto store = dyn_cast<StoreOp>(op);
    if (!store || !effects.mayAlias(ptr, store.getPtr()))
      continue;
    init = store;
    break;
  }
  if (!init || init.getPtr() != ptr || init.getMask() != mask ||
      init.getValue().getType() != last.getType())
    return;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (auto load = dyn_cast<LoadOp>(op); load && load.getPtr() == ptr) {
      if (read || write || load.getOther() != fill ||
          load.getType() != last.getType() ||
          !sameMask(load.getMask(), mask, loop))
        return;
      read = load;
    }
    auto store = dyn_cast<StoreOp>(op);
    if (!store || !effects.mayAlias(ptr, store.getPtr()))
      continue;
    if (!read)
      return;
    // Remember the LAST possibly aliasing store, including partial stores.
    write = store;
  }
  if (!write || write.getPtr() != ptr ||
      write.getValue().getType() != last.getType() ||
      write.getMask() != read.getMask())
    return;
  OpBuilder b(loop);
  auto padded = [&](Value active, Value value) -> Value {
    if (!active)
      return value;
    return arith::SelectOp::create(b, loop.getLoc(), active, value, fill);
  };
  Value seed = padded(mask, init.getValue());
  auto carried = scf::ForOp::create(b, loop.getLoc(), loop.getLowerBound(),
                                    loop.getUpperBound(), loop.getStep(),
                                    ValueRange{seed});
  b.setInsertionPointToStart(carried.getBody());
  IRMapping map;
  map.map(loop.getInductionVar(), carried.getInductionVar());
  map.map(read.getResult(), carried.getRegionIterArg(0));
  for (auto &op : loop.getBody()->without_terminator())
    if (&op != read)
      b.clone(op, map);
  Value active = mask ? map.lookupOrDefault(write.getMask()) : Value();
  Value next = padded(active, map.lookupOrDefault(write.getValue()));
  scf::YieldOp::create(b, loop.getLoc(), next);
  last.getResult().replaceAllUsesWith(carried.getResult(0));
  last.erase();
  loop.erase();
}

struct ForwardPrivateTiles
    : impl::TritonForwardPrivateTilesBase<ForwardPrivateTiles> {
  using Base::Base;

  void runOnOperation() final {
    auto mod = getOperation();
    if (auto attr = mod->getAttr("ttg.num-ctas")) {
      auto n = dyn_cast<IntegerAttr>(attr);
      if (!n || !n.getValue().isOne())
        return;
    }
    for (auto fn : mod.getOps<FuncOp>()) {
      if (!llvm::hasSingleElement(fn.getBody()))
        continue;
      auto loops = fn.getBody().front().getOps<scf::ForOp>();
      if (llvm::hasSingleElement(loops)) {
        forwardLoop(fn, *loops.begin());
        continue;
      }
      forward(fn, intervals, eraseStores, gridX);
    }
  }
};
} // namespace
} // namespace mlir::triton
