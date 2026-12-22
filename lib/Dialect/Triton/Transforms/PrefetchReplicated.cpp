#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "triton/Analysis/GlobalMemoryEffects.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONPREFETCHREPLICATED
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

namespace {

// Prefer small reads when the user requests a bounded pipeline. This
// estimates the extra live payload, not ptxas register allocation.
SmallVector<Operation *> selectSlice(scf::ForOp loop,
                                     ArrayRef<Operation *> candidates,
                                     unsigned maxRegisters) {
  DenseSet<Value> needed;
  if (maxRegisters) {
    SmallVector<std::pair<uint64_t, Value>> costs;
    for (Operation *load : candidates) {
      Value value = load->getResult(0);
      Type type = value.getType();
      uint64_t elements = 1;
      if (auto tensor = dyn_cast<RankedTensorType>(type)) {
        if (!isa_and_present<gpu::DistributedEncodingTrait>(
                tensor.getEncoding()))
          continue;
        elements = gpu::getTotalElemsPerThread(type);
      }
      uint64_t bits = getIntOrFloatOrPtrBitWidth(getElementTypeOrSelf(type));
      costs.emplace_back((bits * elements + 31) / 32, value);
    }
    llvm::stable_sort(costs, [](auto a, auto b) { return a.first < b.first; });
    for (auto [cost, value] : costs) {
      if (cost > maxRegisters)
        break;
      maxRegisters -= cost;
      needed.insert(value);
    }
  } else {
    for (Operation *load : candidates)
      needed.insert(load->getResult(0));
  }
  // Only clone the pure backward slice for the selected loads.
  SmallVector<Operation *> slice;
  for (Operation &op : llvm::reverse(loop.getBody()->without_terminator())) {
    if (llvm::none_of(op.getResults(),
                      [&](Value v) { return needed.contains(v); }))
      continue;
    slice.push_back(&op);
    needed.insert(op.getOperands().begin(), op.getOperands().end());
  }
  std::reverse(slice.begin(), slice.end());
  return slice;
}

// Materialize only the selected reads and their address, mask and padding
// expressions. Each invocation corresponds to one actual source iteration.
SmallVector<Value> issue(OpBuilder &b, scf::ForOp loop, Value iv,
                         ArrayRef<Operation *> slice) {
  IRMapping map;
  map.map(loop.getInductionVar(), iv);
  SmallVector<Value> values;
  for (Operation *op : slice) {
    Operation *clone = b.clone(*op, map);
    if (isa<LoadOp>(op))
      values.push_back(clone->getResult(0));
  }
  return values;
}

scf::IfOp issueIf(OpBuilder &b, scf::ForOp loop, Value iv,
                  ArrayRef<Operation *> slice, Value condition,
                  ValueRange otherwise) {
  Location loc = loop.getLoc();
  auto reads = scf::IfOp::create(b, loc, otherwise.getTypes(), condition,
                                 /*withElseRegion=*/true);
  b.setInsertionPointToStart(reads.thenBlock());
  scf::YieldOp::create(b, loc, issue(b, loop, iv, slice));
  b.setInsertionPointToStart(reads.elseBlock());
  scf::YieldOp::create(b, loc, otherwise);
  b.setInsertionPointAfter(reads);
  return reads;
}

// Only publish a cost estimate for an unambiguous single loop. These facts
// have no role in legality. In particular, a dynamic trip count never
// substitutes for the guard in the generated kernel.
void recordParticipation(scf::ForOp loop,
                         const GlobalMemoryEffects::PrefetchPlan &plan,
                         unsigned loads, int64_t step) {
  if (!plan.programs)
    return;
  auto module = loop->getParentOfType<ModuleOp>();
  auto put = [&](StringRef name, int32_t value) {
    module->setAttr(("ttg.drf_prefetch_" + name).str(),
                    Builder(loop.getContext()).getI32IntegerAttr(value));
  };
  put("axis", static_cast<int32_t>(plan.axis));
  put("program_axis", static_cast<int32_t>(plan.programs->axis));
  put("begin", plan.programs->begin);
  put("end", plan.programs->end);
  put("loads", loads);
  APInt upper;
  if (matchPattern(loop.getUpperBound(), m_ConstantInt(&upper))) {
    put("trips", (upper.getSExtValue() + step - 1) / step);
  } else {
    put("trips", -1);
    auto arg = dyn_cast<BlockArgument>(loop.getUpperBound());
    if (arg && isa<FuncOp>(arg.getOwner()->getParentOp())) {
      put("upper_arg", arg.getArgNumber());
      put("step", step);
    }
  }
}

void prefetch(scf::ForOp loop, unsigned maxRegisters, bool sharedBody,
              bool singleLoop) {
  APInt lower, upper, step;
  if (loop.getNumResults() || loop.getUnsignedCmp() ||
      !loop->getDiscardableAttrs().empty() ||
      !loop.getStep().getType().isInteger(32) ||
      !matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)) ||
      !lower.isZero() || !matchPattern(loop.getStep(), m_ConstantInt(&step)) ||
      !step.isStrictlyPositive() ||
      (matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) &&
       upper.sle(step)))
    return;
  auto plan = GlobalMemoryEffects::getPrefetchPlan(loop);
  if (!plan)
    return;
  auto slice = selectSlice(loop, plan->loads, maxRegisters);
  if (slice.empty())
    return;

  Location loc = loop.getLoc();
  OpBuilder b(loop);
  Value grid = GetNumProgramsOp::create(b, loc, plan->axis);
  Value one = arith::ConstantIntOp::create(b, loc, 1, 32);
  Value peers =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, grid, one);
  Value multiple = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt,
                                         loop.getUpperBound(), loop.getStep());
  Value guard = arith::AndIOp::create(b, loc, peers, multiple);
  SmallVector<Value> selected;
  for (Operation *op : slice)
    if (isa<LoadOp>(op))
      selected.push_back(op->getResult(0));
  if (singleLoop)
    recordParticipation(loop, *plan, selected.size(), step.getSExtValue());

  scf::IfOp branch;
  SmallVector<Value> first;
  if (sharedBody) {
    // When the invariant guard is false, only the original loads feed
    // consumers. The unused carry must not cause a read, even at zero trips.
    SmallVector<Value> unused;
    for (Value v : selected)
      unused.push_back(ub::PoisonOp::create(b, loc, v.getType()));
    auto seed = issueIf(b, loop, loop.getLowerBound(), slice, guard, unused);
    llvm::append_range(first, seed.getResults());
  } else {
    branch = scf::IfOp::create(b, loc, guard, /*withElseRegion=*/true);
    b.setInsertionPoint(branch.thenYield());
    first = issue(b, loop, loop.getLowerBound(), slice);
  }
  auto pipeline =
      scf::ForOp::create(b, loc, loop.getLowerBound(), loop.getUpperBound(),
                         loop.getStep(), first);
  b.setInsertionPointToStart(pipeline.getBody());

  // Nonnegative IV, positive step and positive upper bound. Use unsigned
  // comparison so a sum crossing INT_MAX never starts an extra read.
  Value iv = pipeline.getInductionVar();
  Value next = arith::AddIOp::create(b, loc, iv, loop.getStep());
  Value more = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, next,
                                     loop.getUpperBound());
  if (sharedBody)
    more = arith::AndIOp::create(b, loc, guard, more);
  auto lookahead =
      issueIf(b, loop, next, slice, more, pipeline.getRegionIterArgs());

  // Consume the current values. Unselected loads can observe earlier
  // stores, so clone the entire remaining body in its original order.
  IRMapping map;
  map.map(loop.getInductionVar(), iv);
  map.map(selected, pipeline.getRegionIterArgs());
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto load = dyn_cast<LoadOp>(op);
        load && map.contains(load.getResult())) {
      if (sharedBody) {
        // With no peer, a store between selected loads may alias a later
        // read. Use the fallback at each original load site, in order.
        Value current = map.lookup(load.getResult());
        auto read = scf::IfOp::create(b, op.getLoc(), op.getResultTypes(),
                                      guard, /*withElseRegion=*/true);
        b.setInsertionPointToStart(read.thenBlock());
        scf::YieldOp::create(b, op.getLoc(), current);
        b.setInsertionPointToStart(read.elseBlock());
        Operation *fallback = b.clone(op, map);
        scf::YieldOp::create(b, op.getLoc(), fallback->getResults());
        map.map(load.getResult(), read.getResult(0));
        b.setInsertionPointAfter(read);
      }
      continue;
    }
    b.clone(op, map);
  }
  scf::YieldOp::create(b, loc, lookahead.getResults());
  if (sharedBody)
    loop.erase();
  else
    loop->moveBefore(branch.elseYield());
}

struct PrefetchReplicated
    : impl::TritonPrefetchReplicatedBase<PrefetchReplicated> {
  using TritonPrefetchReplicatedBase::TritonPrefetchReplicatedBase;

  void runOnOperation() override {
    SmallVector<scf::ForOp> loops;
    getOperation().walk([&](scf::ForOp loop) { loops.push_back(loop); });
    for (auto loop : loops)
      prefetch(loop, maxRegisters, sharedBody, loops.size() == 1);
  }
};

} // namespace
} // namespace mlir::triton
