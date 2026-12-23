#include "triton/Analysis/GlobalMemoryEffects.h"
#include "triton/Analysis/OptimizationDiagnostics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>

namespace mlir::triton {

GlobalMemoryEffects::GlobalMemoryEffects(FuncOp func)
    : function(func.getOperation()) {
  hasUnknownEffects =
      func->walk([&](Operation *op) {
            if (op == function)
              return WalkResult::advance();
            if (auto load = dyn_cast<LoadOp>(op)) {
              if (load.getIsVolatile() || !getArgumentRoot(load.getPtr()))
                return WalkResult::interrupt();
              return WalkResult::advance();
            }
            if (auto store = dyn_cast<StoreOp>(op)) {
              auto arg = getArgumentRoot(store.getPtr());
              if (!arg)
                return WalkResult::interrupt();
              writtenArguments.push_back(arg);
              return WalkResult::advance();
            }
            if (isMemoryEffectFree(op) ||
                op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
              return WalkResult::advance();
            return WalkResult::interrupt();
          })
          .wasInterrupted();
}

BlockArgument GlobalMemoryEffects::getArgumentRoot(Value pointer) const {
  if (!pointer || !isa<PointerType>(getElementTypeOrSelf(pointer.getType())))
    return {};
  auto findBase = [&](auto &&self, Value value, BlockArgument anchor,
                      unsigned budget) -> Value {
    if (!value || !budget)
      return {};
    while (Operation *def = value.getDefiningOp()) {
      if (!budget)
        return {};
      --budget;
      if (isa<AddPtrOp, SplatOp, BroadcastOp, ExpandDimsOp, ReshapeOp,
              gpu::ConvertLayoutOp>(def)) {
        value = def->getOperand(0);
        continue;
      }
      if (auto loop = dyn_cast<scf::ForOp>(def)) {
        auto result = cast<OpResult>(value);
        value = loop.getRegionIterArgs()[result.getResultNumber()];
        break;
      }
      // Casts, selections, calls and while results need separate proofs.
      return {};
    }
    auto arg = dyn_cast<BlockArgument>(value);
    if (!arg)
      return {};
    if (arg == anchor)
      return arg;
    if (auto func = dyn_cast<FuncOp>(arg.getOwner()->getParentOp()))
      return func.getOperation() == function &&
                     arg.getOwner() == &func.getBody().front()
                 ? Value(arg)
                 : Value();
    if (auto partitions =
            dyn_cast<gpu::WarpSpecializePartitionsOp>(
                arg.getOwner()->getParentOp())) {
      if (!budget || arg.getOwner() != &arg.getOwner()->getParent()->front() ||
          arg.getArgNumber() >= partitions.getExplicitCaptures().size())
        return {};
      return self(self, partitions.getExplicitCaptures()[arg.getArgNumber()],
                  anchor, budget - 1);
    }
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getOwner() != loop.getBody() || arg.getArgNumber() == 0 ||
        !budget)
      return {};
    unsigned iter = arg.getArgNumber() - 1;
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    // Each backedge must derive from this exact carried pointer. Following an
    // unrelated carry or merely trusting the initial pointer would be unsound.
    // Nested for results are accepted only after their own recurrence check.
    if (self(self, yield.getOperand(iter), arg, budget - 1) != arg)
      return {};
    return self(self, loop.getInitArgs()[iter], anchor, budget - 1);
  };
  Value root = findBase(findBase, pointer, BlockArgument(), 64);
  return root ? dyn_cast<BlockArgument>(root) : BlockArgument();
}

std::optional<int64_t> GlobalMemoryEffects::getAliasGroup(Value pointer) const {
  auto arg = getArgumentRoot(pointer);
  if (!arg)
    return std::nullopt;
  auto attr = cast<FuncOp>(function).getArgAttrOfType<IntegerAttr>(
      arg.getArgNumber(), "tt.experimental_alias_group");
  if (!attr || !attr.getType().isInteger(32) || attr.getInt() < 0)
    return std::nullopt;
  return attr.getInt();
}

bool GlobalMemoryEffects::isExplicitlyImmutable(Value pointer) const {
  auto arg = getArgumentRoot(pointer);
  if (!arg)
    return false;
  auto attr = cast<FuncOp>(function).getArgAttrOfType<IntegerAttr>(
      arg.getArgNumber(), "tt.experimental_immutable");
  return attr && attr.getType().isInteger(32) && attr.getInt() == 1;
}

bool GlobalMemoryEffects::isExplicitlyImmutableGlobal(Value pointer) const {
  auto arg = getArgumentRoot(pointer);
  if (!arg)
    return false;
  auto type = dyn_cast<PointerType>(arg.getType());
  return type && type.getAddressSpace() == PtrAddrSpace::Global &&
         isExplicitlyImmutable(arg);
}

bool GlobalMemoryEffects::mayAlias(Value first, Value second) const {
  auto firstGroup = getAliasGroup(first), secondGroup = getAliasGroup(second);
  return !firstGroup || !secondGroup || *firstGroup == *secondGroup;
}

bool GlobalMemoryEffects::mayModify(Value pointer) const {
  auto arg = getArgumentRoot(pointer);
  if (hasUnknownEffects || !arg)
    return true;
  return llvm::any_of(writtenArguments, [&](BlockArgument written) {
    return mayAlias(arg, written);
  });
}

namespace {
FuncOp unorderedEntry(scf::ForOp loop, scf::IfOp branch = {},
                      bool forPrefetch = false) {
  // Consumers must prove participation in the optional enclosing branch.
  // Other finite conditionals may initialize or consume carried state, but
  // their results never establish replication.
  auto fn =
      dyn_cast<FuncOp>(branch ? branch->getParentOp() : loop->getParentOp());
  if (!fn || !fn.isPublic() || !llvm::hasSingleElement(fn.getBody()))
    return {};
  auto uses = SymbolTable::getSymbolUses(fn, fn->getParentOp());
  if (!uses || !uses->empty() ||
      !GlobalMemoryEffects::hasOnlyOrdinaryEffects(
          fn, /*allowImmutableCTABarriers=*/forPrefetch))
    return {};
  if (Attribute attr =
          fn->getParentOfType<ModuleOp>()->getAttr("ttg.num-ctas")) {
    auto count = dyn_cast<IntegerAttr>(attr);
    if (!count || !count.getValue().isOne())
      return {};
  }
  if (fn.walk([&](Operation *op) {
          if (op == fn || op == loop || isa<ReduceOp, scf::IfOp>(op))
            return WalkResult::advance();
          // Lookahead stays inside the target loop. Flat sibling for loops
          // finish on defined executions and cannot order different programs.
          // Still visit their bodies for disallowed regions and effects. Their
          // results never seed equality, even when their initial values agree.
          if (forPrefetch && op->getBlock() == loop->getBlock()) {
            if (isa<scf::ForOp>(op))
              return WalkResult::advance();
            // A pure elementwise call between loops is speculatable and
            // effect-free. Leave it in place and never infer peer equality
            // from its result. Opaque operations inside loops still fail.
            if (auto ext = dyn_cast<ExternElementwiseOp>(op);
                ext && ext.getPure())
              return WalkResult::advance();
          }
          if (op->getNumRegions() ||
              isa<ElementwiseInlineAsmOp, ExternElementwiseOp>(op))
            return WalkResult::interrupt();
          return WalkResult::advance();
        }).wasInterrupted())
    return {};

  return fn;
}

// Track equality of logical values across programs differing on one axis.
// Which induction variables and loaded values may seed this set depends on
// the consumer. In particular, per-iteration equality does not imply LICM.
bool propagateEquality(Operation &op, ProgramIDDim axis,
                       DenseSet<Value> &replicated, bool &usesAxis) {
  if (auto id = dyn_cast<GetProgramIdOp>(op)) {
    usesAxis |= id.getAxis() == axis;
    if (id.getAxis() == axis)
      return false;
  } else if (!isa<arith::ConstantOp, MakeRangeOp, GetNumProgramsOp, SplatOp,
                  AddPtrOp, BroadcastOp, ExpandDimsOp, gpu::ConvertLayoutOp,
                  arith::CmpIOp, arith::AndIOp, arith::OrIOp, arith::AddIOp,
                  arith::SubIOp, arith::MulIOp, arith::DivSIOp, arith::RemSIOp,
                  arith::MinSIOp, arith::MaxSIOp, arith::ExtSIOp,
                  arith::ExtUIOp, arith::TruncIOp>(op) ||
             !llvm::all_of(op.getOperands(),
                           [&](Value v) { return replicated.contains(v); }))
    return false;
  replicated.insert(op.getResults().begin(), op.getResults().end());
  return true;
}

// A grid can include programs assigned to a different branch. Exhibit
// two distinct participants, not merely two launched programs. The runtime
// grid guard establishes that IDs zero and one exist on this axis.
bool hasTwoParticipants(scf::IfOp branch, scf::ForOp loop, ProgramIDDim axis,
                        const DenseSet<Value> &replicated) {
  if (!branch || replicated.contains(branch.getCondition()))
    return true;
  auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
  APInt limit;
  if (!cmp || !matchPattern(cmp.getRhs(), m_ConstantInt(&limit)))
    return false;
  auto pid = cmp.getLhs().getDefiningOp<GetProgramIdOp>();
  if (!pid || pid.getAxis() != axis)
    return false;
  bool thenArm = loop->getParentRegion() == &branch.getThenRegion();
  for (unsigned id : {0u, 1u})
    if (arith::applyCmpPredicate(cmp.getPredicate(), APInt(32, id), limit) !=
        thenArm)
      return false;
  return true;
}

// Describe the enclosing arm independently of the peer proof. A condition
// uniform across peers can still restrict a different grid dimension.
std::optional<GlobalMemoryEffects::ProgramRange>
getProgramRange(scf::IfOp branch, scf::ForOp loop, ProgramIDDim axis) {
  using Range = GlobalMemoryEffects::ProgramRange;
  using Pred = arith::CmpIPredicate;
  if (!branch)
    return Range{axis, 0, INT32_MAX};
  auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return std::nullopt;
  Pred pred = cmp.getPredicate();
  if (pred == Pred::eq || pred == Pred::ne)
    return std::nullopt;
  if (loop->getParentRegion() == &branch.getElseRegion())
    pred = arith::invertPredicate(pred);

  auto pid = cmp.getLhs().getDefiningOp<GetProgramIdOp>();
  bool reversed = !pid;
  if (reversed)
    pid = cmp.getRhs().getDefiningOp<GetProgramIdOp>();
  APInt limit;
  if (!pid || !matchPattern(reversed ? cmp.getLhs() : cmp.getRhs(),
                            m_ConstantInt(&limit)))
    return std::nullopt;

  // Reversing operands swaps prefix and suffix but preserves inclusivity.
  // Widen before adding one, including for UINT32_MAX.
  bool isSigned = pred == Pred::slt || pred == Pred::sle || pred == Pred::sgt ||
                  pred == Pred::sge;
  bool less = pred == Pred::slt || pred == Pred::sle || pred == Pred::ult ||
              pred == Pred::ule;
  bool inclusive = pred == Pred::sle || pred == Pred::sge ||
                   pred == Pred::ule || pred == Pred::uge;
  bool prefix = less != reversed;
  int64_t bound =
      isSigned ? limit.getSExtValue() : int64_t(limit.getZExtValue());
  if (prefix ? inclusive : !inclusive)
    ++bound;
  int32_t cut = std::clamp<int64_t>(bound, 0, INT32_MAX);
  return prefix ? Range{pid.getAxis(), 0, cut}
                : Range{pid.getAxis(), cut, INT32_MAX};
}
} // namespace

std::optional<GlobalMemoryEffects::PrefetchPlan>
GlobalMemoryEffects::getPrefetchPlan(scf::ForOp loop) {
  auto branch = dyn_cast<scf::IfOp>(loop->getParentOp());
  auto fn = unorderedEntry(loop, branch, /*forPrefetch=*/true);
  if (!fn)
    return std::nullopt;

  unsigned reads = 0;
  bool writes = false;
  loop.walk([&](LoadOp) { ++reads; });
  loop.walk([&](StoreOp) { writes = true; });
  if (!writes || reads < 2)
    return std::nullopt;

  // For any active byte of a replicated read, a write even by this
  // program would race with the other reader. CTA barriers cannot order
  // two programs. No such conclusion applies to the remaining accesses.
  std::optional<PrefetchPlan> best;
  unsigned bestCount = 0;
  for (auto axis : {ProgramIDDim::Y, ProgramIDDim::X, ProgramIDDim::Z}) {
    DenseSet<Value> known;
    for (BlockArgument arg : fn.getArguments())
      if (isa<IntegerType, PointerType>(arg.getType()))
        known.insert(arg);
    bool usesAxis = false;
    auto scanPrefix = [&](Operation *end) {
      for (Operation &op : *end->getBlock()) {
        if (&op == end)
          break;
        propagateEquality(op, axis, known, usesAxis);
      }
    };
    if (branch) {
      scanPrefix(branch);
      if (!hasTwoParticipants(branch, loop, axis, known))
        continue;
    }
    scanPrefix(loop);
    if (!known.contains(loop.getLowerBound()) ||
        !known.contains(loop.getUpperBound()) ||
        !known.contains(loop.getStep()))
      continue;

    // Induct on a carried pointer only if the initial address and the
    // invariant stride agree, and the backedge advances that exact pointer.
    // Inspect all strides before admitting the IV or any loop-local data.
    PrefetchPlan plan{axis, {}, {}, std::nullopt};
    auto yielded = loop.getBody()->getTerminator()->getOperands();
    for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
      auto advance = yielded[i].getDefiningOp<AddPtrOp>();
      if (advance && advance.getPtr() == arg &&
          known.contains(loop.getInitArgs()[i]) &&
          known.contains(advance.getOffset()))
        plan.advancingArgs.push_back(i);
    }

    // Only unconditional loads. Loaded data and other carries never seed
    // the proof, even when their initial values agree.
    known.insert(loop.getInductionVar());
    DenseSet<Value> varying{loop.getInductionVar()};
    for (unsigned i : plan.advancingArgs) {
      Value arg = loop.getRegionIterArgs()[i];
      known.insert(arg);
      varying.insert(arg);
    }
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto load = dyn_cast<LoadOp>(op)) {
        auto ptr = dyn_cast<PointerType>(
            getElementTypeOrSelf(load.getPtr().getType()));
        if (ptr && ptr.getAddressSpace() == PtrAddrSpace::Global &&
            varying.contains(load.getPtr()) &&
            (!load.getMask() || known.contains(load.getMask())) &&
            (!load.getOther() || loop.isDefinedOutsideOfLoop(load.getOther()) ||
             known.contains(load.getOther())))
          plan.loads.push_back(&op);
      } else if (propagateEquality(op, axis, known, usesAxis) &&
                 llvm::any_of(op.getOperands(),
                              [&](Value v) { return varying.contains(v); })) {
        varying.insert(op.getResults().begin(), op.getResults().end());
      }
    }
    if (usesAxis && plan.loads.size() > bestCount &&
        plan.loads.size() < reads) {
      bestCount = plan.loads.size();
      best = std::move(plan);
    }
  }
  if (best)
    best->programs = getProgramRange(branch, loop, best->axis);
  return best;
}

std::optional<SmallVector<ProgramIDDim, 3>>
GlobalMemoryEffects::getPrivateUpdateAxes(scf::ForOp loop, LoadOp state) {
  auto fn = unorderedEntry(loop);
  if (!fn || state->getParentOp() != loop || loop.getNumResults())
    return std::nullopt;
  bool otherLoads = false;
  StoreOp store;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto write = dyn_cast<StoreOp>(op)) {
      if (store || write.getPtr() != state.getPtr() ||
          write.getMask() != state.getMask() || !state->isBeforeInBlock(write))
        return std::nullopt;
      store = write;
    } else if (auto read = dyn_cast<LoadOp>(op)) {
      auto ptr =
          dyn_cast<PointerType>(getElementTypeOrSelf(read.getPtr().getType()));
      if (!ptr || ptr.getAddressSpace() != PtrAddrSpace::Global)
        return std::nullopt;
      otherLoads |= read != state;
    } else if (auto reduce = dyn_cast<ReduceOp>(op)) {
      // The op itself is marked pure. Inspect the combiner as well so a
      // nested read cannot observe a store we are about to delay.
      if (reduce
              .walk([&](Operation *nested) {
                if (nested != &op &&
                    (nested->getNumRegions() || !isMemoryEffectFree(nested)))
                  return WalkResult::interrupt();
                return WalkResult::advance();
              })
              .wasInterrupted())
        return std::nullopt;
    } else if (!isMemoryEffectFree(&op) || op.getNumRegions()) {
      return std::nullopt;
    }
  }
  if (!store || !loop.isDefinedOutsideOfLoop(state.getPtr()) ||
      (state.getMask() && !loop.isDefinedOutsideOfLoop(state.getMask())))
    return std::nullopt;
  SmallVector<ProgramIDDim, 3> axes;
  if (!otherLoads)
    return axes;
  for (auto axis : {ProgramIDDim::X, ProgramIDDim::Y, ProgramIDDim::Z}) {
    DenseSet<Value> replicated;
    for (BlockArgument arg : fn.getArguments())
      if (isa<IntegerType, PointerType>(arg.getType()))
        replicated.insert(arg);
    bool usesAxis = false;
    for (Operation &op : fn.getBody().front()) {
      if (&op == loop.getOperation())
        break;
      propagateEquality(op, axis, replicated, usesAxis);
    }
    if (!replicated.contains(loop.getLowerBound()) ||
        !replicated.contains(loop.getUpperBound()) ||
        !replicated.contains(loop.getStep()))
      continue;
    // The same iteration exists in the peer. Never propagate state or
    // other loaded values into the proof of a later address.
    replicated.insert(loop.getInductionVar());
    bool shared = true;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto load = dyn_cast<LoadOp>(op)) {
        if (load != state &&
            (!replicated.contains(load.getPtr()) ||
             (load.getMask() && !replicated.contains(load.getMask())))) {
          shared = false;
          break;
        }
      } else {
        propagateEquality(op, axis, replicated, usesAxis);
      }
    }
    if (usesAxis && shared)
      axes.push_back(axis);
  }
  if (axes.empty())
    return std::nullopt;
  return axes;
}

std::optional<GlobalMemoryEffects::ReplicatedReads>
GlobalMemoryEffects::getReplicatedReads(scf::ForOp loop) {
  // A persistent loop needs two active rows. In a lockstep loop we can
  // instead pair programs along any axis on which its bounds do not depend.
  if (loop.getUnsignedCmp() || !loop.getStep().getType().isInteger(32))
    return std::nullopt;
  auto pid = loop.getLowerBound().getDefiningOp<GetProgramIdOp>();
  auto grid = loop.getStep().getDefiningOp<GetNumProgramsOp>();
  APInt lower, step, upper;
  bool persistent = pid && grid && pid.getAxis() == grid.getAxis();
  if (!persistent &&
      (!matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)) ||
       !lower.isZero() || !matchPattern(loop.getStep(), m_ConstantInt(&step)) ||
       !step.isOne()))
    return std::nullopt;
  if (matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) && upper.sle(1))
    return std::nullopt;

  auto fn = unorderedEntry(loop);
  if (!fn)
    return std::nullopt;

  // Only consider axes actually used by this kernel. Try Y first on ties
  // because X is frequently a singleton when columns are tiled along Y.
  std::optional<ReplicatedReads> best;
  unsigned bestCount = 0;
  for (auto axis : {ProgramIDDim::Y, ProgramIDDim::X, ProgramIDDim::Z}) {
    if (persistent && axis != pid.getAxis())
      continue;
    bool usesAxis = false;
    DenseSet<Value> replicated;
    for (BlockArgument arg : fn.getArguments())
      if (isa<IntegerType, PointerType>(arg.getType()))
        replicated.insert(arg);
    auto known = [&](Value v) { return replicated.contains(v); };

    // Equality of entire logical tensors between two programs. Never seed
    // loop-carried values or the induction variable from their initial values.
    auto propagate = [&](Operation &op) {
      return propagateEquality(op, axis, replicated, usesAxis);
    };
    // With two readers and no inter-program ordering, a store to any
    // active byte would race with at least one reader. Thus an integer
    // load can itself establish identical addresses for the next gather.
    // An unspecified masked-off value cannot be used for that induction.
    auto sharedRead = [&](LoadOp load) {
      auto ptr =
          dyn_cast<PointerType>(getElementTypeOrSelf(load.getPtr().getType()));
      if (!ptr || ptr.getAddressSpace() != PtrAddrSpace::Global ||
          !known(load.getPtr()) || (load.getMask() && !known(load.getMask())) ||
          (load.getOther() && !loop.isDefinedOutsideOfLoop(load.getOther()) &&
           !known(load.getOther())))
        return false;
      if (isa<IntegerType>(getElementTypeOrSelf(load.getType())) &&
          (!load.getMask() || (load.getOther() && known(load.getOther()))))
        replicated.insert(load.getResult());
      return true;
    };
    for (Operation &op : fn.getBody().front()) {
      if (&op == loop.getOperation())
        break;
      if (auto load = dyn_cast<LoadOp>(op))
        sharedRead(load);
      else
        propagate(op);
    }
    if (!known(loop.getUpperBound()))
      continue;

    ReplicatedReads plan{axis, persistent, {}};
    unsigned count = 0;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (isa<StoreOp>(op) || op.getNumRegions())
        break;
      if (auto load = dyn_cast<LoadOp>(op)) {
        if (!sharedRead(load))
          continue;
        ++count;
      } else if (!propagate(op))
        continue;
      plan.operations.push_back(&op);
    }
    if (usesAxis && count > bestCount) {
      best = std::move(plan);
      bestCount = count;
    }
  }
  return best;
}

namespace {
struct ScopedGlobalAccesses {
  SmallVector<Value> reads;
  SmallVector<Value> stores;
  bool supported = true;
  StringRef blocker = "unsupported_effect";
  Operation *blockingOp = nullptr;
};

bool isPrivateScratch(gpu::GlobalScratchAllocOp alloc) {
  return alloc && !alloc.getThirdPartyAllocation() &&
         !alloc.getSharedClusterState();
}

bool isPrivateDescriptorScratch(Value pointer) {
  auto type = dyn_cast<PointerType>(pointer.getType());
  if (!type || type.getAddressSpace() != PtrAddrSpace::Global)
    return false;
  // Descriptor-ring lowering uses scalar addptrs rooted in private scratch.
  // Do not look through casts, calls, region captures, or arbitrary pointers.
  for (unsigned budget = 64; budget; --budget) {
    if (auto alloc = pointer.getDefiningOp<gpu::GlobalScratchAllocOp>())
      return isPrivateScratch(alloc);
    auto add = pointer.getDefiningOp<AddPtrOp>();
    if (!add)
      return false;
    pointer = add.getPtr();
  }
  return false;
}

ScopedGlobalAccesses collectGlobalAccesses(Operation *scope,
                                         bool orderedDescriptorStores,
                                         bool allowCompilerProtocols = false) {
  ScopedGlobalAccesses accesses;
  accesses.supported = !scope->walk([&](Operation *op) {
    // On interruption the last visited operation identifies the effect.
    // Retain the loop location separately for the independence decision.
    accesses.blockingOp = op;
    if (orderedDescriptorStores && op != scope && isa<LoopLikeOpInterface>(op))
      return WalkResult::interrupt();
    if (isa<CallOp, AtomicOpInterface, AtomicPollOp, gpu::BarrierOp>(op)) {
      accesses.blocker = isa<CallOp>(op)           ? "call"
                         : isa<gpu::BarrierOp>(op) ? "barrier"
                                                   : "atomic";
      return WalkResult::interrupt();
    }
    if (auto copy = dyn_cast<gpu::AsyncCopyGlobalToLocalOp>(op);
        copy && copy.getIsVolatile()) {
      accesses.blocker = "volatile";
      return WalkResult::interrupt();
    }
    if (auto copy = dyn_cast<nvidia_gpu::AsyncTMACopyGlobalToLocalOp>(op);
        copy && copy.getIsVolatile()) {
      accesses.blocker = "volatile";
      return WalkResult::interrupt();
    }
    if (!allowCompilerProtocols &&
        isa<nvidia_gpu::InitBarrierOp, nvidia_gpu::InvalBarrierOp>(op))
      return WalkResult::interrupt();
    if (allowCompilerProtocols &&
        isa<gpu::AsyncWaitOp, gpu::AsyncCommitGroupOp,
             nvidia_gpu::FenceAsyncSharedOp,
             nvidia_gpu::FenceMBarrierInitReleaseClusterOp,
             nvidia_gpu::WarpGroupDotWaitOp, nvidia_gpu::TMAStoreWaitOp>(op))
      return WalkResult::advance();
    if (allowCompilerProtocols) {
      // Lowering tt.make_tensor_descriptor introduces private global scratch
      // and descriptor updates. Their unvalued GlobalMemory effects describe
      // the descriptor, not the user tensor whose address it encodes. Only the
      // compiler-proven original scope may rely on the descriptor ring's
      // lifetime/order protocol; source or arbitrary-address updates still
      // fail the generic global-write check below.
      if (auto alloc = dyn_cast<gpu::GlobalScratchAllocOp>(op);
          isPrivateScratch(alloc))
        return WalkResult::advance();
      if (auto create = dyn_cast<nvidia_gpu::TensormapCreateOp>(op);
          create && isPrivateDescriptorScratch(create.getDescPtr()))
        return WalkResult::advance();
      if (auto fence = dyn_cast<nvidia_gpu::TensormapFenceproxyAcquireOp>(op);
          fence && isPrivateDescriptorScratch(fence.getDescPtr()))
        return WalkResult::advance();
    }
    if (auto load = dyn_cast<LoadOp>(op)) {
      if (orderedDescriptorStores || load.getIsVolatile()) {
        accesses.blocker = "volatile";
        return WalkResult::interrupt();
      }
      accesses.reads.push_back(load.getPtr());
      return WalkResult::advance();
    }
    if (auto store = dyn_cast<StoreOp>(op)) {
      if (orderedDescriptorStores)
        return WalkResult::interrupt();
      accesses.stores.push_back(store.getPtr());
      return WalkResult::advance();
    }
    if (isa<DescriptorStoreLikeOpInterface>(op)) {
      if (orderedDescriptorStores)
        return WalkResult::advance();
      accesses.blocker = "descriptor_write";
      return WalkResult::interrupt();
    }
    if (auto effects = dyn_cast<MemoryEffectOpInterface>(op)) {
      SmallVector<MemoryEffects::EffectInstance> instances;
      effects.getEffects(instances);
      // Delaying a global store across a shared-memory release/barrier can
      // change publication even when the barrier has no global-memory effect.
      // The bounded store-only path admits ordinary local storage operations,
      // not arbitrary asynchronous shared/TMEM protocols.
      if (orderedDescriptorStores && !instances.empty() &&
          !isa<gpu::LocalAllocOp, gpu::LocalLoadOp, gpu::LocalStoreOp,
               gpu::LocalDeallocOp>(op))
        return WalkResult::interrupt();
      for (const auto &effect : instances) {
        if (!allowCompilerProtocols &&
            gpu::SharedMemoryEffect::classof(&effect) &&
            gpu::SharedMemoryEffect(&effect).getKind() ==
                gpu::SharedKind::Barrier)
          return WalkResult::interrupt();
        if (isa<gpu::SharedMemory, nvidia_gpu::TensorMemory>(
                effect.getResource()))
          continue;
        if (!orderedDescriptorStores &&
            isa<GlobalMemory>(effect.getResource()) &&
            isa<MemoryEffects::Read>(effect.getEffect())) {
          // A descriptor cannot currently resolve to an argument pointer. It
          // therefore conflicts conservatively with any ordinary store.
          accesses.reads.push_back(effect.getValue());
          continue;
        }
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    return isMemoryEffectFree(op) ||
                   op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()
               ? WalkResult::advance()
               : WalkResult::interrupt();
  }).wasInterrupted();
  return accesses;
}
} // namespace

bool GlobalMemoryEffects::hasIndependentGlobalMemoryAccesses(
    Operation *scope, bool allowCompilerProtocols) const {
  auto accesses = collectGlobalAccesses(scope, false, allowCompilerProtocols);
  // A query can run both before scheduling and before expansion. Report
  // the first failed proof separately from actual scheduling decisions.
  auto reject = [&](StringRef reason) {
    recordOptimizationDecision(scope, "global_independence", "rejected",
                               reason);
    return false;
  };
  if (!accesses.supported) {
    recordOptimizationDecision(accesses.blockingOp, "global_effect", "rejected",
                               accesses.blocker);
    return reject(accesses.blocker);
  }
  for (Value read : accesses.reads) {
    if (isExplicitlyImmutableGlobal(read))
      continue;
    for (Value store : accesses.stores) {
      if (!mayAlias(read, store))
        continue;
      if (!optimizationDiagnosticsEnabled())
        return false;
      if (read == store)
        return reject("read_write_same_pointer");
      auto src = getArgumentRoot(read), dst = getArgumentRoot(store);
      if (!src || !dst)
        return reject("read_write_unknown_root");
      return reject(src == dst ? "read_write_same_argument"
                               : "read_write_distinct_arguments");
    }
  }
  for (auto [index, store] : llvm::enumerate(accesses.stores))
    for (Value other : ArrayRef<Value>(accesses.stores).drop_front(index + 1))
      if (mayAlias(store, other))
        return reject("write_write_may_alias");
  recordOptimizationDecision(scope, "global_independence", "accepted",
                             accesses.stores.empty() ? "no_stores"
                                                     : "independent");
  return true;
}

bool GlobalMemoryEffects::hasOnlyOrderedDescriptorStores(Operation *scope) const {
  return collectGlobalAccesses(scope, true).supported;
}

bool GlobalMemoryEffects::hasOnlyOrdinaryEffects(
    Operation *scope, bool allowImmutableCTABarriers) {
  return !scope
              ->walk([scope, allowImmutableCTABarriers](Operation *op) {
                if (op == scope && isa<FuncOp>(op))
                  return WalkResult::advance();
                if (auto barrier = dyn_cast<gpu::BarrierOp>(op))
                  return allowImmutableCTABarriers &&
                                 barrier.getScope() == gpu::BarrierScope::CTA
                             ? WalkResult::advance()
                             : WalkResult::interrupt();
                if (auto load = dyn_cast<LoadOp>(op))
                  return load.getIsVolatile() ? WalkResult::interrupt()
                                              : WalkResult::advance();
                if (isa<StoreOp>(op) || isMemoryEffectFree(op) ||
                    op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
                  return WalkResult::advance();
                return WalkResult::interrupt();
              })
              .wasInterrupted();
}

} // namespace mlir::triton
