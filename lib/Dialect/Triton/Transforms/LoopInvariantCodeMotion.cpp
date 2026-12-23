#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "triton/Analysis/GlobalMemoryEffects.h"
#include "triton/Analysis/OptimizationDiagnostics.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/Debug.h"

namespace mlir::triton {

#define GEN_PASS_DEF_TRITONLOOPINVARIANTCODEMOTION
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

#define DEBUG_TYPE "triton-licm"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

class LoopInvariantCodeMotionPass
    : public impl::TritonLoopInvariantCodeMotionBase<
          LoopInvariantCodeMotionPass> {
public:
  using TritonLoopInvariantCodeMotionBase::TritonLoopInvariantCodeMotionBase;

private:
  DenseMap<LoopLikeOpInterface, bool> isLoopMemoryEffectFreeOrOnlyRead;
  DenseMap<Operation *, GlobalMemoryEffects> globalMemoryEffects;

  GlobalMemoryEffects *getMemoryEffects(LoadOp load) {
    auto function = load->getParentOfType<FuncOp>();
    if (!function)
      return nullptr;
    return &globalMemoryEffects.try_emplace(function.getOperation(), function)
                .first->second;
  }

  // Read invariance is distinct from address invariance and safe speculation.
  // Alias groups supply only disjoint footprints; the shared effect summary
  // derives absence of writes. The masks and entry guards below remain
  // required.
  bool hasInvariantContents(Value pointer, const GlobalMemoryEffects &effects) {
    return effects.isExplicitlyImmutable(pointer) ||
           (effects.getAliasGroup(pointer) && !effects.mayModify(pointer));
  }

  // Entering a loop does not imply reaching every operation in its body. A
  // preceding region may diverge, so keep the new memory-contract path bounded
  // to loads with a straight-line prefix. This is deliberately conservative.
  bool hasStraightLinePrefix(LoadOp load) {
    for (Operation &op : *load->getBlock()) {
      if (&op == load.getOperation())
        return true;
      if (op.getNumRegions() != 0)
        return false;
    }
    return false;
  }

  // A bounded while-loop extension for constant initial conditions, such as
  // `offset = 0; while offset < HIDDEN_SIZE`. Do not speculate an ordinary load
  // out of a while loop whose first execution cannot be established.
  std::optional<bool> initialWhileCondition(scf::WhileOp loop) {
    // A constant condition does not establish that the before region reaches
    // its terminator: it could contain a nonterminating nested loop. Restrict
    // entry-test computation to operations safe to speculate themselves.
    for (Operation &op : loop.getBefore().front())
      if (!isa<scf::ConditionOp>(op) &&
          (op.getNumRegions() != 0 || !isSpeculatable(&op) ||
           !isMemoryEffectFree(&op)))
        return std::nullopt;
    auto condition = loop.getConditionOp().getCondition();
    auto resolveInitial = [&](Value value) {
      if (auto arg = dyn_cast<BlockArgument>(value))
        if (arg.getOwner() == &loop.getBefore().front())
          return loop.getInits()[arg.getArgNumber()];
      return value;
    };
    APInt constant;
    if (matchPattern(resolveInitial(condition), m_ConstantInt(&constant)))
      return !constant.isZero();
    auto cmp = condition.getDefiningOp<arith::CmpIOp>();
    if (!cmp || !cmp.getType().isInteger(1))
      return std::nullopt;
    APInt lhs, rhs;
    if (!matchPattern(resolveInitial(cmp.getLhs()), m_ConstantInt(&lhs)) ||
        !matchPattern(resolveInitial(cmp.getRhs()), m_ConstantInt(&rhs)))
      return std::nullopt;
    return arith::applyCmpPredicate(cmp.getPredicate(), lhs, rhs);
  }

  bool isLICMDisabled(LoopLikeOpInterface loopLike) {
    auto loopMD = loopLike->getAttrOfType<LLVM::LoopAnnotationAttr>(
        LLVM::LoopAnnotationAttr::name);
    if (!loopMD)
      return false;

    auto licmMD = loopMD.getLicm();
    if (!licmMD)
      return false;

    auto disable = licmMD.getDisable();
    return disable && disable.getValue();
  }

  bool isMemoryEffectFreeOrOnlyRead(Operation *op) {
    std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
        getEffectsRecursively(op);
    if (!effects)
      return false;
    return llvm::all_of(*effects,
                        [&](const MemoryEffects::EffectInstance &effect) {
                          return isa<MemoryEffects::Read>(effect.getEffect());
                        });
  }

  // Keep the original loop when there is no guaranteed second reader.
  // Version once per loop, not once per load. The proof never becomes a
  // function-wide immutability attribute or a promise to the pipeliner.
  void versionReplicatedReads(scf::ForOp loop) {
    if (isLICMDisabled(loop))
      return;
    auto plan = GlobalMemoryEffects::getReplicatedReads(loop);
    if (!plan)
      return;

    IRRewriter builder(loop);
    Location loc = loop.getLoc();
    Value one = arith::ConstantIntOp::create(builder, loc, 1, 32);
    auto greaterThanOne = [&](Value value) {
      return arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sgt,
                                   value, one);
    };
    Value grid = loop.getStep();
    if (!plan->persistent)
      grid = GetNumProgramsOp::create(builder, loc, plan->axis);
    Value programs = greaterThanOne(grid);
    Value rows = greaterThanOne(loop.getUpperBound());
    Value guard = arith::AndIOp::create(builder, loc, programs, rows);
    if (plan->persistent) {
      // Guard the whole dependency chain. An inactive program must not
      // evaluate an index or divide using an unspecified masked-off value.
      Value active =
          arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt,
                                loop.getLowerBound(), loop.getUpperBound());
      guard = arith::AndIOp::create(builder, loc, guard, active);
    }
    auto branch = scf::IfOp::create(builder, loc, loop.getResultTypes(), guard,
                                    /*withElseRegion=*/true);
    builder.setInsertionPointToStart(branch.elseBlock());
    auto fallback = cast<scf::ForOp>(builder.clone(*loop));
    loop.replaceAllUsesWith(branch.getResults());
    loop->moveBefore(branch.thenBlock(), branch.thenBlock()->begin());
    if (loop.getNumResults()) {
      scf::YieldOp::create(builder, loc, fallback.getResults());
      builder.setInsertionPointAfter(loop);
      scf::YieldOp::create(builder, loc, loop.getResults());
    }
    for (Operation *op : plan->operations)
      op->moveBefore(loop);
    // Hoist dependent pure operations (e.g. bf16 -> f32) in this branch.
    moveLoopInvariantCode(loop);
  }

  // Empty means the effect and speculation checks succeeded. The generic
  // LICM driver separately checks operand availability.
  StringRef loadBlocker(LoadOp load, LoopLikeOpInterface loop, Region *region) {
    if (load.getIsVolatile())
      return "volatile";
    auto *effects = getMemoryEffects(load);
    bool readInvariant =
        enableMemoryContracts && effects &&
        hasInvariantContents(load.getPtr(), *effects) &&
        GlobalMemoryEffects::hasOnlyOrdinaryEffects(
            loop, effects->isExplicitlyImmutableGlobal(load.getPtr()));
    if (readInvariant &&
        (load->getParentRegion() != region || !hasStraightLinePrefix(load)))
      return "conditional_execution";
    if (auto whileOp = dyn_cast<scf::WhileOp>(loop.getOperation())) {
      if (!readInvariant || region != &whileOp.getAfter() ||
          !initialWhileCondition(whileOp).has_value())
        return "while_entry_or_invariance";
    } else if (!isa<scf::ForOp>(loop.getOperation())) {
      return "unsupported_loop";
    }
    if (!isLoopMemoryEffectFreeOrOnlyRead.contains(loop))
      isLoopMemoryEffectFreeOrOnlyRead[loop] =
          isMemoryEffectFreeOrOnlyRead(loop);
    if (!isMemoryEffectFreeOrOnlyRead(load))
      return "load_effects";
    if (!readInvariant && !isLoopMemoryEffectFreeOrOnlyRead[loop])
      return "unproven_memory_stability";
    return {};
  }

  // Inspect remaining direct loads after the fixed point. Counting visits
  // inside shouldMoveOutOfRegion would both miss varying operands and count
  // worklist retries. A load hoisted from an inner loop can face a new
  // decision in its parent.
  void reportRemainingLoads(LoopLikeOpInterface loop, bool disabled) {
    if (!optimizationDiagnosticsEnabled())
      return;
    for (Region *region : loop.getLoopRegions()) {
      for (LoadOp load : region->getOps<LoadOp>()) {
        auto local = [&](Value v) {
          return v && !loop.isDefinedOutsideOfLoop(v);
        };
        StringRef reason;
        if (disabled)
          reason = "disabled";
        else if (local(load.getPtr()))
          reason = "loop_local_pointer";
        else if (local(load.getMask()))
          reason = "loop_local_mask";
        else if (local(load.getOther()))
          reason = "loop_local_padding";
        else {
          reason = loadBlocker(load, loop, region);
          if (reason.empty())
            reason = "not_moved_by_driver";
        }
        recordOptimizationDecision(load, "licm_load",
                                   disabled ? "skipped" : "rejected", reason);
      }
    }
  }

  void runOnOperation() override {
    globalMemoryEffects.clear();
    isLoopMemoryEffectFreeOrOnlyRead.clear();
    // Walk through all loops in a function in innermost-loop-first order.
    // This way, we first LICM from the inner loop, and place the ops in the
    // outer loop, which in turn can be further LICM'ed.
    getOperation()->walk([&](LoopLikeOpInterface loopLike) {
      if (isLICMDisabled(loopLike)) {
        reportRemainingLoads(loopLike, true);
        return;
      }
      moveLoopInvariantCode(
          loopLike.getLoopRegions(),
          // isDefinedOutsideOfRegion
          [&](Value value, Region *region) {
            return loopLike.isDefinedOutsideOfLoop(value);
          },
          // shouldMoveOutOfRegion
          [&](Operation *op, Region *region) {
            auto load = dyn_cast<LoadOp>(op);
            if (!load)
              return isSpeculatable(op) && isMemoryEffectFree(op);
            return loadBlocker(load, loopLike, region).empty();
          },
          // moveOutOfRegion
          [&](Operation *op, Region *) {
            // Create the new mask for load op.
            if (auto loadOp = dyn_cast<LoadOp>(op)) {
              IRRewriter rewriter(loopLike);
              Location loc = loopLike->getLoc();
              Value cond;
              if (auto forOp = dyn_cast<scf::ForOp>(loopLike.getOperation())) {
                auto predicate = forOp.getUnsignedCmp()
                                     ? arith::CmpIPredicate::ult
                                     : arith::CmpIPredicate::slt;
                cond = arith::CmpIOp::create(rewriter, loc, predicate,
                                             forOp.getLowerBound(),
                                             forOp.getUpperBound());
              } else if (auto whileOp =
                             dyn_cast<scf::WhileOp>(loopLike.getOperation())) {
                auto entry = initialWhileCondition(whileOp);
                if (!entry)
                  return;
                cond = arith::ConstantIntOp::create(rewriter, loc, *entry, 1);
              } else {
                return;
              }
              Value newMask = getPredMask(rewriter, loadOp.getPtr().getType(),
                                          loadOp.getMask(), cond);
              loadOp.getMaskMutable().assign(newMask);
              recordOptimizationDecision(loadOp, "licm_load", "accepted",
                                         "hoisted");
            }
            loopLike.moveOutOfLoop(op);
          });
      reportRemainingLoads(loopLike, false);
    });
    if (enableDRFLICM) {
      // Only direct entry-block loops are eligible. Avoid walking the
      // fallback clone or revisiting freshly inserted control flow.
      for (FuncOp fn : getOperation().getOps<FuncOp>())
        for (scf::ForOp loop :
             llvm::make_early_inc_range(fn.getBody().getOps<scf::ForOp>()))
          versionReplicatedReads(loop);
    }
  }
};

} // namespace mlir::triton
