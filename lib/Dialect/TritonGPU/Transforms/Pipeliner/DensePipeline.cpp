#include "DensePipeline.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "triton/Analysis/GlobalMemoryEffects.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "llvm/ADT/STLExtras.h"
#include <limits>

namespace mlir::triton::gpu {
namespace {

// Assume valid flat global addresses with no alternate mappings of the same
// physical storage. Each program p reads a complete S-byte interval starting at
// X + p*S and writes another starting at Y + p*S. If the two overlap in
// one program, 0 < |X-Y| < S for distinct bases. For X < Y, program 0's
// write then intersects program 1's read; for X > Y, program 1's write
// intersects program 0's read. Either contradicts race freedom. Without
// that assumption we can instead test |X-Y| >= S directly. This proof is
// local to these two accesses: it implies nothing about other arguments,
// other loops or a program with gapped or partially masked intervals.
struct Slice {
  Value base;
  Value rowStride;
  Value tileStride;
  bool dense;
};

bool isConstant(Value v, int64_t expected) {
  APInt i;
  return matchPattern(v, m_ConstantInt(&i)) && i == expected;
}

bool isRange(Value v, int64_t width) {
  auto range = v.getDefiningOp<MakeRangeOp>();
  return range && range.getStart() == 0 && range.getEnd() == width;
}

bool fullMask(Value mask, int64_t width) {
  if (!mask || isConstant(mask, 1))
    return true;
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  return cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
         isRange(cmp.getLhs(), width) && isConstant(cmp.getRhs(), width);
}

// One dense read provides the witness. Additional reads may permute
// elements within the same tile. Prove containment even for signed rem.
bool isRotation(Value offsets, int64_t width) {
  auto rem = offsets.getDefiningOp<arith::RemSIOp>();
  if (!rem || !isConstant(rem.getRhs(), width))
    return false;
  auto add = rem.getLhs().getDefiningOp<arith::AddIOp>();
  APInt shift;
  return add && isRange(add.getLhs(), width) &&
         matchPattern(add.getRhs(), m_ConstantInt(&shift)) &&
         shift.isNonNegative() && shift.slt(width);
}

bool isArgument(Value v, FuncOp fn) {
  auto arg = dyn_cast<BlockArgument>(v);
  return arg && arg.getOwner() == &fn.getBody().front();
}

// Accept only base + sext(pid.x)*sext(rowStride) + (iv*tileStride + lane).
// Requiring the first multiply in i64 avoids i32 wrap across programs.
// The guard checks both i32 stride arguments against the inferred dimensions.
std::optional<Slice> matchSlice(scf::ForOp loop, FuncOp fn, Value ptr,
                                Value mask, int64_t width) {
  auto access = ptr.getDefiningOp<AddPtrOp>();
  if (!access || !fullMask(mask, width))
    return std::nullopt;
  auto base = access.getPtr().getDefiningOp<SplatOp>();
  auto indices = access.getOffset().getDefiningOp<arith::AddIOp>();
  if (!base || !indices)
    return std::nullopt;
  auto row = base.getSrc().getDefiningOp<AddPtrOp>();
  auto tile = indices.getLhs().getDefiningOp<SplatOp>();
  if (!row || !tile || !isArgument(row.getPtr(), fn))
    return std::nullopt;
  auto rowOffset = row.getOffset().getDefiningOp<arith::MulIOp>();
  auto tileOffset = tile.getSrc().getDefiningOp<arith::MulIOp>();
  if (!rowOffset || !rowOffset.getType().isInteger(64) || !tileOffset ||
      tileOffset.getLhs() != loop.getInductionVar() ||
      !isArgument(tileOffset.getRhs(), fn))
    return std::nullopt;
  auto pid64 = rowOffset.getLhs().getDefiningOp<arith::ExtSIOp>();
  auto stride64 = rowOffset.getRhs().getDefiningOp<arith::ExtSIOp>();
  if (!pid64 || !stride64 || !stride64.getIn().getType().isInteger(32) ||
      !isArgument(stride64.getIn(), fn))
    return std::nullopt;
  auto pid = pid64.getIn().getDefiningOp<GetProgramIdOp>();
  if (!pid || pid.getAxis() != ProgramIDDim::X)
    return std::nullopt;
  bool dense = isRange(indices.getRhs(), width);
  if (!dense && !isRotation(indices.getRhs(), width))
    return std::nullopt;
  return Slice{row.getPtr(), stride64.getIn(), tileOffset.getRhs(), dense};
}

struct DenseLoop {
  scf::ForOp loop;
  Slice input, output;
  int32_t width, rowSize;
  int64_t rowBytes;
};

// Every program must execute the complete loop. No early exits, nested
// regions, external code or synchronization that could order the witnesses.
// Other ordinary straight-line loops (e.g. the second rotary loop) are OK.
bool isUnorderedKernel(FuncOp fn) {
  if (!fn || !fn.isPublic() || !llvm::hasSingleElement(fn.getBody()))
    return false;
  auto module = fn->getParentOfType<ModuleOp>();
  auto ctas = module->getAttrOfType<IntegerAttr>("ttg.num-ctas");
  if (!ctas || !ctas.getValue().isOne())
    return false;
  auto uses = SymbolTable::getSymbolUses(fn, module);
  if (!uses || !uses->empty() ||
      !GlobalMemoryEffects::hasOnlyOrdinaryEffects(fn))
    return false;
  return !fn.walk([&](Operation *op) {
              if (op == fn)
                return WalkResult::advance();
              if (auto loop = dyn_cast<scf::ForOp>(op)) {
                APInt count;
                if (loop->getParentOp() != fn ||
                    loop->hasAttr(kWarpSpecializeAttrName) ||
                    loop.getUnsignedCmp() ||
                    !loop.getStep().getType().isInteger(32) ||
                    !isConstant(loop.getLowerBound(), 0) ||
                    !isConstant(loop.getStep(), 1) ||
                    !matchPattern(loop.getUpperBound(), m_ConstantInt(&count)))
                  return WalkResult::interrupt();
                return WalkResult::advance();
              }
              if (op->getNumRegions() ||
                  isa<ElementwiseInlineAsmOp, ExternElementwiseOp>(op))
                return WalkResult::interrupt();
              return WalkResult::advance();
            }).wasInterrupted();
}

std::optional<DenseLoop> matchDenseLoop(scf::ForOp loop) {
  auto fn = dyn_cast<FuncOp>(loop->getParentOp());
  if (loop.getNumResults() || !isUnorderedKernel(fn))
    return std::nullopt;
  APInt tripCount;
  if (!matchPattern(loop.getUpperBound(), m_ConstantInt(&tripCount)))
    return std::nullopt;
  int64_t count = tripCount.getSExtValue();
  if (count < 2)
    return std::nullopt;
  StoreOp store;
  SmallVector<LoadOp> loads;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto write = dyn_cast<StoreOp>(op)) {
      if (store)
        return std::nullopt;
      store = write;
    } else if (auto read = dyn_cast<LoadOp>(op)) {
      loads.push_back(read);
    } else if (!isMemoryEffectFree(&op)) {
      return std::nullopt;
    }
  }
  if (!store || loads.empty())
    return std::nullopt;
  auto type = dyn_cast<RankedTensorType>(store.getPtr().getType());
  if (!type || type.getRank() != 1)
    return std::nullopt;
  auto pointer = dyn_cast<PointerType>(type.getElementType());
  if (!pointer || pointer.getAddressSpace() != PtrAddrSpace::Global ||
      !pointer.getPointeeType().isIntOrFloat())
    return std::nullopt;
  unsigned bits = pointer.getPointeeType().getIntOrFloatBitWidth();
  int64_t width = type.getDimSize(0);
  if ((bits != 16 && bits != 32) || width <= 0 ||
      width > std::numeric_limits<int32_t>::max() / count)
    return std::nullopt;
  auto output = matchSlice(loop, fn, store.getPtr(), store.getMask(), width);
  if (!output || !output->dense)
    return std::nullopt;
  std::optional<Slice> input;
  bool hasDenseRead = false;
  for (LoadOp load : loads) {
    if (load.getPtr().getType() != type)
      return std::nullopt;
    auto read = matchSlice(loop, fn, load.getPtr(), load.getMask(), width);
    if (!read || read->base == output->base ||
        (input &&
         (read->base != input->base || read->rowStride != input->rowStride ||
          read->tileStride != input->tileStride)))
      return std::nullopt;
    input = read;
    hasDenseRead |= read->dense;
  }
  if (!hasDenseRead)
    return std::nullopt;
  int64_t rowSize = width * count;
  return DenseLoop{loop,           *input,           *output,
                   int32_t(width), int32_t(rowSize), rowSize * (bits / 8)};
}

void emitGuard(DenseLoop plan, bool assumeDRF) {
  scf::ForOp loop = plan.loop;
  OpBuilder b(loop);
  Location loc = loop.getLoc();
  Value guard;
  auto require = [&](arith::CmpIPredicate pred, Value x, Value y) {
    Value test = arith::CmpIOp::create(b, loc, pred, x, y);
    guard =
        guard ? arith::AndIOp::create(b, loc, guard, test).getResult() : test;
  };
  if (assumeDRF) {
    Value grid = GetNumProgramsOp::create(b, loc, ProgramIDDim::X);
    Value one = arith::ConstantIntOp::create(b, loc, 1, 32);
    require(arith::CmpIPredicate::sgt, grid, one);
  }
  Value width = arith::ConstantIntOp::create(b, loc, plan.width, 32);
  Value size = arith::ConstantIntOp::create(b, loc, plan.rowSize, 32);
  for (Slice slice : {plan.input, plan.output}) {
    require(arith::CmpIPredicate::eq, slice.tileStride, width);
    require(arith::CmpIPredicate::eq, slice.rowStride, size);
  }
  auto address = [&](Value ptr) {
    return PtrToIntOp::create(b, loc, b.getI64Type(), ptr);
  };
  Value x = address(plan.input.base), y = address(plan.output.base);
  if (assumeDRF) {
    require(arith::CmpIPredicate::ne, x, y);
  } else {
    // Equal row strides cancel. Subtract in unsigned address order so
    // neither computing an end pointer nor the subtraction can wrap.
    Value lo = arith::MinUIOp::create(b, loc, x, y);
    Value hi = arith::MaxUIOp::create(b, loc, x, y);
    Value distance = arith::SubIOp::create(b, loc, hi, lo);
    Value bytes = arith::ConstantIntOp::create(b, loc, plan.rowBytes, 64);
    require(arith::CmpIPredicate::uge, distance, bytes);
  }
  auto branch = scf::IfOp::create(b, loc, guard, /*withElseRegion=*/true);
  b.setInsertionPoint(branch.elseYield());
  auto fallback = cast<scf::ForOp>(b.clone(*loop));
  clearUnsafePipelineSchedule(fallback);
  fallback->removeAttr(kNumStagesAttrName);
  loop->moveBefore(branch.thenYield());
}

} // namespace

bool isDensePipelineCandidate(scf::ForOp loop) {
  return matchDenseLoop(loop).has_value();
}

DenseSet<Operation *> guardDensePipelines(ModuleOp module, bool assumeDRF) {
  SmallVector<DenseLoop> plans;
  // Match before adding any branches. The temporary marker only narrows
  // the search; no serialized attribute is treated as a proof.
  module.walk([&](scf::ForOp loop) {
    if (loop->hasAttr(kDensePipelineCandidate) &&
        loop->hasAttr(kScheduledMaxStageAttrName))
      if (auto plan = matchDenseLoop(loop))
        plans.push_back(*plan);
  });
  DenseSet<Operation *> guarded;
  for (auto &plan : plans) {
    emitGuard(plan, assumeDRF);
    guarded.insert(plan.loop);
  }
  return guarded;
}

} // namespace mlir::triton::gpu
