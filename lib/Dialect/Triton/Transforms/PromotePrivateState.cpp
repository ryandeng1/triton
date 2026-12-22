#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/GlobalMemoryEffects.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include <limits>

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONPROMOTEPRIVATESTATE
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

namespace {

// Distinct logical elements must name distinct bytes. DRF between programs
// alone cannot justify forwarding a tensor with duplicate addresses.
struct Tile {
  int64_t rows = 1, cols = 1;
  Value rowStride, colStride; // Missing multiplier means unit stride.
};

// A layout conversion only redistributes logical elements. This is a
// query on the address expression, not a change to the memory op's layout.
Value stripLayout(Value v) {
  while (auto cvt = v.getDefiningOp<gpu::ConvertLayoutOp>())
    v = cvt.getSrc();
  return v;
}

// Accept (splat(origin) + range(0, size)) * splat(stride). The origin
// may wrap at i32 precision: differences still agree modulo 2^32.
bool matchCoordinate(Value v, int64_t size, int expandAxis, Value &stride) {
  if (!getElementTypeOrSelf(v.getType()).isInteger(32))
    return false;
  auto peelScale = [&]() {
    v = stripLayout(v);
    if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
      auto scalar = stripLayout(mul.getRhs()).getDefiningOp<SplatOp>();
      if (!scalar || stride)
        return false;
      stride = scalar.getSrc();
      // The guard evaluates the stride even when all lanes are masked
      // or the loop is empty. Never branch on a potentially undefined
      // value, e.g. the result of a masked load without a fallback.
      auto arg = dyn_cast<BlockArgument>(stride);
      if (!(arg && isa<FuncOp>(arg.getOwner()->getParentOp())) &&
          !stride.getDefiningOp<arith::ConstantOp>())
        return false;
      v = stripLayout(mul.getLhs());
    }
    return true;
  };
  if (!peelScale())
    return false;
  if (expandAxis >= 0) {
    auto expand = v.getDefiningOp<ExpandDimsOp>();
    if (!expand || expand.getAxis() != expandAxis)
      return false;
    v = expand.getSrc();
    if (!peelScale())
      return false;
  }
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    if (!stripLayout(add.getLhs()).getDefiningOp<SplatOp>())
      return false;
    v = stripLayout(add.getRhs());
  }
  auto range = v.getDefiningOp<MakeRangeOp>();
  return range && range.getStart() == 0 && range.getEnd() == size;
}

std::optional<Tile> matchTile(Value ptr) {
  auto pointer = dyn_cast<PointerType>(getElementTypeOrSelf(ptr.getType()));
  if (!pointer || pointer.getAddressSpace() != PtrAddrSpace::Global ||
      !pointer.getPointeeType().isIntOrFloat())
    return std::nullopt;
  unsigned bits = pointer.getPointeeType().getIntOrFloatBitWidth();
  if (bits != 16 && bits != 32 && bits != 64)
    return std::nullopt;
  auto ty = dyn_cast<RankedTensorType>(ptr.getType());
  if (!ty)
    return Tile{};
  auto cols = ptr.getDefiningOp<AddPtrOp>();
  if (!cols || !ty.hasStaticShape() || ty.getNumElements() < 1)
    return std::nullopt;

  Tile tile;
  if (ty.getRank() == 1) {
    tile.cols = ty.getDimSize(0);
    if (!cols.getPtr().getDefiningOp<SplatOp>() ||
        !matchCoordinate(cols.getOffset(), tile.cols, -1, tile.colStride))
      return std::nullopt;
    return tile;
  }
  if (ty.getRank() != 2)
    return std::nullopt;
  auto bases = cols.getPtr().getDefiningOp<BroadcastOp>();
  auto offsets = cols.getOffset().getDefiningOp<BroadcastOp>();
  if (!bases || !offsets)
    return std::nullopt;
  auto rows = bases.getSrc().getDefiningOp<AddPtrOp>();
  tile.rows = ty.getDimSize(0);
  tile.cols = ty.getDimSize(1);
  if (!rows || !rows.getPtr().getDefiningOp<SplatOp>() ||
      !matchCoordinate(rows.getOffset(), tile.rows, 1, tile.rowStride) ||
      !matchCoordinate(offsets.getSrc(), tile.cols, 0, tile.colStride))
    return std::nullopt;
  return tile;
}

// An immediately preceding initialization supplies the first iteration's
// value. Do not move it across intervening reads or other effects.
StoreOp findInitializer(scf::ForOp loop, StoreOp write) {
  for (auto *op = loop->getPrevNode(); op; op = op->getPrevNode()) {
    if (auto init = dyn_cast<StoreOp>(op)) {
      if (init.getPtr() == write.getPtr() && init.getMask() == write.getMask())
        return init;
      break;
    }
    if (op->getNumRegions() || !isMemoryEffectFree(op))
      break;
  }
  return {};
}

Value buildGuard(OpBuilder &b, scf::ForOp loop, const Tile &tile,
                 ArrayRef<ProgramIDDim> axes) {
  Location loc = loop.getLoc();
  auto constant = [&](int64_t x) -> Value {
    return arith::ConstantIntOp::create(b, loc, x, 32);
  };
  auto cmp = [&](arith::CmpIPredicate pred, Value a, Value c) -> Value {
    return arith::CmpIOp::create(b, loc, pred, a, c);
  };
  // No speculative load or final store when the loop does not execute.
  Value guard = cmp(arith::CmpIPredicate::slt, loop.getLowerBound(),
                    loop.getUpperBound());
  auto require = [&](Value test) {
    guard = arith::AndIOp::create(b, loc, guard, test);
  };
  Value one = constant(1);
  Value peer;
  for (auto axis : axes) {
    Value grid = GetNumProgramsOp::create(b, loc, axis);
    Value test = cmp(arith::CmpIPredicate::sgt, grid, one);
    peer = peer ? arith::OrIOp::create(b, loc, peer, test).getResult() : test;
  }
  if (peer)
    require(peer);

  // Within an outer slice the contiguous dimension has unit stride.
  // Between slices, a nonzero displacement exceeds the entire inner span.
  // Bounding the outer difference by INT_MAX keeps their sum nonzero
  // modulo 2^32, including when the two offsets are sign extended separately.
  auto separated = [&](Value stride, int64_t outer, int64_t inner) {
    require(cmp(arith::CmpIPredicate::sge, stride, constant(inner)));
    if (outer > 1)
      require(cmp(arith::CmpIPredicate::sle, stride,
                  constant(std::numeric_limits<int32_t>::max() / (outer - 1))));
  };
  if (tile.rowStride) {
    separated(tile.rowStride, tile.rows, tile.cols);
    if (tile.colStride)
      require(cmp(arith::CmpIPredicate::eq, tile.colStride, one));
  } else if (tile.colStride) {
    separated(tile.colStride, tile.cols, tile.rows);
  }
  return guard;
}

void promote(scf::ForOp loop) {
  APInt step;
  if (loop.getNumResults() || loop.getUnsignedCmp() ||
      !loop.getStep().getType().isInteger(32) ||
      !matchPattern(loop.getStep(), m_ConstantInt(&step)) || !step.isOne() ||
      !loop->getDiscardableAttrs().empty())
    return;
  StoreOp write;
  for (auto store : loop.getBody()->getOps<StoreOp>()) {
    if (write)
      return;
    write = store;
  }
  if (!write || !loop.isDefinedOutsideOfLoop(write.getPtr()))
    return;
  LoadOp read;
  for (auto load : loop.getBody()->getOps<LoadOp>())
    if (load.getPtr() == write.getPtr()) {
      if (read)
        return;
      read = load;
    }
  if (!read ||
      (read.getMask() &&
       (!read.getOther() || !loop.isDefinedOutsideOfLoop(read.getOther()))))
    return;
  auto axes = GlobalMemoryEffects::getPrivateUpdateAxes(loop, read);
  auto tile = matchTile(read.getPtr());
  if (!axes || !tile ||
      (tile->rows > 1 && tile->cols > 1 && !tile->rowStride &&
       !tile->colStride))
    return;

  StoreOp init = findInitializer(loop, write);
  OpBuilder b(loop);
  Location loc = loop.getLoc();
  Value guard = buildGuard(b, loop, *tile, *axes);
  auto branch = scf::IfOp::create(b, loc, guard, /*withElseRegion=*/true);
  b.setInsertionPoint(branch.thenYield());
  Value seed = init ? init.getValue() : b.clone(*read)->getResult(0);
  auto fast =
      scf::ForOp::create(b, loc, loop.getLowerBound(), loop.getUpperBound(),
                         loop.getStep(), ValueRange{seed});
  IRMapping map;
  map.map(loop.getInductionVar(), fast.getInductionVar());
  b.setInsertionPointToStart(fast.getBody());
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (&op == read.getOperation()) {
      Value value = fast.getRegionIterArg(0);
      // Masked-off lanes must see 'other' on *every* iteration, even
      // when the previous update changed them before a cross-lane reduction.
      if (read.getMask())
        value = arith::SelectOp::create(b, read.getLoc(), read.getMask(), value,
                                        read.getOther());
      map.map(read.getResult(), value);
    } else if (&op != write.getOperation()) {
      b.clone(op, map);
    }
  }
  scf::YieldOp::create(b, loc, map.lookupOrDefault(write.getValue()));
  b.setInsertionPointAfter(fast);
  IRMapping finalValue;
  finalValue.map(write.getValue(), fast.getResult(0));
  b.clone(*write, finalValue);
  if (init)
    init->moveBefore(branch.elseYield());
  loop->moveBefore(branch.elseYield());
}

struct PromotePrivateState
    : impl::TritonPromotePrivateStateBase<PromotePrivateState> {
  void runOnOperation() override {
    for (FuncOp fn : getOperation().getOps<FuncOp>())
      for (auto loop :
           llvm::make_early_inc_range(fn.getBody().getOps<scf::ForOp>()))
        promote(loop);
  }
};

} // namespace
} // namespace mlir::triton
