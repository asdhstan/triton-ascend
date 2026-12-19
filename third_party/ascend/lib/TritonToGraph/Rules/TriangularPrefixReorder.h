// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef TRITON_TO_GRAPH_TRIANGULAR_PREFIX_REORDER_H
#define TRITON_TO_GRAPH_TRIANGULAR_PREFIX_REORDER_H

#include "TriangularPrefixPair.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::cfg::triangular_prefix {

// Only recognize the two independent, head-tiled score stores of a
// 16-token causal prefix. All comparisons are on SSA values, not names.
inline bool constant(Value v, int64_t expected) {
  APInt c;
  return matchPattern(v, m_ConstantInt(&c)) && c.getSExtValue() == expected;
}

inline bool splatInt(Value v, int64_t expected) {
  auto c = v.getDefiningOp<arith::ConstantOp>();
  if (!c)
    return false;
  auto dense = dyn_cast<DenseIntElementsAttr>(c.getValue());
  return dense && dense.isSplat() &&
         dense.getSplatValue<APInt>().getSExtValue() == expected;
}

template <typename Op>
bool binary(Value value, Value lhs, Value rhs) {
  auto op = value.getDefiningOp<Op>();
  return op && op.getLhs() == lhs && op.getRhs() == rhs;
}

inline bool scaled(Value v, Value index, int64_t stride) {
  auto mul = v.getDefiningOp<arith::MulIOp>();
  return mul && mul.getLhs() == index && constant(mul.getRhs(), stride);
}

// Recognize start = (row / BT) * BT + ((row % BT) / 16) * 16,
// end = min(row + 1, min(T, start + 16)).
inline bool prefix(scf::ForOp loop, Value row, Value length, int64_t bt) {
  auto start = loop.getLowerBound().getDefiningOp<arith::AddIOp>();
  auto stop = loop.getUpperBound().getDefiningOp<arith::MinSIOp>();
  if (!start || !stop || !constant(loop.getStep(), 1) || loop.getNumResults())
    return false;
  auto outer = start.getLhs().getDefiningOp<arith::MulIOp>();
  auto inner = start.getRhs().getDefiningOp<arith::MulIOp>();
  if (!outer || !inner || !constant(outer.getRhs(), bt) ||
      !constant(inner.getRhs(), 16))
    return false;
  auto chunk = outer.getLhs().getDefiningOp<arith::DivSIOp>();
  auto sub = inner.getLhs().getDefiningOp<arith::DivSIOp>();
  if (!chunk || chunk.getLhs() != row || !constant(chunk.getRhs(), bt) ||
      !sub || !constant(sub.getRhs(), 16) ||
      !binary<arith::RemSIOp>(sub.getLhs(), row, chunk.getRhs()))
    return false;
  auto next = stop.getLhs().getDefiningOp<arith::AddIOp>();
  auto cap = stop.getRhs().getDefiningOp<arith::MinSIOp>();
  if (!next || next.getLhs() != row || !constant(next.getRhs(), 1) ||
      !cap || cap.getLhs() != length)
    return false;
  auto end = cap.getRhs().getDefiningOp<arith::AddIOp>();
  return end && end.getLhs() == start && constant(end.getRhs(), 16);
}

inline bool scoreStore(StoreOp store, Value output, Value batch, Value row,
                       Value heads, scf::ForOp loop, int64_t h, int64_t width) {
  // Base + (batch + row) * H * width + heads * width + column.
  auto ptr = store.getPtr().getDefiningOp<AddPtrOp>();
  if (!ptr)
    return false;
  auto base = ptr.getPtr().getDefiningOp<SplatOp>();
  auto off = ptr.getOffset().getDefiningOp<arith::AddIOp>();
  if (!base || !off)
    return false;
  auto origin = base.getSrc().getDefiningOp<AddPtrOp>();
  auto lane = off.getLhs().getDefiningOp<arith::MulIOp>();
  auto column = off.getRhs().getDefiningOp<SplatOp>();
  if (!origin || origin.getPtr() != output || !lane || lane.getLhs() != heads ||
      !splatInt(lane.getRhs(), width) || !column)
    return false;
  auto offset = origin.getOffset().getDefiningOp<arith::AddIOp>();
  if (!offset || !scaled(offset.getLhs(), batch, h * width) ||
      !scaled(offset.getRhs(), row, h * width))
    return false;
  Value j = loop.getInductionVar();
  if (width != 16) {
    auto rem = column.getSrc().getDefiningOp<arith::RemSIOp>();
    return rem && rem.getLhs() == j && constant(rem.getRhs(), width);
  }
  auto add = column.getSrc().getDefiningOp<arith::AddIOp>();
  if (!add || add.getLhs() != j)
    return false;
  auto neg = add.getRhs().getDefiningOp<arith::SubIOp>();
  return neg && constant(neg.getLhs(), 0) &&
         neg.getRhs() == loop.getLowerBound();
}

inline Value loadRoot(Value ptr) {
  while (Operation *op = ptr.getDefiningOp()) {
    if (!isa<AddPtrOp, SplatOp, BroadcastOp>(op))
      return {};
    ptr = op->getOperand(0);
  }
  return ptr;
}

inline bool isSum(ReduceOp op) {
  if (op.getAxis() != 1 || op.getSrcs().size() != 1 ||
      op.getNumResults() != 1 || !op.getCombineOp().hasOneBlock())
    return false;
  Block &b = op.getCombineOp().front();
  return b.getNumArguments() == 2 && b.getOperations().size() == 2 &&
         isa<arith::AddFOp>(b.front()) &&
         binary<arith::AddFOp>(b.back().getOperand(0), b.getArgument(0),
                               b.getArgument(1));
}

// Recover the exact contiguous [head, channel] tile. Checking just the root
// pointer would also admit gathered/permuted input rows.
inline bool contiguousTile(LoadOp load, Value batch, Value row, Value heads,
                           Value channels, int64_t h, int64_t k) {
  auto p = load.getPtr().getDefiningOp<AddPtrOp>();
  if (!p)
    return false;
  auto rows = p.getPtr().getDefiningOp<BroadcastOp>();
  auto cols = p.getOffset().getDefiningOp<BroadcastOp>();
  if (!rows || !cols || cols.getSrc() != channels)
    return false;
  auto slice = rows.getSrc().getDefiningOp<AddPtrOp>();
  if (!slice)
    return false;
  auto base = slice.getPtr().getDefiningOp<SplatOp>();
  auto stride = slice.getOffset().getDefiningOp<arith::MulIOp>();
  if (!base || !stride || !splatInt(stride.getRhs(), k))
    return false;
  auto expanded = stride.getLhs().getDefiningOp<ExpandDimsOp>();
  auto root = base.getSrc().getDefiningOp<AddPtrOp>();
  if (!expanded || expanded.getAxis() != 1 || expanded.getSrc() != heads ||
      !root || !isa<BlockArgument>(root.getPtr()))
    return false;
  auto offset = root.getOffset().getDefiningOp<arith::AddIOp>();
  return offset && scaled(offset.getLhs(), batch, h * k) &&
         scaled(offset.getRhs(), row, h * k);
}

inline bool canFuseHeads(ArrayRef<LoadOp> loads, ArrayRef<StoreOp> stores,
                         SmallVectorImpl<ReduceOp> &sums, scf::ForOp loop,
                         Value batch, Value row, Value heads, Value valid,
                         int64_t bh, int64_t k) {
  LoadOp first = loads.front();
  auto mask = first.getMask() ? first.getMask().getDefiningOp<arith::AndIOp>()
                              : arith::AndIOp();
  if (!mask)
    return false;
  auto hm = mask.getLhs().getDefiningOp<BroadcastOp>();
  auto km = mask.getRhs().getDefiningOp<BroadcastOp>();
  if (!hm || !km)
    return false;
  auto hcol = hm.getSrc().getDefiningOp<ExpandDimsOp>();
  auto krow = km.getSrc().getDefiningOp<ExpandDimsOp>();
  if (!hcol || hcol.getAxis() != 1 || hcol.getSrc() != valid ||
      !krow || krow.getAxis() != 0)
    return false;
  auto check = krow.getSrc().getDefiningOp<arith::CmpIOp>();
  if (!check || check.getPredicate() != arith::CmpIPredicate::slt ||
      !splatInt(check.getRhs(), k))
    return false;
  auto columns = check.getLhs().getDefiningOp<MakeRangeOp>();
  if (!columns || columns.getStart() != 0 ||
      columns.getEnd() != static_cast<unsigned>(k))
    return false;
  auto p = first.getPtr().getDefiningOp<AddPtrOp>();
  if (!p)
    return false;
  auto cb = p.getOffset().getDefiningOp<BroadcastOp>();
  if (!cb)
    return false;
  auto channels = cb.getSrc().getDefiningOp<ExpandDimsOp>();
  if (!channels || channels.getAxis() != 0 || channels.getSrc() != columns)
    return false;
  for (auto [i, l] : llvm::enumerate(loads)) {
    LoadOp load = l;
    Value token = i < 4 ? row : Value(loop.getInductionVar());
    if (load.getMask() != mask ||
        !contiguousTile(load, batch, token, heads, channels, 2 * bh, k))
      return false;
  }
  StoreOp q = stores[0], b = stores[1];
  auto trunc = q.getValue().getDefiningOp<arith::TruncFOp>();
  if (!trunc)
    return false;
  auto qk = trunc.getIn().getDefiningOp<arith::MulFOp>();
  auto kk = b.getValue().getDefiningOp<arith::MulFOp>();
  return qk && kk && qk.getLhs().getDefiningOp() == sums[0].getOperation() &&
         kk.getLhs().getDefiningOp() == sums[1].getOperation();
}


// Fold two adjacent head programs into the leading dimension, leaving K and
// the reduction axis untouched. Verify on a clone before exporting a new ABI.
inline void fuseHeads(triton::FuncOp fn, MakeRangeOp range, SplatOp base,
                      arith::CmpIOp valid, int64_t bh, int64_t k,
                      bool pairRows) {
  ModuleOp module = fn->getParentOfType<ModuleOp>();
  OwningOpRef<ModuleOp> sandbox = ModuleOp::create(fn.getLoc());
  IRMapping mapping;
  auto copy = cast<triton::FuncOp>(fn->clone(mapping));
  sandbox->getBody()->push_back(copy);
  if (failed(addProgramGridHiddenExtentArguments(copy)))
    return;
  const int64_t h = 2 * bh;
  auto headRange = cast<MakeRangeOp>(mapping.lookup(range.getOperation()));
  auto scan = copy.walk([&](Operation *op) {
    for (Value v : op->getResults()) {
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      if (!ty || ty.getRank() == 0 || ty.getDimSize(0) != bh)
        continue;
      if (ty.getEncoding() || ty.getRank() > 2 ||
          (ty.getRank() == 2 && ty.getDimSize(1) != 1 && ty.getDimSize(1) != k))
        return WalkResult::interrupt();
      SmallVector<int64_t> shape(ty.getShape());
      shape.front() = h;
      auto wide = RankedTensorType::get(shape, ty.getElementType());
      if (auto c = dyn_cast<arith::ConstantOp>(op)) {
        auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
        if (!dense || !dense.isSplat())
          return WalkResult::interrupt();
        auto splat =
            DenseElementsAttr::get(wide, dense.getSplatValue<Attribute>());
        c->setAttr("value", splat);
      } else if (op != headRange.getOperation() &&
                 !isa<arith::AddIOp, arith::MulIOp, arith::CmpIOp,
                      arith::ExtSIOp, arith::AndIOp, arith::ExtFOp,
                      arith::TruncFOp, arith::MulFOp, arith::SubFOp,
                      arith::SelectOp, math::Exp2Op, SplatOp, BroadcastOp,
                      AddPtrOp, ExpandDimsOp, LoadOp, ReduceOp>(op)) {
        return WalkResult::interrupt();
      }
      v.setType(wide);
    }
    return WalkResult::advance();
  });
  if (scan.wasInterrupted())
    return;
  OpBuilder builder(headRange);
  Location loc = range.getLoc();
  headRange->setAttr("end", builder.getI32IntegerAttr(h));
  auto stride =
      cast<arith::MulIOp>(mapping.lookup(base.getSrc().getDefiningOp()));
  builder.setInsertionPoint(stride);
  stride->setOperand(1, builder.create<arith::ConstantIntOp>(loc, h, 64));
  // A partial launch (original Y == 1) must not read/write the second half.
  auto cmp = cast<arith::CmpIOp>(mapping.lookup(valid.getOperation()));
  builder.setInsertionPoint(cmp);
  Value originalY = copy.getArgument(copy.getNumArguments() - 1);
  Value two = builder.create<arith::ConstantIntOp>(loc, 2, 32);
  Value groups = builder.create<arith::MinSIOp>(loc, originalY, two);
  Value limit = builder.create<arith::MulIOp>(
      loc, groups, builder.create<arith::ConstantIntOp>(loc, bh, 32));
  limit = builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), limit);
  Value bounds = builder.create<SplatOp>(loc, cmp.getRhs().getType(), limit);
  cmp->setOperand(1, bounds);

  ProgramGridTransformContract contract;
  contract.transforms.push_back(ProgramGridTransform{0, 1, 2, false, false});
  if (failed(setProgramGridTransformContract(*sandbox, contract)) ||
      failed(mlir::verify(sandbox->getOperation())))
    return;
  if (pairRows)
    tryPairRows(*sandbox, copy);
  if (failed(commitProgramGridFunctionFromSandbox(fn, copy)))
    return;
  module->setAttr(kProgramGridTransformsAttr,
                  (*sandbox)->getAttr(kProgramGridTransformsAttr));
}

inline void tryReorder(triton::FuncOp fn) {
  if (!fn.isPublic() || fn.isExternal() || fn.getNumArguments() != 9 ||
      !fn.getArgument(8).getType().isInteger(32) ||
      !fn.getArgument(6).getType().isF32())
    return;

  SmallVector<GetProgramIdOp> ids;
  SmallVector<scf::ForOp> loops;
  SmallVector<LoadOp> loads;
  SmallVector<StoreOp> stores;
  SmallVector<ReduceOp> sums;
  SmallVector<math::Exp2Op> exps;
  auto scan = fn.walk([&](Operation *op) {
    if (auto id = dyn_cast<GetProgramIdOp>(op))
      ids.push_back(id);
    else if (auto loop = dyn_cast<scf::ForOp>(op))
      loops.push_back(loop);
    else if (auto load = dyn_cast<LoadOp>(op)) {
      if (load.getIsVolatile())
        return WalkResult::interrupt();
      loads.push_back(load);
    } else if (auto store = dyn_cast<StoreOp>(op))
      stores.push_back(store);
    else if (auto sum = dyn_cast<ReduceOp>(op))
      sums.push_back(sum);
    else if (auto exp = dyn_cast<math::Exp2Op>(op))
      exps.push_back(exp);
    else if (!isa<triton::FuncOp, cf::CondBranchOp, triton::ReturnOp,
                  triton::ReduceReturnOp, scf::YieldOp>(op) &&
             (!isMemoryEffectFree(op) || op->getNumRegions() ||
              isa<GetNumProgramsOp>(op)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (scan.wasInterrupted() || ids.size() != 2 || loops.size() != 1 ||
      loads.size() != 6 || stores.size() != 2 || sums.size() != 2 ||
      exps.size() != 1 || ids[0].getAxisAsInt() != 0 ||
      ids[1].getAxisAsInt() != 1)
    return;
  auto loop = loops.front();
  if (loop->getParentOp() != fn.getOperation() || !isSum(sums[0]) ||
      !isSum(sums[1]) || exps[0]->getBlock() != loop.getBody())
    return;
  // As in EntryArgPointerAliasAnalysis, different entry pointer arguments
  // are independent. Reject other access patterns, including in-place stores.
  auto tile = dyn_cast<RankedTensorType>(exps[0].getType());
  if (!tile || tile.getRank() != 2 || !tile.getElementType().isF32())
    return;
  int64_t bh = tile.getDimSize(0), k = tile.getDimSize(1);
  if ((bh != 4 && bh != 8) || (k != 256 && k != 512))
    return;
  constexpr unsigned roots[] = {0, 1, 2, 3, 1, 2};
  for (auto [i, load] : llvm::enumerate(loads)) {
    auto type = dyn_cast<RankedTensorType>(load.getType());
    if (!type || type.getShape() != tile.getShape() ||
        !(roots[i] == 2 ? type.getElementType().isF32()
                        : type.getElementType().isBF16()) ||
        loadRoot(load.getPtr()) != fn.getArgument(roots[i]) ||
        (i >= 4) != (load->getBlock() == loop.getBody()))
      return;
  }
  auto castInput = [](Value v) -> Value {
    auto ext = v.getDefiningOp<arith::ExtFOp>();
    return ext ? ext.getIn() : Value();
  };
  auto a = sums[0].getSrcs()[0].getDefiningOp<arith::MulFOp>();
  auto b = sums[1].getSrcs()[0].getDefiningOp<arith::MulFOp>();
  if (!a || !b || a.getRhs() != b.getRhs() ||
      a->getBlock() != loop.getBody() || b->getBlock() != loop.getBody() ||
      castInput(a.getLhs()) != loads[0].getResult())
    return;
  auto kb = b.getLhs().getDefiningOp<arith::MulFOp>();
  Value weight = a.getRhs();
  if (auto mask = weight.getDefiningOp<arith::SelectOp>())
    weight = mask.getTrueValue();
  auto mul = weight.getDefiningOp<arith::MulFOp>();
  if (!kb || castInput(kb.getLhs()) != loads[1].getResult() ||
      castInput(kb.getRhs()) != loads[3].getResult() || !mul ||
      castInput(mul.getLhs()) != loads[4].getResult() ||
      mul.getRhs() != exps[0].getResult() ||
      !binary<arith::SubFOp>(exps[0].getOperand(), loads[2], loads[5]))
    return;

  Value x = ids[0].getResult(), y = ids[1].getResult();
  if (!x.hasOneUse() || !y.hasOneUse())
    return;
  auto x64 = dyn_cast<arith::ExtSIOp>(*x.getUsers().begin());
  auto y64 = dyn_cast<arith::ExtSIOp>(*y.getUsers().begin());
  if (!x64 || !y64 || !x64.getType().isInteger(64) ||
      !y64.getType().isInteger(64))
    return;
  arith::RemSIOp row;
  arith::DivSIOp seq;
  for (auto *user : x64->getUsers()) {
    if (auto rem = dyn_cast<arith::RemSIOp>(user))
      row = rem;
    else if (auto div = dyn_cast<arith::DivSIOp>(user))
      seq = div;
    else
      return;
  }
  if (!row || !seq || seq.getLhs() != x64 || row.getLhs() != x64 ||
      row.getRhs() != seq.getRhs() || !seq.getResult().hasOneUse())
    return;
  auto t = row.getRhs().getDefiningOp<arith::ExtSIOp>();
  auto batch = dyn_cast<arith::MulIOp>(*seq.getResult().getUsers().begin());
  if (!t || t.getIn() != fn.getArgument(8) || !batch ||
      !binary<arith::MulIOp>(batch, seq, t))
    return;

  if (!stores[0].getMask() || stores[0].getMask() != stores[1].getMask() ||
      stores[0]->getBlock() != loop.getBody() ||
      stores[1]->getBlock() != loop.getBody())
    return;
  auto valid = stores[0].getMask().getDefiningOp<arith::CmpIOp>();
  if (!valid || valid.getPredicate() != arith::CmpIPredicate::slt ||
      !splatInt(valid.getRhs(), 2 * bh))
    return;
  auto heads = valid.getLhs().getDefiningOp<arith::AddIOp>();
  if (!heads)
    return;
  auto base = heads.getLhs().getDefiningOp<SplatOp>();
  auto lanes = heads.getRhs().getDefiningOp<arith::ExtSIOp>();
  if (!base || !scaled(base.getSrc(), y64, bh) || !lanes)
    return;
  auto range = lanes.getIn().getDefiningOp<MakeRangeOp>();
  if (!range || range.getStart() != 0 ||
      range.getEnd() != static_cast<unsigned>(bh))
    return;
  int64_t bt = prefix(loop, row, t, 64) ? 64 : 128;
  if ((bt == 128 && !prefix(loop, row, t, bt)) ||
      !scoreStore(stores[0], fn.getArgument(4), batch, row, heads, loop,
                  2 * bh, bt) ||
      !scoreStore(stores[1], fn.getArgument(5), batch, row, heads, loop,
                  2 * bh, 16))
    return;

  // Transpose [8 subchunks, 16 positions] within each complete window.
  // Only change this use of pid.x. Never transpose a partial grid or a
  // window straddling sequences; preserve pid.y, grid and all store masks.
  OpBuilder builder(x64);
  Location loc = x64.getLoc();
  auto c = [&](int n) {
    return builder.create<arith::ConstantIntOp>(loc, n, 32);
  };
  Value grid = builder.create<GetNumProgramsOp>(loc, ProgramIDDim::X);
  Value bits = builder.create<arith::OrIOp>(loc, grid, fn.getArgument(8));
  Value tail = builder.create<arith::AndIOp>(loc, bits, c(127));
  Value full = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                             tail, c(0));
  Value window = builder.create<arith::AndIOp>(loc, x, c(-128));
  Value group = builder.create<arith::AndIOp>(loc, x, c(7));
  Value subchunk = builder.create<arith::ShLIOp>(loc, group, c(4));
  Value position = builder.create<arith::ShRUIOp>(loc, x, c(3));
  position = builder.create<arith::AndIOp>(loc, position, c(15));
  Value local = builder.create<arith::OrIOp>(loc, subchunk, position);
  Value mapped = builder.create<arith::OrIOp>(loc, window, local);
  Value selected = builder.create<arith::SelectOp>(loc, full, mapped, x);
  x64->setOperand(0, selected);

  // The old program ID and local head lanes must only feed the global
  // head index. A second consumer could observe the changed Y coordinate.
  if (y64.getResult().hasOneUse() && base.getSrc().hasOneUse() &&
      base.getResult().hasOneUse() && range.getResult().hasOneUse() &&
      lanes.getResult().hasOneUse() &&
      canFuseHeads(loads, stores, sums, loop, batch, row, heads, valid, bh, k))
    fuseHeads(fn, range, base, valid, bh, k,
              k == 256 && canPairRows(fn, loop, row, loads, stores));
}

} // namespace mlir::triton::cfg::triangular_prefix
#endif
