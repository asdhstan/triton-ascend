// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef TRITON_TO_GRAPH_TRIANGULAR_PREFIX_REORDER_H
#define TRITON_TO_GRAPH_TRIANGULAR_PREFIX_REORDER_H

#include "TritonToGraph/ProgramGridTransform.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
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

template <typename Op> bool binary(Value value, Value lhs, Value rhs) {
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
  if (!next || next.getLhs() != row || !constant(next.getRhs(), 1) || !cap ||
      cap.getLhs() != length)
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
  if (!hcol || hcol.getAxis() != 1 || hcol.getSrc() != valid || !krow ||
      krow.getAxis() != 0)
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

// Transpose eight subchunks within each aligned 128-token window. Paired
// programs enumerate even rows and must test the original X extent. For
// partial windows the caller computes one or two consecutive rows instead.
inline Value reorderRows(arith::ExtSIOp id, Value length, Value extent = {}) {
  OpBuilder b(id);
  Location loc = id.getLoc();
  auto c = [&](int n) { return b.create<arith::ConstantIntOp>(loc, n, 32); };
  bool paired = static_cast<bool>(extent);
  if (!paired)
    extent = b.create<GetNumProgramsOp>(loc, ProgramIDDim::X);
  Value bits = b.create<arith::OrIOp>(loc, extent, length);
  Value tail = b.create<arith::AndIOp>(loc, bits, c(127));
  Value full =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, tail, c(0));
  Value x = id.getIn(), first = x;
  if (paired)
    first = b.create<arith::ShLIOp>(loc, x, c(1));
  Value window = b.create<arith::AndIOp>(loc, first, c(-128));
  Value group = b.create<arith::AndIOp>(loc, x, c(7));
  Value sub = b.create<arith::ShLIOp>(loc, group, c(4));
  Value pos = b.create<arith::ShRUIOp>(loc, x, c(paired ? 2 : 3));
  pos = b.create<arith::AndIOp>(loc, pos, c(paired ? 14 : 15));
  Value local = b.create<arith::OrIOp>(loc, sub, pos);
  Value mapped = b.create<arith::OrIOp>(loc, window, local);
  id->setOperand(0, b.create<arith::SelectOp>(loc, full, mapped, first));
  return full;
}

// Retain the original SSA handles across cloning. The first four loads read
// Q/K/G/B for the current row, the last two read the shared K/G history.
struct PrefixRows {
  arith::ExtSIOp id;
  arith::DivSIOp sequence;
  arith::MulIOp batch;
  arith::RemSIOp row;
  scf::ForOp loop;
  ArrayRef<LoadOp> loads;
};

// Only reached after the full contiguous head-tile and prefix proofs.
// The two history loads must be interchangeable with their current-row
// counterparts on the diagonal. Reject extra control flow or PID users.
inline bool canPairRows(triton::FuncOp fn, PrefixRows rows,
                        SmallVectorImpl<StoreOp> &stores) {
  auto &entry = fn.getRegion().front();
  auto branch = dyn_cast<cf::CondBranchOp>(entry.getTerminator());
  auto [id, sequence, batch, mod, loop, loads] = rows;
  Value row = mod;
  if (!id.getResult().hasNUses(2) || sequence->getBlock() != &entry ||
      batch->getBlock() != &entry ||
      !llvm::hasSingleElement(entry.getOps<arith::DivSIOp>()))
    return false;
  if (!branch || fn.getRegion().getBlocks().size() != 3 ||
      branch.getFalseDest() != loop->getBlock() ||
      !isa<triton::ReturnOp>(branch.getTrueDest()->front()) ||
      !isa<triton::ReturnOp>(loop->getNextNode()) ||
      loop->getBlock()->getNumArguments() != 0)
    return false;
  auto cond = branch.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cond || cond.getPredicate() != arith::CmpIPredicate::sge ||
      cond.getLhs() != row || cond.getRhs() != mod.getRhs())
    return false;
  for (unsigned i = 0; i < 4; ++i)
    if (loads[i]->getBlock() != loop->getBlock())
      return false;
  for (unsigned i = 0; i < 2; ++i) {
    auto a = loads[1 + i], b = loads[4 + i];
    if (a.getMask() != b.getMask() || a.getOther() != b.getOther() ||
        a.getType() != b.getType() || !a.getOther() ||
        !matchPattern(a.getOther(), m_PosZeroFloat()))
      return false;
  }
  // Require the same zero-padded channel mask on the common weight.
  // P1 already established that both reductions share this operand.
  LoadOp query = loads.front();
  auto both = query.getMask().getDefiningOp<arith::AndIOp>();
  auto sums = loop.getBody()->getOps<ReduceOp>();
  if (!both || sums.empty())
    return false;
  auto first = *sums.begin();
  auto product = first.getSrcs()[0].getDefiningOp<arith::MulFOp>();
  if (!product)
    return false;
  auto weight = product.getRhs().getDefiningOp<arith::SelectOp>();
  if (!weight || weight.getCondition() != both.getRhs() ||
      !matchPattern(weight.getFalseValue(), m_PosZeroFloat()))
    return false;
  for (Operation *user : row.getUsers())
    if (user->getBlock() == &entry && user != cond.getOperation())
      return false;

  // Pin the output scale and strict-lower diagonal predicate.
  auto trunc = stores[0].getValue().getDefiningOp<arith::TruncFOp>();
  auto kk = stores[1].getValue().getDefiningOp<arith::MulFOp>();
  if (!trunc || !kk)
    return false;
  auto qk = trunc.getIn().getDefiningOp<arith::MulFOp>();
  auto mask = kk.getRhs().getDefiningOp<SplatOp>();
  if (!qk || !mask)
    return false;
  auto scale = qk.getRhs().getDefiningOp<SplatOp>();
  auto select = mask.getSrc().getDefiningOp<arith::SelectOp>();
  if (!scale || scale.getSrc() != fn.getArgument(6) || !select ||
      !matchPattern(select.getTrueValue(), m_OneFloat()) ||
      !matchPattern(select.getFalseValue(), m_PosZeroFloat()))
    return false;
  auto lt = select.getCondition().getDefiningOp<arith::CmpIOp>();
  return lt && lt.getPredicate() == arith::CmpIPredicate::slt &&
         lt.getLhs() == loop.getInductionVar() && lt.getRhs() == row;
}

// Only called for a packed, full pair after the contiguous prefix proof.
// Evaluate both weights in the same region so the two queries can share a
// single vector load of Gj and a single BF16 conversion of Kj. On j == row,
// the resident current-row K/G have the same address and padding (canPairRows).
// Keep exp2(g - g) and both reductions intact, including the diagonal mask.
inline void groupPrefixWeights(scf::ForOp loop, Value row, Value rowK) {
  SmallVector<math::Exp2Op> exps(loop.getBody()->getOps<math::Exp2Op>());
  if (exps.size() != 2)
    return;
  auto tile = dyn_cast<RankedTensorType>(exps.front().getType());
  if (!tile || tile.getEncoding() || !tile.getElementType().isF32() ||
      tile.getShape() != ArrayRef<int64_t>{16, 256})
    return;

  SmallVector<arith::SubFOp> diffs;
  SmallVector<arith::MulFOp> weights;
  Value kj, gj;
  for (auto exp : exps) {
    auto diff = exp.getOperand().getDefiningOp<arith::SubFOp>();
    if (!diff || !diff->hasOneUse() || !exp->hasOneUse() ||
        !loop.isDefinedOutsideOfLoop(diff.getLhs()) ||
        !diff.getRhs().getDefiningOp<LoadOp>())
      return;
    auto mul = dyn_cast<arith::MulFOp>(*exp->getUsers().begin());
    if (!mul || !mul->hasOneUse() || mul.getRhs() != exp ||
        mul.getType() != tile)
      return;
    auto cast = mul.getLhs().getDefiningOp<arith::ExtFOp>();
    auto mask = dyn_cast<arith::SelectOp>(*mul->getUsers().begin());
    if (!cast || !cast->hasOneUse() || !cast.getIn().getDefiningOp<LoadOp>() ||
        !mask || mask.getTrueValue() != mul || !mask.getResult().hasNUses(2) ||
        (kj && (kj != cast.getIn() || gj != diff.getRhs())))
      return;
    kj = cast.getIn();
    gj = diff.getRhs();
    diffs.push_back(diff);
    weights.push_back(mul);
  }
  if (!kj.hasNUses(2) || !gj.hasNUses(2) || rowK.getType() != kj.getType())
    return;

  OpBuilder b(weights.front());
  Location loc = loop.getLoc();
  Value history = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                          loop.getInductionVar(), row);
  auto pair = b.create<scf::IfOp>(loc, TypeRange{tile, tile}, history, true);
  for (bool diagonal : {false, true}) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(diagonal ? pair.elseBlock() : pair.thenBlock());
    IRMapping map;
    map.map(kj, diagonal ? rowK : kj);
    map.map(gj, diagonal ? diffs.front().getLhs() : gj);
    Value key =
        b.clone(*weights.front().getLhs().getDefiningOp(), map)->getResult(0);
    SmallVector<Value> results;
    for (unsigned i = 0; i < 2; ++i) {
      map.map(weights[i].getLhs(), key);
      b.clone(*diffs[i], map);
      b.clone(*exps[i], map);
      results.push_back(b.clone(*weights[i], map)->getResult(0));
    }
    b.create<scf::YieldOp>(loc, results);
  }

  for (auto [weight, value] : llvm::zip(weights, pair.getResults())) {
    auto cast = weight.getLhs().getDefiningOp<arith::ExtFOp>();
    weight.getResult().replaceAllUsesWith(value);
    weight.erase();
    cast.erase();
  }
  for (auto [exp, diff] : llvm::zip(exps, diffs)) {
    exp.erase();
    diff.erase();
  }

  // Only the history branch needs a GM read. Run the resident diagonal
  // first so the first history DMA can overlap its vector instructions.
  // The packed loop has no cross-column reduction: reverse the logical j
  // everywhere, including both masks, store offsets and the UB slice index.
  Operation *first = &pair.thenBlock()->front();
  kj.getDefiningOp()->moveBefore(first);
  gj.getDefiningOp()->moveBefore(first);
  b.setInsertionPointToStart(loop.getBody());
  Value iv = loop.getInductionVar();
  Value step = b.create<arith::SubIOp>(loc, iv, loop.getLowerBound());
  Value column = b.create<arith::SubIOp>(loc, row, step);
  iv.replaceAllUsesExcept(column, step.getDefiningOp());
}

// The only caller has proved two adjacent K=256 rows from the same
// 16-token subchunk. The even row contributes L in [1,15] columns and
// the odd row contributes L+1. The partial-grid path is left untouched.
inline void packPrefixStores(scf::ForOp loop, Value row, Value rowK) {
  SmallVector<StoreOp> writes;
  for (auto s : loop.getBody()->getOps<StoreOp>())
    writes.push_back(s);
  for (auto s : loop->getBlock()->getOps<StoreOp>())
    writes.push_back(s);
  if (writes.size() != 6 || loop.getNumResults())
    return;
  SmallVector<Value> base, lanes, widths;
  int64_t h = 0;
  for (auto [i, item] : llvm::enumerate(writes)) {
    StoreOp s = item;
    auto ty = dyn_cast<RankedTensorType>(s.getValue().getType());
    if (!ty || ty.getRank() != 1 || ty.getEncoding() ||
        (ty.getDimSize(0) != 8 && ty.getDimSize(0) != 16) ||
        (i % 2 ? !ty.getElementType().isF32()
               : !ty.getElementType().isBF16()) ||
        (i && ty.getDimSize(0) != h) || !s.getBoundaryCheck().empty() ||
        !s.getMask() || !s->getDiscardableAttrs().empty() ||
        s.getMask() != writes.front().getMask() ||
        !loop.isDefinedOutsideOfLoop(s.getMask()) ||
        (i < 4) != (s->getBlock() == loop.getBody()))
      return;
    h = ty.getDimSize(0);
    if (!(i % 2)) {
      auto trunc = s.getValue().getDefiningOp<arith::TruncFOp>();
      if (!trunc || !getElementTypeOrSelf(trunc.getIn()).isF32() ||
          trunc->hasAttr("roundingmode"))
        return;
    }
    if (i >= 4) {
      if (s->getAttrDictionary() != writes[i - 2]->getAttrDictionary())
        return;
      continue;
    }
    // scoreStore proved origin + head * width + column. Require the
    // origin and head offsets to dominate the loop, too.
    auto ptr = s.getPtr().getDefiningOp<AddPtrOp>();
    if (!ptr)
      return;
    auto origin = ptr.getPtr().getDefiningOp<SplatOp>();
    auto off = ptr.getOffset().getDefiningOp<arith::AddIOp>();
    if (!origin || !off)
      return;
    Value lane = off.getLhs();
    if (!loop.isDefinedOutsideOfLoop(origin.getSrc()) ||
        !loop.isDefinedOutsideOfLoop(lane))
      return;
    base.push_back(origin.getSrc());
    lanes.push_back(lane);
    if (!(i % 2)) {
      auto col = off.getRhs().getDefiningOp<SplatOp>();
      if (!col)
        return;
      auto rem = col.getSrc().getDefiningOp<arith::RemSIOp>();
      if (!rem || !loop.isDefinedOutsideOfLoop(rem.getRhs()))
        return;
      widths.push_back(rem.getRhs());
    }
  }

  auto loc = loop.getLoc();
  OpBuilder b(loop);
  // Stream the even row as in the paired loop. Keeping its stores between
  // the two queries avoids fusing all four reductions into one large VF.
  // Only the odd row needs the extra diagonal. Buffer both of its outputs
  // in [column, head] order so each append writes H contiguous floats.
  // The existing BF16 truncation is applied once after the transpose.
  // Every element in the store mask is initialized by the loop or diagonal.
  auto odd = MutableArrayRef<StoreOp>(writes).slice(2, 2);
  auto diagonal = ArrayRef<StoreOp>(writes).take_back(2);
  SmallVector<Value> initial;
  for (unsigned i = 0; i < odd.size(); ++i)
    initial.push_back(b.create<tensor::EmptyOp>(loc, ArrayRef<int64_t>{16, h},
                                                b.getF32Type()));
  Value start = loop.getLowerBound();
  Value count = b.create<arith::SubIOp>(loc, loop.getUpperBound(), start);
  auto append = [&](Value buffer, Value value, Value col) -> Value {
    if (getElementTypeOrSelf(value).isBF16())
      value = value.getDefiningOp<arith::TruncFOp>().getIn();
    Value idx = b.create<arith::IndexCastOp>(loc, b.getIndexType(), col);
    OpFoldResult one = b.getIndexAttr(1);
    return b.create<tensor::InsertSliceOp>(
        loc, value, buffer, SmallVector<OpFoldResult>{idx, b.getIndexAttr(0)},
        SmallVector<OpFoldResult>{one, b.getIndexAttr(h)},
        SmallVector<OpFoldResult>{one, one});
  };
  auto packed = b.create<scf::ForOp>(loc, start, loop.getUpperBound(),
                                     loop.getStep(), initial);
  b.setInsertionPointToStart(packed.getBody());
  IRMapping map;
  map.map(loop.getInductionVar(), packed.getInductionVar());
  for (Operation &op : loop.getBody()->without_terminator())
    if (&op != odd[0].getOperation() && &op != odd[1].getOperation())
      b.clone(op, map);
  Value col = b.create<arith::SubIOp>(loc, packed.getInductionVar(), start);
  SmallVector<Value> next;
  for (auto [i, store] : llvm::enumerate(odd))
    next.push_back(append(packed.getRegionIterArgs()[i],
                          map.lookupOrDefault(store.getValue()), col));
  b.create<scf::YieldOp>(loc, next);

  // Finish the second diagonal in UB. Only then transpose and write
  // the two rectangles. Do not touch any padding, including inactive heads.
  b.setInsertionPoint(loop->getBlock()->getTerminator());
  Value range = b.create<MakeRangeOp>(
      loc, RankedTensorType::get({16}, b.getI32Type()), 0, 16);
  auto expand = [&](Value v, unsigned axis) -> Value {
    auto t = RankedTensorType::get({h, 16}, getElementTypeOrSelf(v));
    Value x = b.create<ExpandDimsOp>(loc, v, axis);
    return b.create<BroadcastOp>(loc, t, x);
  };
  Value headOK = expand(writes.front().getMask(), 1);
  Value offsets = expand(range, 0);
  Value len = b.create<arith::TruncIOp>(loc, b.getI32Type(), count);
  len = b.create<arith::AddIOp>(loc, len,
                                b.create<arith::ConstantIntOp>(loc, 1, 32));
  Value end = b.create<SplatOp>(loc, range.getType(), len);
  Value valid =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, range, end);
  Value mask = b.create<arith::AndIOp>(loc, headOK, expand(valid, 0));
  for (auto [i, old] : llvm::enumerate(odd)) {
    auto last = diagonal[i];
    Value tile = append(packed.getResult(i), last.getValue(), count);
    tile = b.create<TransOp>(loc, tile, ArrayRef<int32_t>{1, 0});
    Value value = tile;
    if (i == 0)
      value = b.create<arith::TruncFOp>(
          loc, RankedTensorType::get({h, 16}, b.getBF16Type()), tile);
    Value p = base[i + 2];
    if (i == 0) {
      Value first = b.create<arith::RemSIOp>(loc, start, widths[1]);
      p = b.create<AddPtrOp>(loc, p.getType(), p, first);
    }
    auto ptrTy = RankedTensorType::get({h, 16}, p.getType());
    Value origin = b.create<SplatOp>(loc, ptrTy, p);
    Value rows =
        b.create<AddPtrOp>(loc, ptrTy, origin, expand(lanes[i + 2], 1));
    Value ptr = b.create<AddPtrOp>(loc, ptrTy, rows, offsets);
    b.create<StoreOp>(old.getLoc(), ptr, value, mask, old.getCache(),
                      old.getEvict());
  }
  writes[5].erase();
  writes[4].erase();
  loop.erase();
  if (h == 16)
    groupPrefixWeights(packed, row, rowK);
  for (Operation &op :
       llvm::make_early_inc_range(llvm::reverse(*packed.getBody())))
    if (isOpTriviallyDead(&op))
      op.erase();
}

// Build the fast path and the independent tail loop on the same verified
// head-fusion candidate. Publish the body and grid contract only together.
inline LogicalResult pairPrefixRows(PrefixRows rows, IRMapping &map,
                                    Value extent, Value full) {
  auto mapped = [&](auto op) {
    return cast<decltype(op)>(map.lookup(op.getOperation()));
  };
  auto x64 = mapped(rows.id);
  auto seq = mapped(rows.sequence);
  auto batch = mapped(rows.batch);
  auto rem = mapped(rows.row);
  Value row = rem;
  auto loop = mapped(rows.loop);
  Block *body = loop->getBlock();
  Location loc = x64.getLoc();
  OpBuilder b(loop);
  auto load = [&](unsigned i) { return mapped(rows.loads[i]).getResult(); };
  SmallVector<Operation *> pre;
  for (Operation &op : *body) {
    if (&op == loop.getOperation())
      break;
    pre.push_back(&op);
  }
  b.setInsertionPointAfter(loop);
  auto paths = b.create<scf::IfOp>(loc, full, true);
  // For unaligned grids/sequences, independently recompute the batch,
  // prefix and masks of each valid row. This includes odd T and odd grids.
  b.setInsertionPoint(paths.elseBlock()->getTerminator());
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
  Value end = b.create<arith::AddIOp>(
      loc, x64, b.create<arith::ConstantIntOp>(loc, 2, 64));
  Value total = b.create<arith::ExtSIOp>(loc, b.getI64Type(), extent);
  end = b.create<arith::MinSIOp>(loc, total, end);
  auto singles = b.create<scf::ForOp>(loc, x64, end, one);
  b.setInsertionPoint(singles.getBody()->getTerminator());
  IRMapping single;
  single.map(x64.getResult(), singles.getInductionVar());
  b.clone(*seq, single);
  b.clone(*batch, single);
  b.clone(*rem, single);
  for (Operation *op : pre)
    b.clone(*op, single);
  b.clone(*loop, single);
  // The first row is even inside a complete subchunk. Move its original
  // loop intact. Only duplicate the row-dependent input and output paths.
  Operation *yield = paths.thenBlock()->getTerminator();
  for (Operation *op : pre)
    op->moveBefore(yield);
  loop->moveBefore(yield);
  b.setInsertionPoint(loop);
  Value next = b.create<arith::AddIOp>(
      loc, row, b.create<arith::ConstantIntOp>(loc, 1, 64));
  IRMapping second;
  second.map(row, next);
  for (Operation *op : pre) {
    if (llvm::any_of(op->getOperands(),
                     [&](Value v) { return second.contains(v); }))
      b.clone(*op, second);
  }
  if (!second.contains(load(1)) || !second.contains(load(2)))
    return failure();
  IRMapping diagonal = second;
  diagonal.map(loop.getInductionVar(), next);
  for (unsigned i = 0; i < 2; ++i)
    diagonal.map(load(4 + i), second.lookup(load(1 + i)));

  // Both reductions for each query use the same history SSA values.
  // Only the second query has the extra j == next iteration. Use its
  // resident K/G for that diagonal, preserving the original arithmetic.
  SmallVector<Operation *> compute;
  for (Operation &op : loop.getBody()->without_terminator())
    if (!isa<LoadOp>(op))
      compute.push_back(&op);
  b.setInsertionPoint(loop.getBody()->getTerminator());
  for (Operation *op : compute)
    b.clone(*op, second);
  b.setInsertionPoint(yield);
  for (Operation *op : compute)
    b.clone(*op, diagonal);

  // Drop unused address expressions from the cloned compute slices.
  for (Block *block : {loop.getBody(), paths.thenBlock()})
    for (Operation &op : llvm::make_early_inc_range(llvm::reverse(*block)))
      if (isOpTriviallyDead(&op))
        op.erase();

  packPrefixStores(loop, row, load(1));

  return success();
}

// Fold two adjacent head programs into the leading dimension, leaving K and
// the reduction axis untouched. Verify on a clone before exporting a new ABI.
inline LogicalResult fuseHeads(triton::FuncOp fn, PrefixRows rows,
                               MakeRangeOp range, SplatOp base,
                               arith::CmpIOp valid, int64_t bh, int64_t k,
                               bool pairRows) {
  ModuleOp module = fn->getParentOfType<ModuleOp>();
  OwningOpRef<ModuleOp> sandbox = ModuleOp::create(fn.getLoc());
  IRMapping mapping;
  auto copy = cast<triton::FuncOp>(fn->clone(mapping));
  sandbox->getBody()->push_back(copy);
  if (failed(addProgramGridHiddenExtentArguments(copy)))
    return failure();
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
    return failure();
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
  Value extent;
  if (pairRows)
    extent = copy.getArgument(copy.getNumArguments() - 2);
  auto id = cast<arith::ExtSIOp>(mapping.lookup(rows.id.getOperation()));
  Value full = reorderRows(id, copy.getArgument(8), extent);
  if (pairRows) {
    if (failed(pairPrefixRows(rows, mapping, extent, full)))
      return failure();
    contract.transforms.push_back(ProgramGridTransform{1, 0, 2, false, false});
  }
  if (failed(setProgramGridTransformContract(*sandbox, contract)) ||
      failed(mlir::verify(sandbox->getOperation())))
    return failure();
  if (failed(commitProgramGridFunctionFromSandbox(fn, copy)))
    return failure();
  module->setAttr(kProgramGridTransformsAttr,
                  (*sandbox)->getAttr(kProgramGridTransformsAttr));
  return success();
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
  if (!a || !b || a.getRhs() != b.getRhs() || a->getBlock() != loop.getBody() ||
      b->getBlock() != loop.getBody() ||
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
      !scoreStore(stores[0], fn.getArgument(4), batch, row, heads, loop, 2 * bh,
                  bt) ||
      !scoreStore(stores[1], fn.getArgument(5), batch, row, heads, loop, 2 * bh,
                  16))
    return;

  // Reject extra consumers of the head coordinate. Retry with only head
  // fusion if verification of a paired candidate fails.
  if (y64.getResult().hasOneUse() && base.getSrc().hasOneUse() &&
      base.getResult().hasOneUse() && range.getResult().hasOneUse() &&
      lanes.getResult().hasOneUse() &&
      canFuseHeads(loads, stores, sums, loop, batch, row, heads, valid, bh,
                   k)) {
    PrefixRows rows{x64, seq, batch, row, loop, loads};
    auto fuse = [&](bool pair) {
      return fuseHeads(fn, rows, range, base, valid, bh, k, pair);
    };
    if (k == 256 && canPairRows(fn, rows, stores) && succeeded(fuse(true)))
      return;
    if (succeeded(fuse(false)))
      return;
  }
  reorderRows(x64, fn.getArgument(8));
}

} // namespace mlir::triton::cfg::triangular_prefix
#endif
