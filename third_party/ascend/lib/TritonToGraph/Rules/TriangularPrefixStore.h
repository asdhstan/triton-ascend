// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef TRITON_TO_GRAPH_TRIANGULAR_PREFIX_STORE_H
#define TRITON_TO_GRAPH_TRIANGULAR_PREFIX_STORE_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::cfg::triangular_prefix {

// The only caller has proved two adjacent K=256 rows from the same
// 16-token subchunk. The even row contributes L in [1,15] columns and
// the odd row contributes L+1. The partial-grid path is left untouched.
inline void packPrefixStores(scf::ForOp loop) {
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
        (i % 2 ? !ty.getElementType().isF32() : !ty.getElementType().isBF16()) ||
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
    initial.push_back(b.create<tensor::EmptyOp>(
        loc, ArrayRef<int64_t>{16, h}, b.getF32Type()));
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
  auto packed = b.create<scf::ForOp>(
      loc, start, loop.getUpperBound(), loop.getStep(), initial);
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
  len = b.create<arith::AddIOp>(
      loc, len, b.create<arith::ConstantIntOp>(loc, 1, 32));
  Value end = b.create<SplatOp>(loc, range.getType(), len);
  Value valid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                       range, end);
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
    Value rows = b.create<AddPtrOp>(loc, ptrTy, origin, expand(lanes[i + 2], 1));
    Value ptr = b.create<AddPtrOp>(loc, ptrTy, rows, offsets);
    b.create<StoreOp>(old.getLoc(), ptr, value, mask, old.getCache(),
                      old.getEvict());
  }
  writes[5].erase();
  writes[4].erase();
  loop.erase();
  for (Operation &op :
       llvm::make_early_inc_range(llvm::reverse(*packed.getBody())))
    if (isOpTriviallyDead(&op))
      op.erase();
}

} // namespace mlir::triton::cfg::triangular_prefix
#endif
