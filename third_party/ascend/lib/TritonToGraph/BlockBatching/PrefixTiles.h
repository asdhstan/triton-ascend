// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_PREFIX_TILES_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_PREFIX_TILES_H

#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/FormatVariadic.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::cfg::prefix_tiles {

// Prove address domains and independence, then clone the original
// pointwise computation without matching a particular expression tree.
inline bool constant(Value v, int64_t expected) {
  APInt c;
  return matchPattern(v, m_ConstantInt(&c)) && c.isSignedIntN(64) &&
         c.getSExtValue() == expected;
}

using matchers::m_Any;
using matchers::m_Val;

// Match scalar and splat strides without accepting arbitrary folded
// expressions.
struct IntConstant {
  int64_t expected;
  bool match(Value v) const {
    return v.getDefiningOp<arith::ConstantOp>() && constant(v, expected);
  }
};

inline auto scaled(Value index, int64_t stride) {
  return m_Op<arith::MulIOp>(m_Val(index), IntConstant{stride});
}

// start = (row / BT) * BT + ((row % BT) / 16) * 16
// end = min(row + 1, min(T, start + 16))
inline bool prefix(scf::ForOp loop, Value row, Value length, int64_t bt) {
  Value width, inner;
  auto chunk = m_Op<arith::DivSIOp>(m_Val(row), m_Any(&width));
  auto outer = m_Op<arith::MulIOp>(chunk, IntConstant{bt});
  if (loop.getNumResults() || !constant(loop.getStep(), 1) ||
      !matchPattern(loop.getLowerBound(),
                    m_Op<arith::AddIOp>(outer, m_Any(&inner))) ||
      !constant(width, bt))
    return false;
  auto offset = m_Op<arith::RemSIOp>(m_Val(row), m_Val(width));
  auto sub = m_Op<arith::DivSIOp>(offset, IntConstant{16});
  auto next = m_Op<arith::AddIOp>(m_Val(row), IntConstant{1});
  auto end = m_Op<arith::AddIOp>(m_Val(loop.getLowerBound()), IntConstant{16});
  auto cap = m_Op<arith::MinSIOp>(m_Val(length), end);
  return matchPattern(inner, m_Op<arith::MulIOp>(sub, IntConstant{16})) &&
         matchPattern(loop.getUpperBound(), m_Op<arith::MinSIOp>(next, cap));
}

// Output tiles have the form splat(origin) + lane + splat(column).
struct RowAddress {
  Value origin, lane, column;

  bool match(StoreOp store) {
    auto base = m_Op<SplatOp>(m_Any(&origin));
    auto col = m_Op<SplatOp>(m_Any(&column));
    auto offset = m_Op<arith::AddIOp>(m_Any(&lane), col);
    return matchPattern(store.getPtr(), m_Op<AddPtrOp>(base, offset));
  }
};

// Read and write domains share the address base + (partition + row) * stride.
// Keep the original arithmetic and only accept a root in the entry signature.
inline Value rowRoot(Value ptr, Value batch, Value row, int64_t stride) {
  auto p = ptr.getDefiningOp<AddPtrOp>();
  if (!p || !isa<BlockArgument>(p.getPtr()))
    return {};
  auto a = scaled(batch, stride), b = scaled(row, stride);
  return (matchPattern(p.getOffset(), m_Op<arith::AddIOp>(a, b)) ||
          matchPattern(p.getOffset(), m_Op<arith::AddIOp>(b, a)))
             ? p.getPtr() : Value();
}

inline Value readRoot(LoadOp load, Value batch, Value index, Value lanes,
                      Value channels, int64_t h, int64_t k) {
  Value ptr;
  auto stride = m_Op<arith::MulIOp>(m_Op<ExpandDimsOp>(m_Val(lanes)), IntConstant{k});
  auto base = m_Op<AddPtrOp>(m_Op<SplatOp>(m_Any(&ptr)), stride);
  auto cols = m_Op<BroadcastOp>(m_Val(channels));
  if (!matchPattern(load.getPtr(), m_Op<AddPtrOp>(m_Op<BroadcastOp>(base), cols)))
    return {};
  return rowRoot(ptr, batch, index, h * k);
}

inline Value writeRoot(StoreOp store, Value batch, Value row, Value lanes,
                       scf::ForOp loop, int64_t h, int64_t &width) {
  RowAddress addr;
  if (!addr.match(store))
    return {};
  auto j = m_Val(loop.getInductionVar());
  auto neg = m_Op<arith::SubIOp>(IntConstant{0}, m_Val(loop.getLowerBound()));
  if (matchPattern(addr.column, m_Op<arith::AddIOp>(j, neg)))
    width = 16;
  else if (!matchPattern(addr.column, m_Op<arith::RemSIOp>(j, IntConstant{width})))
    return {};
  if (!matchPattern(addr.lane, scaled(lanes, width)))
    return {};
  return rowRoot(addr.origin, batch, row, h * width);
}

// Prove a complete [lane, column] domain with the same mask for every
// load. Dimension sizes differ and the range orientation is checked here.
inline bool fullTileMask(LoadOp first, Value valid, int64_t k, Value &channels) {
  Value left, right;
  auto expand = [](Value *v) {
    return m_Op<BroadcastOp>(m_Op<ExpandDimsOp>(m_Any(v)));
  };
  if (!first.getMask() ||
      !matchPattern(first.getMask(), m_Op<arith::AndIOp>(expand(&left), expand(&right))) ||
      left != valid || !matchPattern(first.getPtr(), m_Op<AddPtrOp>(
          m_Any(), m_Op<BroadcastOp>(m_Any(&channels)))))
    return false;
  auto check = right.getDefiningOp<arith::CmpIOp>();
  if (!check || check.getPredicate() != arith::CmpIPredicate::slt ||
      !IntConstant{k}.match(check.getRhs()))
    return false;
  auto range = check.getLhs().getDefiningOp<MakeRangeOp>();
  auto cols = channels.getDefiningOp<ExpandDimsOp>();
  return range && range.getStart() == 0 && range.getEnd() == unsigned(k) &&
         cols && cols.getAxis() == 0 && cols.getSrc() == range;
}

// The host proves complete 128-row windows and even row pairs.
// Interleave eight subchunks so long prefixes rotate across cores.
inline void reorderRows(arith::ExtSIOp id, Value gridX) {
  OpBuilder b(id);
  Location loc = id.getLoc();
  auto c = [&](int n) { return b.create<arith::ConstantIntOp>(loc, n, 32); };
  // The V3 launcher divides just one axis. For a 2x2 logical tile it
  // launches (X/4, 2), in X-major order. Recover the paired-row ordinal
  // [0,X/2) without division or a second launch transform.
  bool paired = static_cast<bool>(gridX);
  Value x = id.getIn();
  if (paired) {
    auto y = b.create<GetProgramIdOp>(loc, ProgramIDDim::Y);
    auto width = b.create<arith::ShRUIOp>(loc, gridX, c(2));
    x = b.create<arith::AddIOp>(loc, x, b.create<arith::MulIOp>(loc, y, width));
  }
  Value first = x;
  if (paired)
    first = b.create<arith::ShLIOp>(loc, x, c(1));
  Value window = b.create<arith::AndIOp>(loc, first, c(-128));
  Value group = b.create<arith::AndIOp>(loc, x, c(7));
  Value sub = b.create<arith::ShLIOp>(loc, group, c(4));
  Value pos = b.create<arith::ShRUIOp>(loc, x, c(paired ? 2 : 3));
  pos = b.create<arith::AndIOp>(loc, pos, c(paired ? 14 : 15));
  Value local = b.create<arith::OrIOp>(loc, sub, pos);
  Value mapped = b.create<arith::OrIOp>(loc, window, local);
  id->setOperand(0, mapped);
}

// A read in the common prefix can use the second row's resident value
// on its extra iteration when base, index domain, mask and type agree.
struct PrefixRows {
  arith::ExtSIOp id;
  arith::RemSIOp row;
  scf::ForOp loop;
  SmallVector<std::pair<Value, Value>> diagonal;
};

// Accumulate the additional row's per-column outputs locally. This is
// optional; non-packable stores retain their original execution order.
inline void packPrefixStores(scf::ForOp loop) {
  SmallVector<StoreOp> writes(loop.getBody()->getOps<StoreOp>());
  SmallVector<StoreOp> diagonal(loop->getBlock()->getOps<StoreOp>());
  if (diagonal.empty() || writes.size() != 2 * diagonal.size())
    return;
  auto odd = MutableArrayRef<StoreOp>(writes).drop_front(diagonal.size());
  SmallVector<RowAddress> addr(odd.size());
  auto headMask = odd.front().getMask();
  int64_t h = cast<RankedTensorType>(headMask.getType()).getDimSize(0);
  if (!loop.isDefinedOutsideOfLoop(headMask) || h > 16)
    return;
  for (auto [i, store] : llvm::enumerate(odd)) {
    if (!addr[i].match(store) || !loop.isDefinedOutsideOfLoop(addr[i].origin) ||
        !loop.isDefinedOutsideOfLoop(addr[i].lane) ||
        !store->getDiscardableAttrs().empty())
      return;
    if (getElementTypeOrSelf(store.getValue()).isBF16()) {
      auto trunc = store.getValue().getDefiningOp<arith::TruncFOp>();
      if (!trunc || trunc->hasAttr("roundingmode") ||
          !getElementTypeOrSelf(trunc.getIn()).isF32())
        return;
    }
  }
  auto loc = loop.getLoc();
  OpBuilder b(loop);
  // Append in [column, lane] order. Transpose once at the boundary.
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
    if (!isa<StoreOp>(op) || !llvm::is_contained(odd, cast<StoreOp>(&op)))
      b.clone(op, map);
  Value col = b.create<arith::SubIOp>(loc, packed.getInductionVar(), start);
  SmallVector<Value> next;
  for (auto [i, store] : llvm::enumerate(odd))
    next.push_back(append(packed.getRegionIterArgs()[i],
                          map.lookupOrDefault(store.getValue()), col));
  b.create<scf::YieldOp>(loc, next);

  // Only initialized columns (the prefix and one tail) may be written.
  b.setInsertionPoint(loop->getBlock()->getTerminator());
  Value range = b.create<MakeRangeOp>(
      loc, RankedTensorType::get({16}, b.getI32Type()), 0, 16);
  auto expand = [&](Value v, unsigned axis) -> Value {
    auto t = RankedTensorType::get({h, 16}, getElementTypeOrSelf(v));
    Value x = b.create<ExpandDimsOp>(loc, v, axis);
    return b.create<BroadcastOp>(loc, t, x);
  };
  Value headOK = expand(headMask, 1);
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
    if (getElementTypeOrSelf(old.getValue()).isBF16())
      value = b.create<arith::TruncFOp>(
          loc, RankedTensorType::get({h, 16}, b.getBF16Type()), tile);
    Value p = addr[i].origin;
    if (auto rem = addr[i].column.getDefiningOp<arith::RemSIOp>()) {
      Value first = b.create<arith::RemSIOp>(loc, start, rem.getRhs());
      p = b.create<AddPtrOp>(loc, p.getType(), p, first);
    }
    auto ptrTy = RankedTensorType::get({h, 16}, p.getType());
    Value origin = b.create<SplatOp>(loc, ptrTy, p);
    Value rows =
        b.create<AddPtrOp>(loc, ptrTy, origin, expand(addr[i].lane, 1));
    Value ptr = b.create<AddPtrOp>(loc, ptrTy, rows, offsets);
    b.create<StoreOp>(old.getLoc(), ptr, value, mask, old.getCache(),
                      old.getEvict());
  }
  for (StoreOp store : diagonal)
    store.erase();
  loop.erase();
  for (Operation &op :
       llvm::make_early_inc_range(llvm::reverse(*packed.getBody())))
    if (isOpTriviallyDead(&op))
      op.erase();
}

inline LogicalResult pairPrefixRows(const PrefixRows &rows) {
  Value row = rows.row->getResult(0);
  auto loop = rows.loop;
  Block *body = loop->getBlock();
  Location loc = loop.getLoc();
  OpBuilder b(loop);
  // Keep the original loop for the common region. The extra iteration
  // belongs to the second row only, so emit it just before the return.
  Operation *yield = body->getTerminator();
  Value next = b.create<arith::AddIOp>(
      loc, row, b.create<arith::ConstantIntOp>(loc, 1, 64));
  IRMapping second;
  second.map(row, next);
  auto end = next.getDefiningOp()->getIterator();
  for (Operation &original : llvm::make_range(body->begin(), end)) {
    Operation *op = &original;
    if (llvm::any_of(op->getOperands(),
                     [&](Value v) { return second.contains(v); }))
      b.clone(*op, second);
  }
  IRMapping diagonal = second;
  diagonal.map(loop.getInductionVar(), next);
  for (auto [history, current] : rows.diagonal) {
    if (!second.contains(current))
      return failure();
    diagonal.map(history, second.lookup(current));
  }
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
  for (Block *block : {loop.getBody(), body})
    for (Operation &op : llvm::make_early_inc_range(llvm::reverse(*block)))
      if (isOpTriviallyDead(&op))
        op.erase();

  packPrefixStores(loop);

  return success();
}

// Fold two adjacent head programs into the leading dimension, leaving K and
// the reduction axis untouched. The enclosing batch rewrite owns the sandbox.
inline LogicalResult widenTiles(triton::FuncOp fn, const PrefixRows &rows,
                               MakeRangeOp range, SplatOp base,
                               arith::CmpIOp valid, int64_t bh, int64_t k,
                               bool pairRows) {
  ModuleOp module = fn->getParentOfType<ModuleOp>();
  if (failed(addProgramGridHiddenExtentArguments(fn, 3)))
    return failure();
  const int64_t h = 2 * bh;
  auto scan = fn.walk([&](Operation *op) {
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
      }
      v.setType(wide);
    }
    return WalkResult::advance();
  });
  if (scan.wasInterrupted())
    return failure();
  OpBuilder builder(range);
  Location loc = range.getLoc();
  range->setAttr("end", builder.getI32IntegerAttr(h));
  auto stride = base.getSrc().getDefiningOp<arith::MulIOp>();
  builder.setInsertionPoint(stride);
  if (pairRows)
    stride->setOperand(0, builder.create<arith::ShRUIOp>(
        loc, stride.getLhs(), builder.create<arith::ConstantIntOp>(loc, 1, 64)));
  stride->setOperand(1, builder.create<arith::ConstantIntOp>(loc, h, 64));
  // Keep a dynamic full-width mask for structured memory lowering.
  builder.setInsertionPoint(valid);
  Value originalY = fn.getArgument(fn.getNumArguments() - 2);
  Value two = builder.create<arith::ConstantIntOp>(loc, 2, 32);
  Value groups = builder.create<arith::MinSIOp>(loc, originalY, two);
  Value limit = builder.create<arith::MulIOp>(
      loc, groups, builder.create<arith::ConstantIntOp>(loc, bh, 32));
  limit = builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), limit);
  Value bounds = builder.create<SplatOp>(loc, valid.getRhs().getType(), limit);
  valid->setOperand(1, bounds);

  ProgramGridTransformContract contract;
  contract.version = 3;
  contract.transforms.push_back({0, pairRows ? 0 : 1, pairRows ? 4 : 2});
  Value gridX = fn.getArgument(fn.getNumArguments() - 3);
  reorderRows(rows.id, pairRows ? gridX : Value());
  if (pairRows && failed(pairPrefixRows(rows)))
    return failure();
  if (failed(setProgramGridTransformContract(module, contract)))
    return failure();
  return mlir::verify(module);
}

// The enclosing BatchRewrite already owns a private, disposable module.
inline bool tryBatch(triton::FuncOp fn, bool pair, ArrayRef<int64_t> grid,
                     BatchRewriteReport &report) {
  if (fn.isExternal() || fn.getFunctionType().getNumResults() ||
      !fn.isPublic() ||
      fn->hasAttr("hacc.block_mapping_owner") || fn->hasAttr("auto_blockify_size") ||
      fn.getBody().getBlocks().size() != 3)
    return false;
  auto &entry = fn.getBody().front();
  auto branch = dyn_cast<cf::CondBranchOp>(entry.getTerminator());
  if (!branch || !branch.getTrueDest()->without_terminator().empty() ||
      !isa<triton::ReturnOp>(branch.getTrueDest()->front()))
    return false;
  Block *body = branch.getFalseDest();
  auto cond = branch.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cond || cond.getPredicate() != arith::CmpIPredicate::sge ||
      body->getNumArguments() || !llvm::hasSingleElement(body->getOps<scf::ForOp>()))
    return false;
  auto loop = *body->getOps<scf::ForOp>().begin();
  if (!isa_and_nonnull<triton::ReturnOp>(loop->getNextNode()))
    return false;

  // Only the linear program index can select a sequence/row. The host
  // checks the positive divisor and exact partition at every launch.
  auto row = cond.getLhs().getDefiningOp<arith::RemSIOp>();
  if (!row || row.getRhs() != cond.getRhs() || !row.getType().isInteger(64))
    return false;
  auto x64 = row.getLhs().getDefiningOp<arith::ExtSIOp>();
  auto t = row.getRhs().getDefiningOp<arith::ExtSIOp>();
  if (!x64 || !x64.getResult().hasNUses(2) || !t || !isa<BlockArgument>(t.getIn()) ||
      !t.getIn().getType().isInteger(32) ||
      !llvm::hasSingleElement(entry.getOps<arith::DivSIOp>()))
    return false;
  auto seq = *entry.getOps<arith::DivSIOp>().begin();
  if (seq.getLhs() != x64 || seq.getRhs() != t || !seq->hasOneUse())
    return false;
  auto batch = dyn_cast<arith::MulIOp>(*seq->getUsers().begin());
  if (!batch || batch.getLhs() != seq || batch.getRhs() != t ||
      batch->getBlock() != &entry)
    return false;
  for (auto *user : row->getUsers())
    if (user->getBlock() == &entry && user != cond.getOperation())
      return false;

  // Reuse the batching registry and combiner verifier. A reduction must
  // only consume the inner axis; no scalar captures or loop-carried values.
  SmallVector<LoadOp> loads;
  SmallVector<StoreOp> stores;
  SmallVector<ReduceOp> reductions;
  SmallVector<GetProgramIdOp> ids;
  auto scan = fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<triton::FuncOp, triton::ReturnOp, cf::CondBranchOp, scf::YieldOp>(op) ||
        op == loop.getOperation())
      return WalkResult::advance();
    auto *model = lookupBatchOp(op->getName().getStringRef());
    if (!model || !model->implemented || failed(verifyBatchAttributes(op, *model)))
      return WalkResult::interrupt();
    if (auto reduce = dyn_cast<ReduceOp>(op)) {
      std::string reason;
      Operation *failedOp = nullptr;
      if (op->getBlock() != loop.getBody() || reduce.getAxis() != 1 ||
          reduce.getSrcs().size() != 1 ||
          failed(verifyBatchReduction(op, reason, failedOp)) ||
          !getBatchCombinerCaptures(op).empty())
        return WalkResult::interrupt();
      reductions.push_back(reduce);
      return WalkResult::skip();
    }
    if (auto id = dyn_cast<GetProgramIdOp>(op))
      ids.push_back(id);
    else if (auto load = dyn_cast<LoadOp>(op)) {
      if (load.getIsVolatile() || (op->getBlock() != body && op->getBlock() != loop.getBody()))
        return WalkResult::interrupt();
      loads.push_back(load);
    } else if (auto store = dyn_cast<StoreOp>(op)) {
      if (op->getBlock() != loop.getBody() || !store.getMask())
        return WalkResult::interrupt();
      stores.push_back(store);
    } else if (op->getNumRegions() || !isMemoryEffectFree(op) ||
               (model->model != BatchModel::Elementwise &&
                !isa<arith::ConstantOp, MakeRangeOp, AddPtrOp, BroadcastOp,
                     SplatOp, ExpandDimsOp>(op)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (scan.wasInterrupted() || loads.empty() || stores.empty() || reductions.empty() ||
      ids.size() != 2 || ids[0].getAxisAsInt() != 0 || ids[1].getAxisAsInt() != 1 ||
      x64.getIn() != ids[0] || !ids[0]->hasOneUse() || !ids[1]->hasOneUse())
    return false;
  auto y64 = dyn_cast<arith::ExtSIOp>(*ids[1]->getUsers().begin());
  auto tile = dyn_cast<RankedTensorType>(loads.front().getType());
  if (!y64 || !y64.getType().isInteger(64) || !tile || tile.getRank() != 2)
    return false;
  int64_t bh = tile.getDimSize(0), k = tile.getDimSize(1);
  if (bh < 2 || bh > 64 || k < 64 || k <= 2 * bh || k > 4096 ||
      bh > 4096 / k || !llvm::isPowerOf2_64(bh) || !llvm::isPowerOf2_64(k) ||
      (pair && k > 256))
    return false;
  for (auto reduce : reductions) {
    auto in = cast<RankedTensorType>(reduce.getSrcs()[0].getType());
    if (in.getShape() != tile.getShape() || !in.getElementType().isF32())
      return false;
  }

  auto valid = stores[0].getMask().getDefiningOp<arith::CmpIOp>();
  if (!valid || valid.getPredicate() != arith::CmpIPredicate::slt ||
      !IntConstant{2 * bh}.match(valid.getRhs()))
    return false;
  auto heads = valid.getLhs().getDefiningOp<arith::AddIOp>();
  if (!heads)
    return false;
  auto base = heads.getLhs().getDefiningOp<SplatOp>();
  auto lanes = heads.getRhs().getDefiningOp<arith::ExtSIOp>();
  if (!base || !matchPattern(base.getSrc(), scaled(y64, bh)) || !lanes)
    return false;
  auto range = lanes.getIn().getDefiningOp<MakeRangeOp>();
  if (!range || range.getStart() != 0 ||
      range.getEnd() != static_cast<unsigned>(bh))
    return false;
  auto start = loop.getLowerBound().getDefiningOp<arith::AddIOp>();
  if (!start)
    return false;
  auto chunk = start.getLhs().getDefiningOp<arith::MulIOp>();
  APInt size;
  if (!chunk || !matchPattern(chunk.getRhs(), m_ConstantInt(&size)) ||
      size.getBitWidth() > 64)
    return false;
  int64_t bt = size.getSExtValue();
  if (bt < 32 || bt > 1024 || !llvm::isPowerOf2_64(bt) ||
      !prefix(loop, row, t, bt) || !y64->hasOneUse() ||
      !base.getSrc().hasOneUse() || !base->hasOneUse() ||
      !range->hasOneUse() || !lanes->hasOneUse())
    return false;
  // For complete windows, each access is contained in its argument's
  // [0, gridX * bytesPerRow) interval. Check disjoint writes at launch.
  PrefixRows rows{x64, row, loop, {}};
  Value channels;
  if (!fullTileMask(loads.front(), valid, k, channels))
    return false;
  llvm::json::Array accesses;
  DenseMap<Value, LoadOp> current;
  DenseSet<Value> written;
  auto record = [&](Value root, Type element, int64_t width, bool write) {
    accesses.push_back(llvm::json::Object{
        {"root", cast<BlockArgument>(root).getArgNumber()}, {"write", write},
        {"row_bytes", 2 * bh * width * (element.getIntOrFloatBitWidth() / 8)},
        {"offset", llvm::json::Array{}}, {"mask", llvm::json::Array{}}});
  };
  for (auto load : loads) {
    bool history = load->getBlock() == loop.getBody();
    Value index = history ? Value(loop.getInductionVar()) : Value(row);
    auto ty = dyn_cast<RankedTensorType>(load.getType());
    if (!ty || ty.getEncoding() || ty.getShape() != tile.getShape() ||
        !(ty.getElementType().isF32() || ty.getElementType().isBF16()) ||
        load.getMask() != loads.front().getMask())
      return false;
    Value root = readRoot(load, batch, index, heads, channels, 2 * bh, k);
    if (!isa_and_nonnull<BlockArgument>(root) ||
        cast<BlockArgument>(root).getOwner() != &entry)
      return false;
    if (!history) {
      current.try_emplace(root, load);
      record(root, ty.getElementType(), k, false);
      continue;
    }
    auto resident = current.lookup(root);
    if (!resident || resident.getType() != ty ||
        resident.getOther() != load.getOther() ||
        resident->getAttrDictionary() != load->getAttrDictionary())
      return false;
    rows.diagonal.emplace_back(load.getResult(), resident.getResult());
  }
  if (rows.diagonal.empty())
    return false;
  for (auto store : stores) {
    int64_t width = bt;
    Value root = writeRoot(store, batch, row, heads, loop, 2 * bh, width);
    auto ty = dyn_cast<RankedTensorType>(store.getValue().getType());
    if (!ty || ty.getShape() != ArrayRef<int64_t>{bh} || ty.getEncoding() ||
        !(ty.getElementType().isBF16() || ty.getElementType().isF32()) ||
        store.getMask() != valid || !isa_and_nonnull<BlockArgument>(root) ||
        cast<BlockArgument>(root).getOwner() != &entry || current.count(root) ||
        !written.insert(root).second)
      return false;
    record(root, ty.getElementType(), width, true);
  }
  // Preserve the source proof for selection on a later, aligned grid.
  if (!grid.empty() && (grid[0] % 128 || grid[1] != 2 || grid[2] != 1)) {
    report.computationJSON = R"({"grid_dependent":true})";
    return false;
  }
  auto plan = llvm::json::Object{
      {"version", 3}, {"plan_kind", "unified"}, {"semantic_contract_version", 4},
      {"memory_policy", "disjoint_or_terminal_store"}, {"factor", pair ? 4 : 2},
      {"terminal_read_ids", llvm::json::Array{}},
      {"prefix_length", cast<BlockArgument>(t.getIn()).getArgNumber()},
      {"accesses", std::move(accesses)}};
  if (failed(widenTiles(fn, rows, range, base, valid, bh, k, pair)))
    return false;
  report.guardJSON = llvm::formatv("{0}", llvm::json::Value(std::move(plan))).str();
  report.operations["tt.reduce"] = reductions.size();
  report.operations["tt.load"] = loads.size();
  report.operations["tt.store"] = stores.size();
  report.operations["scf.for"] = 1;
  report.computationJSON = R"({"domain":"independent_prefix_rows","axis":1})";
  return true;
}

} // namespace mlir::triton::cfg::prefix_tiles
#endif
