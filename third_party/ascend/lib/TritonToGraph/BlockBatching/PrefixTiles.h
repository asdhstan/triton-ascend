// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef TRITON_TO_GRAPH_BLOCK_BATCHING_PREFIX_TILES_H
#define TRITON_TO_GRAPH_BLOCK_BATCHING_PREFIX_TILES_H

#include "TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "TritonToGraph/BlockBatching/BatchRequest.h"
#include "TritonToGraph/BlockBatching/ReductionModels.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::cfg::prefix_tiles {

using matchers::m_Any;
using matchers::m_Val;

// Match literal scalar and splat strides, not arbitrary folded expressions.
struct IntConstant {
  int64_t expected;
  bool match(Value v) const {
    APInt c;
    return v.getDefiningOp<arith::ConstantOp>() &&
           matchPattern(v, m_ConstantInt(&c)) && c.isSignedIntN(64) &&
           c.getSExtValue() == expected;
  }
};

inline auto scaled(Value index, int64_t stride) {
  return m_Op<arith::MulIOp>(m_Val(index), IntConstant{stride});
}

// start = (row / BT) * BT + ((row % BT) / 16) * 16
// end = min(row + 1, min(T, start + 16))
inline bool prefix(scf::ForOp loop, Value row, Value length, int64_t &bt) {
  Value width, inner, size;
  auto chunk = m_Op<arith::DivSIOp>(m_Val(row), m_Any(&width));
  auto outer = m_Op<arith::MulIOp>(chunk, m_Any(&size));
  if (loop.getNumResults() || !matchPattern(loop.getStep(), m_One()) ||
      !matchPattern(loop.getLowerBound(),
                    m_Op<arith::AddIOp>(outer, m_Any(&inner))))
    return false;
  auto blockSize = size.getDefiningOp<arith::ConstantIntOp>();
  APInt divisor;
  if (!blockSize || !matchPattern(width, m_ConstantInt(&divisor)))
    return false;
  bt = blockSize.value();
  if (bt < 32 || bt > 1024 || !llvm::isPowerOf2_64(bt) ||
      divisor.getSExtValue() != bt)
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
inline BlockArgument rowRoot(Value ptr, Value batch, Value row,
                             int64_t stride) {
  auto p = ptr.getDefiningOp<AddPtrOp>();
  auto root = p ? dyn_cast<BlockArgument>(p.getPtr()) : BlockArgument();
  auto a = scaled(batch, stride), b = scaled(row, stride);
  if (!root || root.getOwner() != batch.getParentBlock() ||
      !(matchPattern(p.getOffset(), m_Op<arith::AddIOp>(a, b)) ||
        matchPattern(p.getOffset(), m_Op<arith::AddIOp>(b, a))))
    return {};
  return root;
}

inline BlockArgument readRoot(LoadOp load, Value batch, Value index,
                              Value lanes, Value channels, int64_t h,
                              int64_t k) {
  Value ptr;
  auto stride =
      m_Op<arith::MulIOp>(m_Op<ExpandDimsOp>(m_Val(lanes)), IntConstant{k});
  auto base = m_Op<AddPtrOp>(m_Op<SplatOp>(m_Any(&ptr)), stride);
  auto cols = m_Op<BroadcastOp>(m_Val(channels));
  if (!matchPattern(load.getPtr(),
                    m_Op<AddPtrOp>(m_Op<BroadcastOp>(base), cols)))
    return {};
  return rowRoot(ptr, batch, index, h * k);
}

inline BlockArgument writeRoot(StoreOp store, Value batch, Value row,
                               Value lanes, scf::ForOp loop, int64_t h,
                               int64_t &width) {
  RowAddress addr;
  if (!addr.match(store))
    return {};
  auto j = m_Val(loop.getInductionVar());
  auto neg = m_Op<arith::SubIOp>(IntConstant{0}, m_Val(loop.getLowerBound()));
  if (matchPattern(addr.column, m_Op<arith::AddIOp>(j, neg)))
    width = 16;
  else if (!matchPattern(addr.column,
                         m_Op<arith::RemSIOp>(j, IntConstant{width})))
    return {};
  if (!matchPattern(addr.lane, scaled(lanes, width)))
    return {};
  return rowRoot(addr.origin, batch, row, h * width);
}

// Prove a complete [lane, column] domain with the same mask for every
// load. Dimension sizes differ and the range orientation is checked here.
inline bool fullTileMask(LoadOp first, Value valid, int64_t k,
                         Value &channels) {
  Value right;
  auto expand = [](auto v) { return m_Op<BroadcastOp>(m_Op<ExpandDimsOp>(v)); };
  auto mask = m_Op<arith::AndIOp>(expand(m_Val(valid)), expand(m_Any(&right)));
  auto ptr = m_Op<AddPtrOp>(m_Any(), m_Op<BroadcastOp>(m_Any(&channels)));
  if (!first.getMask() || !matchPattern(first.getMask(), mask) ||
      !matchPattern(first.getPtr(), ptr))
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
  ImplicitLocOpBuilder b(id.getLoc(), id);
  auto c = [&](int n) { return b.create<arith::ConstantIntOp>(n, 32); };
  // V3 maps (X/4, 2) in X-major order. Recover the paired-row ordinal.
  Value x = id.getIn();
  if (gridX) {
    auto y = b.create<GetProgramIdOp>(ProgramIDDim::Y);
    auto width = b.create<arith::ShRUIOp>(gridX, c(2));
    x = b.create<arith::AddIOp>(x, b.create<arith::MulIOp>(y, width));
  }
  Value first = gridX ? b.create<arith::ShLIOp>(x, c(1)).getResult() : x;
  Value window = b.create<arith::AndIOp>(first, c(-128));
  Value group = b.create<arith::AndIOp>(x, c(7));
  Value sub = b.create<arith::ShLIOp>(group, c(4));
  Value pos = b.create<arith::ShRUIOp>(x, c(gridX ? 2 : 3));
  pos = b.create<arith::AndIOp>(pos, c(gridX ? 14 : 15));
  id->setOperand(
      0, b.create<arith::OrIOp>(window, b.create<arith::OrIOp>(sub, pos)));
}

// A read in the common prefix can use the second row's resident value
// on its extra iteration when base, index domain, mask and type agree.
struct PrefixRows {
  arith::ExtSIOp id;
  Value row;
  scf::ForOp loop;
  SmallVector<std::pair<Value, Value>> diagonal;
};

// Each entry is the second row's store in the common loop and its extra
// iteration. Non-packable stores keep their original execution order.
using StorePair = std::pair<StoreOp, StoreOp>;
inline scf::ForOp packPrefixStores(scf::ForOp loop,
                                   MutableArrayRef<StorePair> writes) {
  Value headMask = writes.front().first.getMask();
  int64_t h = cast<RankedTensorType>(headMask.getType()).getDimSize(0);
  if (!loop.isDefinedOutsideOfLoop(headMask) || h > 16)
    return loop;
  SmallVector<RowAddress> addresses(writes.size());
  for (auto [pair, addr] : llvm::zip(writes, addresses)) {
    auto store = pair.first;
    if (!addr.match(store) || !loop.isDefinedOutsideOfLoop(addr.origin) ||
        !loop.isDefinedOutsideOfLoop(addr.lane) ||
        !store->getDiscardableAttrs().empty())
      return loop;
    if (getElementTypeOrSelf(store.getValue()).isBF16()) {
      auto trunc = store.getValue().getDefiningOp<arith::TruncFOp>();
      if (!trunc || trunc->hasAttr("roundingmode") ||
          !getElementTypeOrSelf(trunc.getIn()).isF32())
        return loop;
    }
  }

  // Move the existing body into a loop carrying [column, lane] buffers.
  ImplicitLocOpBuilder b(loop.getLoc(), loop);
  SmallVector<Value> initial;
  for (unsigned i = 0; i < writes.size(); ++i)
    initial.push_back(
        b.create<tensor::EmptyOp>(ArrayRef<int64_t>{16, h}, b.getF32Type()));
  Value start = loop.getLowerBound();
  Value count = b.create<arith::SubIOp>(loop.getUpperBound(), start);
  auto packed = b.create<scf::ForOp>(start, loop.getUpperBound(),
                                     loop.getStep(), initial);
  IRRewriter(b).mergeBlocks(loop.getBody(), packed.getBody(),
                            packed.getInductionVar());
  loop.erase();
  auto append = [&](Value buffer, StoreOp store, Value col) -> Value {
    Value value = store.getValue();
    if (getElementTypeOrSelf(value).isBF16())
      value = value.getDefiningOp<arith::TruncFOp>().getIn();
    Value idx = b.create<arith::IndexCastOp>(b.getIndexType(), col);
    auto one = b.getIndexAttr(1);
    return b.create<tensor::InsertSliceOp>(
        value, buffer, ArrayRef<OpFoldResult>{idx, b.getIndexAttr(0)},
        ArrayRef<OpFoldResult>{one, b.getIndexAttr(h)},
        ArrayRef<OpFoldResult>{one, one});
  };
  auto *yield = packed.getBody()->getTerminator();
  b.setInsertionPoint(yield);
  Value col = b.create<arith::SubIOp>(packed.getInductionVar(), start);
  SmallVector<Value> next;
  for (auto [buffer, pair] : llvm::zip(packed.getRegionIterArgs(), writes))
    next.push_back(append(buffer, pair.first, col));
  yield->setOperands(next);

  // Only initialized columns (the prefix and one tail) may be written.
  b.setInsertionPoint(packed->getBlock()->getTerminator());
  auto tileType = [&](Type t) { return RankedTensorType::get({h, 16}, t); };
  auto expand = [&](Value v, unsigned axis) -> Value {
    return b.create<BroadcastOp>(tileType(getElementTypeOrSelf(v)),
                                 b.create<ExpandDimsOp>(v, axis));
  };
  Value range =
      b.create<MakeRangeOp>(RankedTensorType::get({16}, b.getI32Type()), 0, 16);
  Value headOK = expand(headMask, 1), offsets = expand(range, 0);
  Value len = b.create<arith::TruncIOp>(b.getI32Type(), count);
  len = b.create<arith::AddIOp>(len, b.create<arith::ConstantIntOp>(1, 32));
  Value end = b.create<SplatOp>(range.getType(), len);
  Value valid = b.create<arith::CmpIOp>(arith::CmpIPredicate::slt, range, end);
  Value mask = b.create<arith::AndIOp>(headOK, expand(valid, 0));
  for (auto [buffer, pair, addr] :
       llvm::zip(packed.getResults(), writes, addresses)) {
    auto [old, last] = pair;
    Value tile = append(buffer, last, count);
    tile = b.create<TransOp>(tile, ArrayRef<int32_t>{1, 0});
    if (getElementTypeOrSelf(old.getValue()).isBF16())
      tile = b.create<arith::TruncFOp>(tileType(b.getBF16Type()), tile);
    Value p = addr.origin;
    if (auto rem = addr.column.getDefiningOp<arith::RemSIOp>())
      p = b.create<AddPtrOp>(p.getType(), p,
                             b.create<arith::RemSIOp>(start, rem.getRhs()));
    auto ptrTy = tileType(p.getType());
    Value origin = b.create<SplatOp>(ptrTy, p);
    Value rows = b.create<AddPtrOp>(ptrTy, origin, expand(addr.lane, 1));
    Value ptr = b.create<AddPtrOp>(ptrTy, rows, offsets);
    b.create<StoreOp>(old.getLoc(), ptr, tile, mask, old.getCache(),
                      old.getEvict());
    old.erase();
    last.erase();
  }
  return packed;
}

inline LogicalResult pairPrefixRows(const PrefixRows &rows) {
  auto loop = rows.loop;
  auto *body = loop->getBlock();
  ImplicitLocOpBuilder b(loop.getLoc(), loop);
  Value next =
      b.create<arith::AddIOp>(rows.row, b.create<arith::ConstantIntOp>(1, 64));
  IRMapping second;
  second.map(rows.row, next);
  for (Operation &op :
       llvm::make_range(body->begin(), next.getDefiningOp()->getIterator()))
    if (llvm::any_of(op.getOperands(),
                     [&](Value v) { return second.contains(v); }))
      b.clone(op, second);

  // Share the history loads. Only the second row computes the diagonal.
  IRMapping diagonal = second;
  diagonal.map(loop.getInductionVar(), next);
  for (auto [history, current] : rows.diagonal) {
    if (!second.contains(current))
      return failure();
    diagonal.map(history, second.lookup(current));
  }
  b.setInsertionPoint(loop.getBody()->getTerminator());
  OpBuilder tail(body->getTerminator());
  SmallVector<StorePair> writes;
  // Snapshot the source before appending its second-row operations.
  auto ops = llvm::make_pointer_range(loop.getBody()->without_terminator());
  for (Operation *op : llvm::to_vector(ops)) {
    if (isa<LoadOp>(op))
      continue;
    auto *common = b.clone(*op, second);
    auto *last = tail.clone(*op, diagonal);
    if (isa<StoreOp>(op))
      writes.emplace_back(cast<StoreOp>(common), cast<StoreOp>(last));
  }
  // Drop unused address expressions once, after the final store layout.
  loop = packPrefixStores(loop, writes);
  for (Block *block : {loop.getBody(), body})
    for (Operation &op : llvm::make_early_inc_range(llvm::reverse(*block)))
      if (isOpTriviallyDead(&op))
        op.erase();
  return success();
}

// The entry, the guarded block and its sole loop are the entire data path.
// Reduction regions are verified separately and contain scalar operations only.
inline auto tileOps(Block &entry, scf::ForOp loop) {
  return llvm::concat<Operation>(entry.without_terminator(),
                                 loop->getBlock()->without_terminator(),
                                 loop.getBody()->without_terminator());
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
  for (Operation &op : tileOps(fn.getBody().front(), rows.loop))
    for (Value v : op.getResults()) {
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      if (!ty || ty.getRank() == 0 || ty.getDimSize(0) != bh)
        continue;
      if (ty.getEncoding() || ty.getRank() > 2 ||
          (ty.getRank() == 2 && ty.getDimSize(1) != 1 && ty.getDimSize(1) != k))
        return failure();
      auto shape = llvm::to_vector(ty.getShape());
      shape.front() = h;
      auto wide = ty.clone(shape);
      if (auto c = dyn_cast<arith::ConstantOp>(op)) {
        auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
        if (!dense || !dense.isSplat())
          return failure();
        c->setAttr("value", dense.resizeSplat(wide));
      }
      v.setType(wide);
    }
  ImplicitLocOpBuilder b(range.getLoc(), range);
  range.setEnd(h);
  auto stride = base.getSrc().getDefiningOp<arith::MulIOp>();
  b.setInsertionPoint(stride);
  if (pairRows)
    stride->setOperand(
        0, b.create<arith::ShRUIOp>(stride.getLhs(),
                                    b.create<arith::ConstantIntOp>(1, 64)));
  stride->setOperand(1, b.create<arith::ConstantIntOp>(h, 64));
  // Keep a dynamic full-width mask for structured memory lowering.
  b.setInsertionPoint(valid);
  Value originalY = fn.getArgument(fn.getNumArguments() - 2);
  Value groups = b.create<arith::MinSIOp>(
      originalY, b.create<arith::ConstantIntOp>(2, 32));
  Value limit =
      b.create<arith::MulIOp>(groups, b.create<arith::ConstantIntOp>(bh, 32));
  limit = b.create<arith::ExtSIOp>(b.getI64Type(), limit);
  valid->setOperand(1, b.create<SplatOp>(valid.getRhs().getType(), limit));

  reorderRows(rows.id,
              pairRows ? fn.getArgument(fn.getNumArguments() - 3) : Value());
  ProgramGridTransformContract contract;
  contract.version = 3;
  contract.transforms.push_back({0, pairRows ? 0 : 1, pairRows ? 4 : 2});
  if ((pairRows && failed(pairPrefixRows(rows))) ||
      failed(setProgramGridTransformContract(module, contract)))
    return failure();
  return mlir::verify(module);
}

// The enclosing BatchRewrite already owns a private, disposable module.
inline bool tryBatch(triton::FuncOp fn, Block *body, arith::CmpIOp cond,
                     bool pair, ArrayRef<int64_t> grid,
                     BatchRewriteReport &report) {
  auto &entry = fn.getBody().front();
  auto loop =
      dyn_cast_or_null<scf::ForOp>(body->getTerminator()->getPrevNode());
  int64_t bt;
  if (!loop || fn.getFunctionType().getNumResults() ||
      fn->hasAttr("hacc.block_mapping_owner") ||
      fn->hasAttr("auto_blockify_size"))
    return false;

  // Only the linear program index can select a sequence/row. The host
  // checks the positive divisor and exact partition at every launch.
  auto row = cond.getLhs().getDefiningOp<arith::RemSIOp>();
  if (!row || row.getRhs() != cond.getRhs() || !row.getType().isInteger(64) ||
      !prefix(loop, row, cond.getRhs(), bt))
    return false;
  auto x64 = row.getLhs().getDefiningOp<arith::ExtSIOp>();
  auto t = row.getRhs().getDefiningOp<arith::ExtSIOp>();
  auto seqs = entry.getOps<arith::DivSIOp>();
  if (!x64 || !x64.getResult().hasNUses(2) || !t ||
      !isa<BlockArgument>(t.getIn()) || !t.getIn().getType().isInteger(32) ||
      !llvm::hasSingleElement(seqs))
    return false;
  auto seq = *seqs.begin();
  if (seq.getLhs() != x64 || seq.getRhs() != t || !seq->hasOneUse())
    return false;
  auto batch = dyn_cast<arith::MulIOp>(*seq->getUsers().begin());
  if (!batch || batch.getLhs() != seq || batch.getRhs() != t ||
      batch->getBlock() != &entry)
    return false;
  for (auto *user : row->getUsers())
    if (user->getBlock() == &entry && user != cond.getOperation())
      return false;

  // Resident reads precede the loop. All outputs share one head mask.
  auto reads = body->getOps<LoadOp>();
  auto writes = loop.getBody()->getOps<StoreOp>();
  if (reads.empty() || writes.empty() || !(*writes.begin()).getMask())
    return false;
  auto first = *reads.begin();
  auto tile = dyn_cast<RankedTensorType>(first.getType());
  if (!tile || tile.getRank() != 2)
    return false;
  int64_t bh = tile.getDimSize(0), k = tile.getDimSize(1);
  if (bh < 2 || bh > 64 || k < 64 || k <= 2 * bh || k > 4096 || bh > 4096 / k ||
      !llvm::isPowerOf2_64(bh) || !llvm::isPowerOf2_64(k) || (pair && k > 256))
    return false;
  auto valid = (*writes.begin()).getMask().getDefiningOp<arith::CmpIOp>();
  Value channels;
  if (!valid || valid.getPredicate() != arith::CmpIPredicate::slt ||
      !IntConstant{2 * bh}.match(valid.getRhs()) ||
      !fullTileMask(first, valid, k, channels))
    return false;
  auto heads = valid.getLhs().getDefiningOp<arith::AddIOp>();
  if (!heads)
    return false;
  auto base = heads.getLhs().getDefiningOp<SplatOp>();
  auto lanes = heads.getRhs().getDefiningOp<arith::ExtSIOp>();
  if (!base || !lanes)
    return false;
  auto range = lanes.getIn().getDefiningOp<MakeRangeOp>();
  if (!range || range.getStart() != 0 ||
      range.getEnd() != static_cast<unsigned>(bh) ||
      !base.getSrc().hasOneUse() || !base->hasOneUse() || !range->hasOneUse() ||
      !lanes->hasOneUse())
    return false;

  // For complete windows, each access is contained in its argument's
  // [0, gridX * bytesPerRow) interval. Check disjoint writes at launch.
  PrefixRows rows{x64, row, loop, {}};
  llvm::json::Array accesses;
  DenseMap<Value, LoadOp> current;
  DenseSet<Value> written;
  auto record = [&](BlockArgument root, Type element, int64_t width,
                    bool write) {
    accesses.push_back(llvm::json::Object{
        {"root", root.getArgNumber()},
        {"write", write},
        {"row_bytes", 2 * bh * width * (element.getIntOrFloatBitWidth() / 8)},
        {"offset", llvm::json::Array{}},
        {"mask", llvm::json::Array{}}});
  };
  unsigned reductions = 0, loads = 0;
  SmallVector<GetProgramIdOp> ids;
  auto reduced =
      RankedTensorType::get(tile.getShape(), Float32Type::get(fn.getContext()));
  for (Operation &op : tileOps(entry, loop)) {
    if (&op == loop.getOperation())
      continue;
    auto *model = lookupBatchOp(op.getName().getStringRef());
    if (!model || !model->implemented ||
        failed(verifyBatchAttributes(&op, *model)))
      return false;
    if (auto reduce = dyn_cast<ReduceOp>(op)) {
      std::string reason;
      Operation *failedOp = nullptr;
      if (op.getBlock() != loop.getBody() || reduce.getAxis() != 1 ||
          reduce.getSrcs().size() != 1 ||
          op.getOperand(0).getType() != reduced ||
          failed(verifyBatchReduction(&op, reason, failedOp)) ||
          !getBatchCombinerCaptures(&op).empty())
        return false;
      ++reductions;
    } else if (auto id = dyn_cast<GetProgramIdOp>(op)) {
      ids.push_back(id);
    } else if (auto load = dyn_cast<LoadOp>(op)) {
      ++loads;
      bool history = op.getBlock() == loop.getBody();
      auto ty = dyn_cast<RankedTensorType>(load.getType());
      if (op.getBlock() == &entry || load.getIsVolatile() ||
          load.getMask() != first.getMask() || !ty || ty.getEncoding() ||
          ty.getShape() != tile.getShape() ||
          !(ty.getElementType().isF32() || ty.getElementType().isBF16()))
        return false;
      Value index = history ? Value(loop.getInductionVar()) : Value(row);
      auto root = readRoot(load, batch, index, heads, channels, 2 * bh, k);
      if (!root)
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
    } else if (auto store = dyn_cast<StoreOp>(op)) {
      int64_t width = bt;
      auto root = writeRoot(store, batch, row, heads, loop, 2 * bh, width);
      auto ty = dyn_cast<RankedTensorType>(store.getValue().getType());
      if (op.getBlock() != loop.getBody() || store.getMask() != valid || !ty ||
          ty.getEncoding() || ty.getShape() != ArrayRef<int64_t>{bh} ||
          !(ty.getElementType().isBF16() || ty.getElementType().isF32()) ||
          !root || current.count(root) || !written.insert(root).second)
        return false;
      record(root, ty.getElementType(), width, true);
    } else if (op.getNumRegions() || !isMemoryEffectFree(&op) ||
               (model->model != BatchModel::Elementwise &&
                !isa<arith::ConstantOp, MakeRangeOp, AddPtrOp, BroadcastOp,
                     SplatOp, ExpandDimsOp>(op)))
      return false;
  }
  if (rows.diagonal.empty() || !reductions || ids.size() != 2 ||
      x64.getIn() != ids[0] || ids[0].getAxisAsInt() != 0 ||
      ids[1].getAxisAsInt() != 1 || !ids[0]->hasOneUse() ||
      !ids[1]->hasOneUse())
    return false;
  auto y64 = dyn_cast<arith::ExtSIOp>(*ids[1]->getUsers().begin());
  if (!y64 || !y64.getType().isInteger(64) || !y64->hasOneUse() ||
      !matchPattern(base.getSrc(), scaled(y64, bh)))
    return false;

  // Preserve the source proof for selection on a later, aligned grid.
  if (!grid.empty() && (grid[0] % 128 || grid[1] != 2 || grid[2] != 1)) {
    report.computationJSON = R"({"grid_dependent":true})";
    return false;
  }
  auto plan = llvm::json::Object{
      {"version", 3},
      {"plan_kind", "unified"},
      {"semantic_contract_version", 4},
      {"memory_policy", "disjoint_or_terminal_store"},
      {"factor", pair ? 4 : 2},
      {"terminal_read_ids", llvm::json::Array{}},
      {"prefix_length", cast<BlockArgument>(t.getIn()).getArgNumber()},
      {"accesses", std::move(accesses)}};
  if (failed(widenTiles(fn, rows, range, base, valid, bh, k, pair)))
    return false;
  report.selectedAxis = pair ? 0 : 1;
  report.laneWidth = pair ? 4 : 2;
  report.status = "REWRITTEN";
  report.vvLowering = "prefix_tiles_v1";
  report.guardJSON =
      llvm::formatv("{0}", llvm::json::Value(std::move(plan))).str();
  report.operations = {{"tt.reduce", reductions},
                       {"tt.load", loads},
                       {"tt.store", written.size()},
                       {"scf.for", 1}};
  report.computationJSON = R"({"domain":"independent_prefix_rows","axis":1})";
  return true;
}

} // namespace mlir::triton::cfg::prefix_tiles
#endif
