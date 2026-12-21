// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef TRITON_TO_GRAPH_TRIANGULAR_PREFIX_PAIR_H
#define TRITON_TO_GRAPH_TRIANGULAR_PREFIX_PAIR_H

#include "TriangularPrefixStore.h"
#include "TritonToGraph/ProgramGridTransform.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::cfg::triangular_prefix {

// Only reached after the full contiguous head-tile and prefix proofs.
// The two history loads must be interchangeable with their current-row
// counterparts on the diagonal. Reject extra control flow or PID users.
inline bool canPairRows(triton::FuncOp fn, scf::ForOp loop, Value row,
                        SmallVectorImpl<LoadOp> &loads,
                        SmallVectorImpl<StoreOp> &stores) {
  auto &entry = fn.getRegion().front();
  auto branch = dyn_cast<cf::CondBranchOp>(entry.getTerminator());
  auto mod = row.getDefiningOp<arith::RemSIOp>();
  if (!branch || !mod || !mod.getLhs().hasNUses(2) ||
      fn.getRegion().getBlocks().size() != 3 ||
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
  auto both = loads[0].getMask().getDefiningOp<arith::AndIOp>();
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

// Run on a private copy of the verified Y-fused function. A failed proof
// leaves both the existing function and its launcher contract unchanged.
inline void tryPairRows(ModuleOp module, triton::FuncOp original) {
  OwningOpRef<ModuleOp> scratch = ModuleOp::create(original.getLoc());
  auto fn = cast<triton::FuncOp>(original->clone());
  scratch->getBody()->push_back(fn);
  Block &entry = fn.getRegion().front();
  auto br = cast<cf::CondBranchOp>(entry.getTerminator());
  auto guard = br.getCondition().getDefiningOp<arith::CmpIOp>();
  Value row = guard.getLhs(), length = guard.getRhs();
  auto rem = row.getDefiningOp<arith::RemSIOp>();
  auto x64 = rem.getLhs().getDefiningOp<arith::ExtSIOp>();
  auto old = x64.getIn().getDefiningOp<arith::SelectOp>();
  if (!old || !old->hasOneUse())
    return;
  Value x = old.getFalseValue();
  Value extent = fn.getArgument(fn.getNumArguments() - 2);
  auto seqs = entry.getOps<arith::DivSIOp>();
  if (!llvm::hasSingleElement(seqs))
    return;
  auto seq = *seqs.begin();
  if (seq.getLhs() != x64 || seq.getRhs() != length ||
      !seq.getResult().hasOneUse())
    return;
  auto batch = dyn_cast<arith::MulIOp>(*seq.getResult().getUsers().begin());
  if (!batch || batch->getBlock() != &entry)
    return;
  Block *body = br.getFalseDest();
  auto loop = *body->getOps<scf::ForOp>().begin();
  SmallVector<LoadOp> loads;
  fn.walk([&](LoadOp l) { loads.push_back(l); });
  // One group of 64 pair IDs covers eight complete 16-token subchunks.
  // Original grid X (hidden ABI) and T, not compact grid X, gate the path.
  OpBuilder b(old);
  Location loc = old.getLoc();
  auto c = [&](int n) -> Value {
    return b.create<arith::ConstantIntOp>(loc, n, 32);
  };
  Value bits = b.create<arith::OrIOp>(loc, extent, fn.getArgument(8));
  Value tail = b.create<arith::AndIOp>(loc, bits, c(127));
  Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                       tail, c(0));
  Value twice = b.create<arith::ShLIOp>(loc, x, c(1));
  Value window = b.create<arith::AndIOp>(loc, twice, c(-128));
  Value group = b.create<arith::AndIOp>(loc, x, c(7));
  Value sub = b.create<arith::ShLIOp>(loc, group, c(4));
  Value pos = b.create<arith::ShRUIOp>(loc, x, c(2));
  pos = b.create<arith::AndIOp>(loc, pos, c(14));
  Value local = b.create<arith::OrIOp>(loc, sub, pos);
  Value mapped = b.create<arith::OrIOp>(loc, window, local);
  Value first = b.create<arith::SelectOp>(loc, full, mapped, twice);
  x64->setOperand(0, first);
  old.erase();
  // The old single-row permutation has no remaining users.
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(entry)))
    if (isOpTriviallyDead(&op))
      op.erase();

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
  if (!second.contains(loads[1].getResult()) ||
      !second.contains(loads[2].getResult()))
    return;
  IRMapping diagonal = second;
  diagonal.map(loop.getInductionVar(), next);
  for (unsigned i = 0; i < 2; ++i)
    diagonal.map(loads[4 + i].getResult(),
                 second.lookup(loads[1 + i].getResult()));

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

  packPrefixStores(loop, row, loads[1].getResult());

  ProgramGridTransformContract contract;
  contract.transforms.push_back(ProgramGridTransform{0, 1, 2, false, false});
  contract.transforms.push_back(ProgramGridTransform{1, 0, 2, false, false});
  if (failed(setProgramGridTransformContract(*scratch, contract)) ||
      failed(mlir::verify(scratch->getOperation())) ||
      failed(commitProgramGridFunctionFromSandbox(original, fn)))
    return;
  module->setAttr(kProgramGridTransformsAttr,
                  (*scratch)->getAttr(kProgramGridTransformsAttr));
}

} // namespace mlir::triton::cfg::triangular_prefix
#endif
