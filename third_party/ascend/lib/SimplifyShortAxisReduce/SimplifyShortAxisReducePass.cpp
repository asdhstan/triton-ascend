//===- SimplifyShortAxisReduce.cpp - Rewrite reshape/reduce/broadcast CAS -=///
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Recognises the bitonic-sort CAS pattern (Triton IR level):
//   tt.reshape [N] → [A,2,B]
//     → arith.mulf/muli with constant mask [1,0] or [0,1] on the size-2 axis
//     → tt.reduce axis=1 → tt.expand_dims → tt.broadcast → tt.reshape [N]
// and rewrites into pure layout ops + elementwise select:
//   tt.trans → tt.reshape → tt.split
//   → arith.cmpf, arith.select (conditional swap per pair)
//   → tt.join → tt.reshape → tt.trans → tt.reshape
//
// This eliminates the real arithmetic reduction (addf/addi) over extent-2,
// which in the SIMT path forces cross-lane shfl_down.  Split/join lower to
// register-level pairing on the Ascend NPU.
//
//===----------------------------------------------------------------------===//

#include "SimplifyShortAxisReduce/SimplifyShortAxisReducePass.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "simplify-short-axis-reduce"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "] ")

using namespace mlir;

namespace mlir {
namespace triton {


namespace {

using namespace mlir::triton;

// =========================================================================
//  Constant-folding helpers for small integer tensors (up to a few elements)
// =========================================================================

static std::optional<SmallVector<APInt>>
evalSmallIntTensor(Value v, int depth = 0) {
  if (depth > 6)
    return std::nullopt;

  // DenseElementsAttr constant
  if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<DenseElementsAttr>(c.getValue())) {
      SmallVector<APInt> out;
      for (auto val : attr.getValues<APInt>())
        out.push_back(val);
      return out;
    }
  }

  // tt.make_range {start, end}
  if (auto mr = v.getDefiningOp<triton::MakeRangeOp>()) {
    int64_t start = mr.getStartAttr().getInt();
    int64_t end = mr.getEndAttr().getInt();
    SmallVector<APInt> out;
    for (int64_t i = start; i < end; ++i)
      out.push_back(APInt(32, i));
    return out;
  }

  // tt.expand_dims / tt.broadcast — propagate the source values
  if (auto ex = v.getDefiningOp<triton::ExpandDimsOp>())
    return evalSmallIntTensor(ex.getSrc(), depth + 1);
  if (auto br = v.getDefiningOp<triton::BroadcastOp>())
    return evalSmallIntTensor(br.getOperand(), depth + 1);

  // tt.reshape — propagate if same number of elements
  if (auto rs = v.getDefiningOp<triton::ReshapeOp>())
    return evalSmallIntTensor(rs.getSrc(), depth + 1);

  // arith.subi — elementwise subtraction
  if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    auto a = evalSmallIntTensor(sub.getLhs(), depth + 1);
    auto b = evalSmallIntTensor(sub.getRhs(), depth + 1);
    if (a && b && a->size() == b->size()) {
      for (auto &val : *a)
        val = val - (*b)[&val - a->data()];
      return a;
    }
  }
  // arith.xori — elementwise xor
  if (auto xr = v.getDefiningOp<arith::XOrIOp>()) {
    auto a = evalSmallIntTensor(xr.getLhs(), depth + 1);
    auto b = evalSmallIntTensor(xr.getRhs(), depth + 1);
    if (a && b && a->size() == b->size()) {
      for (auto &val : *a)
        val = val ^ (*b)[&val - a->data()];
      return a;
    }
  }

  return std::nullopt;
}

/// Evaluate a "mask" value back to a (val0, val1) pair on axis 1.
/// The mask must be (1,0) → left/select or (0,1) → right/deselect.
/// Returns the two values on success.
static std::optional<std::pair<int, int>>
evalAxis1IntMask(Value mask) {
  // Unpeel broadcasts until we find the [1,2,1] or similarly small seed.
  Value src = mask;
  while (auto br = src.getDefiningOp<triton::BroadcastOp>())
    src = br.getOperand();

  auto vals = evalSmallIntTensor(src);
  if (!vals || vals->size() != 2)
    return std::nullopt;

  int v0 = static_cast<int>((*vals)[0].getSExtValue());
  int v1 = static_cast<int>((*vals)[1].getSExtValue());
  return std::make_pair(v0, v1);
}

static std::optional<std::pair<int, int>>
evalAxis1FloatMask(Value mask) {
  Value src = mask;
  while (auto br = src.getDefiningOp<triton::BroadcastOp>())
    src = br.getOperand();

  // If it's sitofp, evaluate the integer source.
  if (auto sitofp = src.getDefiningOp<arith::SIToFPOp>()) {
    auto intVals = evalSmallIntTensor(sitofp.getOperand());
    if (!intVals || intVals->size() != 2)
      return std::nullopt;
    return std::make_pair(
        static_cast<int>((*intVals)[0].getSExtValue()),
        static_cast<int>((*intVals)[1].getSExtValue()));
  }

  // Direct float constant (unlikely for this kernel but handle).
  if (auto c = src.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<DenseElementsAttr>(c.getValue())) {
      auto fvals = attr.getValues<APFloat>();
      if (fvals.size() != 2)
        return std::nullopt;
      float f0 = fvals[0].convertToFloat();
      float f1 = fvals[1].convertToFloat();
      return std::make_pair(static_cast<int>(f0), static_cast<int>(f1));
    }
  }
  return std::nullopt;
}

// =========================================================================
// Chain tracers
// =========================================================================

/// Given a value expected to be the [N] result of a left/right chain
/// (reshape(broadcast(expand(reduce(mulf(y, mask), axis=1))))), trace
/// back to the reduce op.  Returns nullptr on failure.
static triton::ReduceOp traceToReduce(Value v) {
  // v is the [N] result.
  auto rsp = v.getDefiningOp<triton::ReshapeOp>();
  if (!rsp)
    return nullptr;
  auto bcast = rsp.getSrc().getDefiningOp<triton::BroadcastOp>();
  if (!bcast)
    return nullptr;
  auto expand = bcast.getSrc().getDefiningOp<triton::ExpandDimsOp>();
  if (!expand)
    return nullptr;
  return expand.getSrc().getDefiningOp<triton::ReduceOp>();
}

/// Given a reduce axis=1, trace back to the reshape [N]→[A,2,B] that
/// feeds it (through the mulf/muli).
/// Fills out shapeOut = (A,B) on success.
static triton::ReshapeOp getReshapeFromReduce(triton::ReduceOp red,
                                              int64_t &A, int64_t &B) {
  if (red.getAxis() != 1)
    return nullptr;
  Value opVal = red.getOperand(0);
  auto defOp = opVal.getDefiningOp();
  if (!defOp)
    return nullptr;

  Value mulLhs, mulRhs;
  if (auto mulf = dyn_cast<arith::MulFOp>(defOp)) {
    mulLhs = mulf.getLhs();
    mulRhs = mulf.getRhs();
  } else if (auto muli = dyn_cast<arith::MulIOp>(defOp)) {
    mulLhs = muli.getLhs();
    mulRhs = muli.getRhs();
  } else {
    return nullptr;
  }

  triton::ReshapeOp rsp = mulLhs.getDefiningOp<triton::ReshapeOp>();
  if (!rsp)
    rsp = mulRhs.getDefiningOp<triton::ReshapeOp>();
  if (!rsp)
    return nullptr;

  auto dstTy = dyn_cast<RankedTensorType>(rsp.getType());
  if (!dstTy || dstTy.getRank() != 3 || dstTy.getDimSize(1) != 2)
    return nullptr;

  A = dstTy.getDimSize(0);
  B = dstTy.getDimSize(2);
  return rsp;
}

/// Confirm that a mask operand (mulf with the reshape) is a (1,0) or (0,1)
/// selection mask on axis 1.  Returns true and sets isLeft to (1,0).
static bool isSelectionMask(Value mask, bool &isLeft) {
  if (auto rt = dyn_cast<RankedTensorType>(mask.getType())) {
    if (rt.getElementType().isInteger(32)) {
      auto p = evalAxis1IntMask(mask);
      if (p) {
        if (p->first == 1 && p->second == 0) { isLeft = true; return true; }
        if (p->first == 0 && p->second == 1) { isLeft = false; return true; }
      }
    } else if (rt.getElementType().isF32()) {
      auto p = evalAxis1FloatMask(mask);
      if (p) {
        if (abs(p->first) == 1 && abs(p->second) == 0) { isLeft = true; return true; }
        if (abs(p->first) == 0 && abs(p->second) == 1) { isLeft = false; return true; }
      }
    }
  }
  return false;
}

// =========================================================================
// CASCluster — one compare-and-swap step
// =========================================================================
struct CASCluster {
  // The switch decision: cmpi ne(extui(cmpf ogt(left, right)), flip)
  // OR the cmpf result directly (order=False, no flip).
  arith::CmpIOp decisionCmp = nullptr; // result is [N] i1 (null for direct-cmpf)
  arith::CmpFOp decisionCmpf = nullptr; // the underlying cmpf ogt (always set)

  // Score pre-CAS value and its reshape [N]→[A,2,B]
  Value scoreIn = nullptr;          // f32 [N]
  triton::ReshapeOp scoreReshape = nullptr;
  bool scoreLeftIsFirst = true;     // left mask = (1,0)

  // Idx pre-CAS value and its reshape
  Value idxIn = nullptr;            // i32 [N]
  triton::ReshapeOp idxReshape = nullptr;

  // The left/right chain [N] values
  Value leftScore = nullptr, rightScore = nullptr;
  Value leftIdx = nullptr, rightIdx = nullptr;

  // The flip tensor (i1 [N] or i32 [N])
  Value flip = nullptr;

  // The final results (user-replaced)
  Value newScore = nullptr; // f32 [N] — the bitcast of xori result
  Value newIdx = nullptr;   // i32 [N] — the xori result

  int64_t A = 0, B = 0; // from [A,2,B]
  int64_t N() const { return A * 2 * B; }
};

// =========================================================================
// Cluster collection — walk decision ops
// =========================================================================

/// Try to build a cluster from a cmpFOp(left, right) and its decision value.
/// decisionVal is the i1 tensor used to drive arith.select — it may be the
/// cmpFOp result directly (order=False) or the result of cmpi ne(..., flip).
/// Returns the cluster with incomplete idx side (idxReshape == nullptr).
static CASCluster buildClusterFromCmpf(arith::CmpFOp cmpfOp,
                                        Value decisionVal, Value flip) {
  CASCluster cl;
  Value leftScore = cmpfOp.getLhs();
  Value rightScore = cmpfOp.getRhs();

  auto lt = dyn_cast<RankedTensorType>(leftScore.getType());
  if (!lt || lt.getRank() != 1) return cl;
  int64_t N = lt.getDimSize(0);

  auto leftReduce = traceToReduce(leftScore);
  auto rightReduce = traceToReduce(rightScore);
  if (!leftReduce || !rightReduce) return cl;

  int64_t A = 0, B = 0;
  auto scoreReshape = getReshapeFromReduce(leftReduce, A, B);
  if (!scoreReshape || A * 2 * B != N) return cl;
  int64_t tmpA, tmpB;
  auto scoreReshapeR = getReshapeFromReduce(rightReduce, tmpA, tmpB);
  if (scoreReshapeR != scoreReshape) return cl;

  auto mulfL = leftReduce.getOperand(0).getDefiningOp<arith::MulFOp>();
  auto mulfR = rightReduce.getOperand(0).getDefiningOp<arith::MulFOp>();
  if (!mulfL || !mulfR) return cl;

  Value maskL = (mulfL.getLhs() == scoreReshape.getResult())
                    ? mulfL.getRhs() : mulfL.getLhs();
  Value maskR = (mulfR.getLhs() == scoreReshape.getResult())
                    ? mulfR.getRhs() : mulfR.getLhs();
  bool leftIsFirst = false, rightIsFirst = false;
  if (!isSelectionMask(maskL, leftIsFirst) ||
      !isSelectionMask(maskR, rightIsFirst) ||
      leftIsFirst == rightIsFirst) return cl;

  cl.scoreIn = scoreReshape.getSrc();
  cl.scoreReshape = scoreReshape;
  cl.leftScore = leftScore;
  cl.rightScore = rightScore;
  cl.flip = flip;
  cl.A = A;
  cl.B = B;
  cl.decisionCmpf = cmpfOp;

  // Find score select: a select using decisionVal with true-val = xori(bitcast(L), bitcast(R))
  for (auto *user : decisionVal.getUsers()) {
    auto sel = dyn_cast<arith::SelectOp>(user);
    if (!sel) continue;
    auto xoriOp = sel.getTrueValue().getDefiningOp<arith::XOrIOp>();
    if (!xoriOp) continue;
    auto bcA = xoriOp.getLhs().getDefiningOp<triton::BitcastOp>();
    auto bcB = xoriOp.getRhs().getDefiningOp<triton::BitcastOp>();
    if (bcA && bcB) {
      // Score side
      if (sel.getResult().hasOneUse()) {
        auto fx = dyn_cast<arith::XOrIOp>(*sel.getResult().user_begin());
        if (fx) {
          triton::BitcastOp scoreBc = nullptr;
          for (auto *u2 : fx.getResult().getUsers()) {
            scoreBc = dyn_cast<triton::BitcastOp>(u2);
            if (scoreBc) break;
          }
          cl.newScore = scoreBc ? scoreBc.getResult() : fx.getResult();
        }
      }
    } else {
      // Idx side
      cl.leftIdx = xoriOp.getLhs();
      cl.rightIdx = xoriOp.getRhs();
      // Trace to idxIn / idxReshape via chain
      if (auto iRed = traceToReduce(cl.leftIdx)) {
        int64_t iA = 0, iB = 0;
        cl.idxReshape = getReshapeFromReduce(iRed, iA, iB);
        if (cl.idxReshape)
          cl.idxIn = cl.idxReshape.getSrc();
      }
      if (sel.getResult().hasOneUse()) {
        auto fx = dyn_cast<arith::XOrIOp>(*sel.getResult().user_begin());
        if (fx) cl.newIdx = fx.getResult();
      }
    }
  }
  return cl;
}

static SmallVector<CASCluster> collectClusters(triton::FuncOp fn) {
  SmallVector<CASCluster> clusters;
  llvm::SmallDenseSet<Operation *, 32> matchedCmpfOps;

  // --- Round 1: Walk CmpIOp (rising phase order=2 / merge phase order=True) ---
  fn.walk([&](arith::CmpIOp cmp) {
    if (cmp.getPredicate() != arith::CmpIPredicate::ne)
      return WalkResult::advance();

    Value cmpLhs = cmp.getLhs();
    Value cmpRhs = cmp.getRhs();

    arith::CmpFOp cmpfOp = nullptr;
    if (auto extui = cmpLhs.getDefiningOp<arith::ExtUIOp>())
      cmpfOp = extui.getOperand().getDefiningOp<arith::CmpFOp>();
    else
      cmpfOp = cmpLhs.getDefiningOp<arith::CmpFOp>();
    if (!cmpfOp || cmpfOp.getPredicate() != arith::CmpFPredicate::OGT)
      return WalkResult::advance();

    Value decision = cmp.getResult();
    Value flip = cmpRhs;
    auto cl = buildClusterFromCmpf(cmpfOp, decision, flip);
    if (cl.scoreReshape) {
      matchedCmpfOps.insert(cmpfOp);
      clusters.push_back(cl);
    }
    return WalkResult::advance();
  });

  // --- Round 2: Walk CmpFOp directly (merge phase order=False, no cmpi ne) ---
  fn.walk([&](arith::CmpFOp cmpfOp) {
    if (cmpfOp.getPredicate() != arith::CmpFPredicate::OGT)
      return WalkResult::advance();
    // Skip already matched cmfps.
    if (matchedCmpfOps.contains(cmpfOp))
      return WalkResult::advance();
    // The result must be used by a select (not by extui/cmfi ne).
    bool hasSelectUser = false;
    for (auto *u : cmpfOp.getResult().getUsers())
      if (isa<arith::SelectOp>(u)) hasSelectUser = true;
    if (!hasSelectUser)
      return WalkResult::advance();

    auto cl = buildClusterFromCmpf(cmpfOp, cmpfOp.getResult(), Value());
    if (cl.scoreReshape) {
      matchedCmpfOps.insert(cmpfOp);
      clusters.push_back(cl);
    }
    return WalkResult::advance();
  });

  return clusters;
}

// =========================================================================
// Cluster rewriting
// =========================================================================

static bool rewriteCluster(CASCluster &cl, OpBuilder &b, Location loc) {
  if (!cl.scoreReshape || !cl.idxReshape)
    return false;

  LLVM_DEBUG(DBGS() << "rewriting CAS [A=" << cl.A << ", B=" << cl.B
                    << ", N=" << cl.N() << "]\n");

  int64_t half = cl.A * cl.B;
  Type i32Ty = b.getI32Type();

  auto tNF32 = RankedTensorType::get({cl.N()}, b.getF32Type());
  auto tNi32 = RankedTensorType::get({cl.N()}, i32Ty);
  auto tAB2f32 = RankedTensorType::get({cl.A, cl.B, 2}, b.getF32Type());
  auto tAB2i32 = RankedTensorType::get({cl.A, cl.B, 2}, i32Ty);
  auto tH2f32 = RankedTensorType::get({half, 2}, b.getF32Type());
  auto tH2i32 = RankedTensorType::get({half, 2}, i32Ty);
  auto tHf32 = RankedTensorType::get({half}, b.getF32Type());
  auto tHi32 = RankedTensorType::get({half}, i32Ty);

  SmallVector<int32_t> perm021 = {0, 2, 1};

  // ---- 1. Reorganise score into pairs ----
  Value yScore = cl.scoreReshape.getResult();
  auto tScore = b.create<triton::TransOp>(loc, yScore, perm021);
  auto prScore = b.create<triton::ReshapeOp>(loc, tH2f32, tScore,
                                              /*allowReorder=*/false);
  auto splitScore = b.create<triton::SplitOp>(loc, prScore);
  Value evenScore = splitScore.getOutLHS();
  Value oddScore  = splitScore.getOutRHS();

  // ---- 2. Reorganise idx into pairs ----
  Value yIdx = cl.idxReshape.getResult();
  auto tIdx = b.create<triton::TransOp>(loc, yIdx, perm021);
  auto prIdx = b.create<triton::ReshapeOp>(loc, tH2i32, tIdx,
                                            /*allowReorder=*/false);
  auto splitIdx = b.create<triton::SplitOp>(loc, prIdx);
  Value evenIdx = splitIdx.getOutLHS();
  Value oddIdx  = splitIdx.getOutRHS();

  // ---- 3. Reorganise flip the same way (only if present) ----
  Value flip = cl.flip;
  bool flipIsI1 = false;
  Value flipEven;

  if (flip) {
    Type flipElTy =
        cast<RankedTensorType>(flip.getType()).getElementType();
    flipIsI1 = flipElTy.isInteger(1);

    SmallVector<int64_t> flipA2Bshape = {cl.A, 2, cl.B};
    SmallVector<int64_t> flipH2shape = {half, 2};

    auto flipTyA2B = RankedTensorType::get(flipA2Bshape, flipElTy);
    auto flipTyH2 = RankedTensorType::get(flipH2shape, flipElTy);

    auto flipY = b.create<triton::ReshapeOp>(loc, flipTyA2B, flip,
                                             /*allowReorder=*/false);
    auto flipT = b.create<triton::TransOp>(loc, flipY, perm021);
    auto flipPr = b.create<triton::ReshapeOp>(loc, flipTyH2, flipT,
                                              /*allowReorder=*/false);
    auto splitFlip = b.create<triton::SplitOp>(loc, flipPr);
    flipEven = splitFlip.getOutLHS();
  }

  // ---- 4. Compute swap decision ----
  // (even > odd) as i1
  Value gtI1 = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT,
                                       evenScore, oddScore);
  Value swI1;
  if (!flip) {
    // order=False: no flip, decision = (even > odd) directly.
    swI1 = gtI1;
  } else if (flipIsI1) {
    // Merge phase: decision = (even > odd) ^ flip (i1).
    // extui both to i32, xori, then nonzero check.
    Value gtI32 = b.create<arith::ExtUIOp>(loc, tHi32, gtI1);
    Value flipI32 = b.create<arith::ExtUIOp>(loc, tHi32, flipEven);
    Value swI32 = b.create<arith::XOrIOp>(loc, gtI32, flipI32);
    Value zeroI32 = b.create<arith::ConstantOp>(
        loc, DenseElementsAttr::get(tHi32, b.getI32IntegerAttr(0)));
    swI1 = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                   swI32, zeroI32);
  } else {
    // Rising phase: flip is i32 [half].  decision = (even > odd) ^ flipEven
    Value gtI32 = b.create<arith::ExtUIOp>(loc, tHi32, gtI1);
    Value swI32 = b.create<arith::XOrIOp>(loc, gtI32, flipEven);
    Value zeroI32 = b.create<arith::ConstantOp>(
        loc, DenseElementsAttr::get(tHi32, b.getI32IntegerAttr(0)));
    swI1 = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                   swI32, zeroI32);
  }

  // ---- 5. Conditional swap (select) ----
  Value newEvenScore = b.create<arith::SelectOp>(loc, tHf32, swI1,
                                                  oddScore, evenScore);
  Value newOddScore  = b.create<arith::SelectOp>(loc, tHf32, swI1,
                                                  evenScore, oddScore);
  Value newEvenIdx   = b.create<arith::SelectOp>(loc, tHi32, swI1,
                                                  oddIdx, evenIdx);
  Value newOddIdx    = b.create<arith::SelectOp>(loc, tHi32, swI1,
                                                  evenIdx, oddIdx);

  // ---- 6. Join back to [half, 2] ----
  auto joinScore = b.create<triton::JoinOp>(loc, newEvenScore, newOddScore);
  auto joinIdx   = b.create<triton::JoinOp>(loc, newEvenIdx, newOddIdx);

  // ---- 7. Reshape back to [A, B, 2] ----
  auto rScore = b.create<triton::ReshapeOp>(loc, tAB2f32, joinScore,
                                             /*allowReorder=*/false);
  auto rIdx   = b.create<triton::ReshapeOp>(loc, tAB2i32, joinIdx,
                                             /*allowReorder=*/false);

  // ---- 8. Trans back to [A, 2, B] ----
  SmallVector<int32_t> perm021Rev = {0, 2, 1};
  auto invScore = b.create<triton::TransOp>(loc, rScore, perm021Rev);
  auto invIdx   = b.create<triton::TransOp>(loc, rIdx, perm021Rev);

  // ---- 9. Reshape back to [N] ----
  auto resScore = b.create<triton::ReshapeOp>(loc, tNF32, invScore,
                                              /*allowReorder=*/false);
  auto resIdx   = b.create<triton::ReshapeOp>(loc, tNi32, invIdx,
                                              /*allowReorder=*/false);

  // ---- 10. Replace old results ----
  // newScore may be a bitcast of the old xori result; replace its users.
  cl.newScore.replaceAllUsesWith(resScore);
  cl.newIdx.replaceAllUsesWith(resIdx);

  return true;
}

} // namespace

// =========================================================================
// Pass driver
// =========================================================================

void SimplifyShortAxisReducePass::getDependentDialects(
    DialectRegistry &registry) const {
  registry.insert<arith::ArithDialect, triton::TritonDialect>();
}

void SimplifyShortAxisReducePass::runOnOperation() {
    ModuleOp mod = getOperation();
    LLVM_DEBUG(DBGS() << "Running simplify-short-axis-reduce\n");

    // Collect clusters from all triton functions.
    SmallVector<CASCluster> allClusters;
    mod.walk([&](triton::FuncOp fn) {
      auto clusters = collectClusters(fn);
      allClusters.insert(allClusters.end(), clusters.begin(), clusters.end());
    });
    LLVM_DEBUG(DBGS() << "Found " << allClusters.size() << " CAS clusters\n");

    if (allClusters.empty())
      return;

    // Rewrite
    OpBuilder b(&getContext());
    Location loc = mod.getLoc();
    int rewritten = 0;

    for (auto &cl : allClusters) {
      b.setInsertionPoint(cl.decisionCmp ? (Operation *)cl.decisionCmp
                                         : (Operation *)cl.decisionCmpf);
      if (rewriteCluster(cl, b, loc))
        ++rewritten;
    }
    LLVM_DEBUG(DBGS() << "Rewrote " << rewritten << " CAS clusters\n");

    if (rewritten == 0)
      return;

    // ---- Erase old ops (cluster-driven) ----
    SmallVector<Operation *> toErase;

    auto collectChain = [&](Value v) {
      // v = [N] left/right result
      if (auto rspN = v.getDefiningOp<triton::ReshapeOp>()) {
        toErase.push_back(rspN);
        if (auto bcast = rspN.getSrc().getDefiningOp<triton::BroadcastOp>()) {
          toErase.push_back(bcast);
          if (auto exp = bcast.getSrc().getDefiningOp<triton::ExpandDimsOp>()) {
            toErase.push_back(exp);
            if (auto red = exp.getSrc().getDefiningOp<triton::ReduceOp>()) {
              toErase.push_back(red);
              if (auto mul = red.getOperand(0).getDefiningOp()) {
                toErase.push_back(mul);
              }
            }
          }
        }
      }
    };

    for (auto &cl : allClusters) {
      // Determine the decision value (i1 [N]) — either cmpi ne result or
      // cmpf result directly (order=False, no flip).
      Value decisionVal = cl.decisionCmp
                              ? cl.decisionCmp.getResult()
                              : cl.decisionCmpf.getResult();

      // Decision chain: for cmpi cases, erase cmpi ne + extui + cmpf.
      // For direct-cmpf case, only erase the cmpf.
      if (cl.decisionCmp) {
        toErase.push_back(cl.decisionCmp);
        if (auto extui = cl.decisionCmp.getLhs()
                             .getDefiningOp<arith::ExtUIOp>()) {
          toErase.push_back(extui);
          if (auto cmpf = extui.getOperand().getDefiningOp<arith::CmpFOp>())
            toErase.push_back(cmpf);
        } else if (auto cmpf = cl.decisionCmp.getLhs()
                                   .getDefiningOp<arith::CmpFOp>()) {
          toErase.push_back(cmpf);
        }
      } else {
        // Direct-cmpf: the cmpf ogt
        if (cl.decisionCmpf)
          toErase.push_back(cl.decisionCmpf);
      }

      // Score left/right chains
      collectChain(cl.leftScore);
      collectChain(cl.rightScore);
      // Idx left/right chains
      collectChain(cl.leftIdx);
      collectChain(cl.rightIdx);

      // Score/idx select + xori/bitcast chains
      for (auto *user : decisionVal.getUsers()) {
        auto sel = dyn_cast<arith::SelectOp>(user);
        if (!sel)
          continue;
        auto xoriOp = sel.getTrueValue().getDefiningOp<arith::XOrIOp>();
        if (!xoriOp)
          continue;
        if (auto bcA = xoriOp.getLhs().getDefiningOp<triton::BitcastOp>()) {
          // Score side
          toErase.push_back(xoriOp);
          toErase.push_back(sel);
          toErase.push_back(bcA);
          if (auto bcB =
                  xoriOp.getRhs().getDefiningOp<triton::BitcastOp>())
            toErase.push_back(bcB);
          if (sel.getResult().hasOneUse()) {
            auto fx =
                dyn_cast<arith::XOrIOp>(*sel.getResult().user_begin());
            if (fx) {
              toErase.push_back(fx);
              auto bc = fx.getResult().getDefiningOp<triton::BitcastOp>();
              if (bc && bc->use_empty())
                toErase.push_back(bc);
            }
          }
        } else {
          // Idx side
          toErase.push_back(xoriOp);
          toErase.push_back(sel);
          if (sel.getResult().hasOneUse()) {
            auto fx =
                dyn_cast<arith::XOrIOp>(*sel.getResult().user_begin());
            if (fx)
              toErase.push_back(fx);
          }
        }
      }
    }

    // Erase dead ops iteratively.
    LLVM_DEBUG(DBGS() << "erasing " << toErase.size() << " candidate ops\n");
    llvm::SmallDenseSet<Operation *, 32> erased;
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation *op : toErase) {
        if (op && op->use_empty() && !erased.contains(op)) {
          erased.insert(op);
          op->erase();
          changed = true;
        }
      }
    }

    // Sweep remaining dead ops (chains that were not individually tracked):
    // repeatedly erase any op whose results have no uses.  Bounded by IR size.
    for (int round = 0; round < 16; ++round) {
      bool any = false;
      mod.walk([&](Operation *op) {
        if (op->getNumResults() == 0)
          return WalkResult::advance();
        if (op->use_empty() &&
            !isa<triton::FuncOp, func::FuncOp, ModuleOp>(op) &&
            !op->getParentOfType<triton::FuncOp>())
          return WalkResult::advance(); // safety: only touch nested ops
        if (op->use_empty() && op->getBlock()) {
          op->erase();
          any = true;
        }
        return WalkResult::advance();
      });
      if (!any)
        break;
    }
  }

std::unique_ptr<OperationPass<ModuleOp>>
createSimplifyShortAxisReducePass() {
  return std::make_unique<SimplifyShortAxisReducePass>();
}

} // namespace triton
} // namespace mlir