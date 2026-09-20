#ifndef SIMPLIFY_SHORT_AXIS_REDUCE_PASSES
#define SIMPLIFY_SHORT_AXIS_REDUCE_PASSES

include "mlir/Pass/PassBase.td"

def SimplifyShortAxisReduce : Pass<"simplify-short-axis-reduce", "mlir::ModuleOp"> {
  let summary = "Rewrite reshape→reduce(extent=2)→broadcast CAS chains using split/join";
  let description = [{
    Recognizes the bitonic-sort compare-and-swap (CAS) pattern in Triton IR:
      tt.reshape [N]→[A,2,B]
        → arith.muli/mulf with constant mask ([1,0] or [0,1] on axis 1)
        → tt.reduce axis=1 → tt.expand_dims → tt.broadcast → tt.reshape [N]
    and replaces it with a pure layout+elementwise sequence:
      tt.trans [A,2,B]→[A,B,2] → tt.reshape → tt.split
      → arith.cmpf → arith.select (conditional swap) → tt.join
      → tt.trans [A,B,2]→[A,2,B] → tt.reshape [N]
    This eliminates real arithmetic reductions over extent-2 axes, replacing
    them with register-level split/join (no cross-thread data movement).
  }];
  let constructor = "triton::createSimplifyShortAxisReducePass()";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect",
  ];
}

#endif // SIMPLIFY_SHORT_AXIS_REDUCE_PASSES
