#ifndef TRITON_ADAPTER_SIMPLIFY_SHORT_AXIS_REDUCE_PASS_H
#define TRITON_ADAPTER_SIMPLIFY_SHORT_AXIS_REDUCE_PASS_H

#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir {
namespace triton {

#define GEN_PASS_CLASSES
#include "ascend/include/SimplifyShortAxisReduce/Passes.h.inc"

std::unique_ptr<OperationPass<ModuleOp>> createSimplifyShortAxisReducePass();

class SimplifyShortAxisReducePass
    : public SimplifyShortAxisReduceBase<SimplifyShortAxisReducePass> {
public:
  SimplifyShortAxisReducePass() = default;
  void getDependentDialects(DialectRegistry &registry) const override;
  void runOnOperation() override;
};

} // namespace triton
} // namespace mlir

#endif // TRITON_ADAPTER_SIMPLIFY_SHORT_AXIS_REDUCE_PASS_H
