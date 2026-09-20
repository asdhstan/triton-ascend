#ifndef TRITON_ADAPTER_SIMPLIFY_SHORT_AXIS_REDUCE_PASSES_H
#define TRITON_ADAPTER_SIMPLIFY_SHORT_AXIS_REDUCE_PASSES_H

#include "SimplifyShortAxisReducePass.h"

namespace mlir {
namespace triton {

#define GEN_PASS_REGISTRATION
#include "ascend/include/SimplifyShortAxisReduce/Passes.h.inc"

} // namespace triton
} // namespace mlir

#endif // TRITON_ADAPTER_SIMPLIFY_SHORT_AXIS_REDUCE_PASSES_H
