add_triton_library(SimplifyShortAxisReduce
  SimplifyShortAxisReducePass.cpp

  DEPENDS
  SimplifyShortAxisReducePassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransformUtils
  MLIRTransforms
  TritonIR
)
