// RUN: triton-opt %s --verify-each -graph-optimize='compile-on-910-95=true' -graph-optimize='compile-on-910-95=true' | FileCheck %s
// RUN: triton-opt %s -graph-optimize | FileCheck %s --check-prefix=MISS
// RUN: triton-opt %s -graph-optimize='compile-on-910-95=true compile-mode=simt_only' | FileCheck %s --check-prefix=MISS
// RUN: triton-opt %s -graph-optimize='compile-on-910-95=true rule-mask=0' | FileCheck %s --check-prefix=MISS
// RUN: sed 's/math.exp2/math.exp/g' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=MISS
// RUN: sed 's/tt.addptr %arg4,/tt.addptr %arg0,/g' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=MISS
// RUN: sed 's/arith.remsi %arg9, %c128_i64/arith.remsi %arg9, %c16_i64/g' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=MISS
// RUN: sed 's/arith.divsi %10, %c16_i64/arith.divsi %10, %c128_i64/' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=MISS
// RUN: sed 's/arith.addi %arg9, %80/arith.addi %arg9, %c1_i64/' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=MISS
// RUN: sed 's/arith.subf %61, %95/arith.subf %95, %61/' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=MISS
// RUN: sed 's/arith.addi %15, %81/arith.addi %15, %26/g' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=P0
// RUN: sed 's/tt.store %117, %108/tt.store %117, %102/g' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=P0
// RUN: sed 's/arith.cmpi sge, %7, %4/arith.cmpi sge, %7, %3/g' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=P0

// RUN: sed 's/512/256/g;s/4096/2048/g' %s | triton-opt --verify-each -graph-optimize='compile-on-910-95=true' -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=PAIR
// RUN: sed 's/512/256/g;s/4096/2048/g;s/arith.cmpi slt, %arg9/arith.cmpi sle, %arg9/g' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=HEAD
// RUN: sed 's/512/256/g;s/4096/2048/g;s/tt.splat %arg6/tt.splat %cst_3/g' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=HEAD

// RUN: sed 's/512/256/g;s/4096/2048/g;s/tt.store %112, %113, %24 :/tt.store %112, %113, %24 {tt.store_hint} :/' %s | triton-opt -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=UNPACKED

// H=16, K=256. Double the head count and adjust both output strides.
// RUN: sed '/^\/\//d;s/512/256/g;s/1024/2048/g;s/4x/8x/g;s/dense<8>/dense<16>/g;s/end = 4 :/end = 8 :/g;s/constant 4 : i64/constant 8 : i64/g' %s \
// RUN:   | sed 's/constant 128 : i64/constant 128 : i64\n    %c256_i64 = arith.constant 256 : i64/g;s/\(%17 = arith.muli %6, \|%75 = arith.muli %7, \)%c128_i64/\1%c256_i64/g' > %t.mlir
// RUN: triton-opt %t.mlir --verify-each -graph-optimize='compile-on-910-95=true' \
// RUN:   --triton-to-unstructure='compile-on-910-95=true compile-mode=simd_simt_template' \
// RUN:   --triton-to-hivm --triton-to-hfusion --triton-to-llvm --triton-to-structured='compile-on-910-95=true' \
// RUN:   --mark-redundant-reduce-index --triton-to-linalg='named-ops=true compile-on-910-95=true enable-select-analysis=true compile-mode=simd_simt_template' \
// RUN:   | FileCheck %s --check-prefix=JOINT
// RUN: sed 's/tt.store %112, %113, %24 :/tt.store %112, %113, %24 {tt.store_hint} :/' %t.mlir \
// RUN:   | triton-opt --verify-each -graph-optimize='compile-on-910-95=true' | FileCheck %s --check-prefix=NOJOINT

// JOINT: scf.for %[[IV:.*]] = %[[START:.*]] to {{.*}} iter_args
// JOINT: %[[OFFSET:.*]] = arith.subi %[[IV]], %[[START]] : i64
// JOINT: %[[J:.*]] = arith.subi %[[ROW:.*]], %[[OFFSET]] : i64
// JOINT-NOT: memref.copy
// JOINT: %[[P:.*]] = arith.cmpi slt, %[[J]], %[[ROW]]
// JOINT: %[[W:.*]]:2 = scf.if %[[P]] -> (tensor<16x256xf32>, tensor<16x256xf32>)
// JOINT-COUNT-2: memref.copy
// JOINT: %[[K:.*]] = arith.extf {{.*}} : tensor<16x256xbf16> to tensor<16x256xf32>
// JOINT: arith.subf %[[G:.*]], %[[GJ:.*]] :
// JOINT: math.exp2
// JOINT: arith.mulf %[[K]],
// JOINT: arith.subf {{.*}}, %[[GJ]] :
// JOINT: math.exp2
// JOINT: arith.mulf %[[K]],
// JOINT: scf.yield
// JOINT: } else {
// JOINT-NOT: memref.copy
// JOINT: arith.subf %[[G]], %[[G]] :
// JOINT: math.exp2
// JOINT: arith.subf {{.*}}, %[[G]] :
// JOINT: math.exp2
// JOINT: scf.yield
// JOINT: arith.bitcast %[[W]]#0
// JOINT: %[[A:.*]] = arith.bitcast
// JOINT: arith.bitcast %[[W]]#1
// JOINT: %[[B:.*]] = arith.bitcast
// JOINT-COUNT-2: arith.mulf {{.*}}, %[[A]] : tensor<16x256xf32>
// JOINT-COUNT-2: arith.mulf {{.*}}, %[[B]] : tensor<16x256xf32>
// JOINT-COUNT-2: tensor.insert_slice
// JOINT: scf.yield
// JOINT-NOT: scf.if {{.*}} -> (tensor<16x256xf32>, tensor<16x256xf32>)

// NOJOINT: scf.if
// NOJOINT: scf.for
// NOJOINT-NOT: scf.if
// NOJOINT: math.exp2 {{.*}}tensor<16x256xf32>
// NOJOINT-NOT: math.exp2
// NOJOINT: tt.store
// NOJOINT: math.exp2 {{.*}}tensor<16x256xf32>

// UNPACKED: hacc.program_grid_transforms
// UNPACKED-SAME: axis = 0 : i64, factor = 2 : i64
// UNPACKED: scf.if
// UNPACKED: scf.for
// UNPACKED-NOT: iter_args
// UNPACKED: tt.store {{.*}}tensor<8x!tt.ptr<bf16>>
// UNPACKED: tt.store {{.*}}tensor<8x!tt.ptr<f32>>
// UNPACKED-NOT: tensor.insert_slice

// PAIR: hacc.program_grid_transforms
// PAIR-SAME: axis = 1 : i64, factor = 2 : i64
// PAIR-SAME: axis = 0 : i64, factor = 2 : i64
// PAIR: arith.ori %arg9, %arg8
// PAIR: arith.constant 14 : i32
// PAIR: scf.if
// PAIR-COUNT-8: tt.load
// PAIR: scf.for
// PAIR-SAME: iter_args
// PAIR: tt.load {{.*}}tensor<8x256x!tt.ptr<bf16>>
// PAIR: tt.load {{.*}}tensor<8x256x!tt.ptr<f32>>
// PAIR-NOT: tt.load
// PAIR-NOT: scf.if
// PAIR: math.exp2
// PAIR-COUNT-2: "tt.reduce"
// PAIR-NOT: tensor.insert_slice
// PAIR: tt.store {{.*}}tensor<8x!tt.ptr<bf16>>
// PAIR: tt.store {{.*}}tensor<8x!tt.ptr<f32>>
// PAIR-NOT: tt.load
// PAIR: math.exp2
// PAIR-COUNT-2: "tt.reduce"
// PAIR-NOT: tt.store
// PAIR-COUNT-2: tensor.insert_slice
// PAIR-NOT: tensor.insert_slice
// PAIR: scf.yield
// PAIR-NOT: tt.load
// PAIR: math.exp2
// PAIR-NOT: tt.store
// PAIR: tensor.insert_slice
// PAIR: tt.trans
// PAIR: tt.store {{.*}}tensor<8x16x!tt.ptr<bf16>>
// PAIR: tensor.insert_slice
// PAIR: tt.trans
// PAIR: tt.store {{.*}}tensor<8x16x!tt.ptr<f32>>
// PAIR-NOT: tt.store
// PAIR: } else {
// PAIR: scf.for
// PAIR: scf.for
// PAIR: tt.store {{.*}}tensor<8x!tt.ptr<bf16>>
// PAIR: tt.store {{.*}}tensor<8x!tt.ptr<f32>>

// HEAD: hacc.program_grid_transforms
// HEAD-SAME: axis = 1 : i64, factor = 2 : i64
// HEAD-NOT: axis = 0 : i64, factor = 2 : i64
// HEAD: tt.get_num_programs x
// HEAD-NOT: scf.if
// HEAD: scf.for

// P0-NOT: hacc.program_grid_transforms
// P0: tt.get_num_programs x
// P0: tt.make_range {end = 4
// P0: tt.load {{.*}}tensor<4x512x!tt.ptr<bf16>>

// CHECK: hacc.program_grid_transforms
// CHECK-SAME: axis = 1 : i64, factor = 2 : i64
// CHECK-SAME: kind = "ceil_div"
// CHECK-NOT: axis = 0 : i64, factor = 2 : i64
// CHECK-LABEL: tt.func public @triangular_scores
// CHECK: %[[X:.*]] = tt.get_program_id x
// CHECK: %[[GX:.*]] = tt.get_num_programs x
// CHECK: arith.ori %[[GX]], %arg8
// CHECK: arith.constant 127 : i32
// CHECK: %[[OK:.*]] = arith.cmpi eq
// CHECK: arith.constant -128 : i32
// CHECK: arith.shli
// CHECK: arith.shrui %[[X]]
// CHECK: %[[PID:.*]] = arith.select %[[OK]], %{{.*}}, %[[X]]
// CHECK-NEXT: arith.extsi %[[PID]] : i32 to i64
// CHECK-NOT: tt.get_num_programs
// CHECK: tt.get_program_id y
// CHECK: tt.make_range {end = 8
// CHECK: arith.minsi %arg10,
// CHECK: tt.load {{.*}}tensor<8x512x!tt.ptr<bf16>>
// CHECK: scf.for
// CHECK: math.exp2 {{.*}}tensor<8x512xf32>
// CHECK-COUNT-2: "tt.reduce"{{.*}}axis = 1
// CHECK: tt.store
// CHECK: tt.store
// MISS-LABEL: tt.func public @triangular_scores
// MISS-NOT: tt.get_num_programs
// MISS: scf.for

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @triangular_scores(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<bf16>, %arg4: !tt.ptr<bf16>, %arg5: !tt.ptr<f32>, %arg6: f32, %arg7: i32, %arg8: i32) attributes {noinline = false} {
    %c0_i64 = arith.constant 0 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<4x512xbf16>
    %cst_0 = arith.constant dense<8> : tensor<4xi64>
    %c1024_i64 = arith.constant 1024 : i64
    %c4096_i64 = arith.constant 4096 : i64
    %cst_1 = arith.constant dense<16> : tensor<4xi64>
    %cst_2 = arith.constant dense<128> : tensor<4xi64>
    %cst_3 = arith.constant 1.000000e+00 : f32
    %c1_i64 = arith.constant 1 : i64
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<4x512xf32>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %cst_6 = arith.constant dense<512> : tensor<4x1xi64>
    %cst_7 = arith.constant dense<512> : tensor<512xi32>
    %c4_i64 = arith.constant 4 : i64
    %c16_i64 = arith.constant 16 : i64
    %c128_i64 = arith.constant 128 : i64
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = tt.get_program_id y : i32
    %3 = arith.extsi %2 : i32 to i64
    %4 = arith.extsi %arg8 : i32 to i64
    %5 = arith.divsi %1, %4 : i64
    %6 = arith.muli %5, %4 : i64
    %7 = arith.remsi %1, %4 : i64
    %8 = arith.cmpi sge, %7, %4 : i64
    cf.cond_br %8, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    tt.return
  ^bb2:  // pred: ^bb0
    %9 = arith.divsi %7, %c128_i64 : i64
    %10 = arith.remsi %7, %c128_i64 : i64
    %11 = arith.divsi %10, %c16_i64 : i64
    %12 = arith.muli %9, %c128_i64 : i64
    %13 = arith.muli %11, %c16_i64 : i64
    %14 = arith.addi %12, %13 : i64
    %15 = arith.muli %6, %c4096_i64 : i64
    %16 = arith.muli %6, %c1024_i64 : i64
    %17 = arith.muli %6, %c128_i64 : i64
    %18 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %19 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>
    %20 = arith.muli %3, %c4_i64 : i64
    %21 = arith.extsi %18 : tensor<4xi32> to tensor<4xi64>
    %22 = tt.splat %20 : i64 -> tensor<4xi64>
    %23 = arith.addi %22, %21 : tensor<4xi64>
    %24 = arith.cmpi slt, %23, %cst_0 : tensor<4xi64>
    %25 = arith.cmpi slt, %19, %cst_7 : tensor<512xi32>
    %26 = arith.muli %7, %c4096_i64 : i64
    %27 = arith.addi %15, %26 : i64
    %28 = tt.addptr %arg0, %27 : !tt.ptr<bf16>, i64
    %29 = tt.expand_dims %23 {axis = 1 : i32} : tensor<4xi64> -> tensor<4x1xi64>
    %30 = arith.muli %29, %cst_6 : tensor<4x1xi64>
    %31 = tt.splat %28 : !tt.ptr<bf16> -> tensor<4x1x!tt.ptr<bf16>>
    %32 = tt.addptr %31, %30 : tensor<4x1x!tt.ptr<bf16>>, tensor<4x1xi64>
    %33 = tt.expand_dims %19 {axis = 0 : i32} : tensor<512xi32> -> tensor<1x512xi32>
    %34 = tt.broadcast %32 : tensor<4x1x!tt.ptr<bf16>> -> tensor<4x512x!tt.ptr<bf16>>
    %35 = tt.broadcast %33 : tensor<1x512xi32> -> tensor<4x512xi32>
    %36 = tt.addptr %34, %35 : tensor<4x512x!tt.ptr<bf16>>, tensor<4x512xi32>
    %37 = tt.addptr %arg1, %27 : !tt.ptr<bf16>, i64
    %38 = tt.splat %37 : !tt.ptr<bf16> -> tensor<4x1x!tt.ptr<bf16>>
    %39 = tt.addptr %38, %30 : tensor<4x1x!tt.ptr<bf16>>, tensor<4x1xi64>
    %40 = tt.broadcast %39 : tensor<4x1x!tt.ptr<bf16>> -> tensor<4x512x!tt.ptr<bf16>>
    %41 = tt.addptr %40, %35 : tensor<4x512x!tt.ptr<bf16>>, tensor<4x512xi32>
    %42 = tt.addptr %arg2, %27 : !tt.ptr<f32>, i64
    %43 = tt.splat %42 : !tt.ptr<f32> -> tensor<4x1x!tt.ptr<f32>>
    %44 = tt.addptr %43, %30 : tensor<4x1x!tt.ptr<f32>>, tensor<4x1xi64>
    %45 = tt.broadcast %44 : tensor<4x1x!tt.ptr<f32>> -> tensor<4x512x!tt.ptr<f32>>
    %46 = tt.addptr %45, %35 : tensor<4x512x!tt.ptr<f32>>, tensor<4x512xi32>
    %47 = tt.addptr %arg3, %27 : !tt.ptr<bf16>, i64
    %48 = tt.splat %47 : !tt.ptr<bf16> -> tensor<4x1x!tt.ptr<bf16>>
    %49 = tt.addptr %48, %30 : tensor<4x1x!tt.ptr<bf16>>, tensor<4x1xi64>
    %50 = tt.broadcast %49 : tensor<4x1x!tt.ptr<bf16>> -> tensor<4x512x!tt.ptr<bf16>>
    %51 = tt.addptr %50, %35 : tensor<4x512x!tt.ptr<bf16>>, tensor<4x512xi32>
    %52 = tt.expand_dims %24 {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %53 = tt.expand_dims %25 {axis = 0 : i32} : tensor<512xi1> -> tensor<1x512xi1>
    %54 = tt.broadcast %52 : tensor<4x1xi1> -> tensor<4x512xi1>
    %55 = tt.broadcast %53 : tensor<1x512xi1> -> tensor<4x512xi1>
    %56 = arith.andi %54, %55 : tensor<4x512xi1>
    %57 = tt.load %36, %56, %cst : tensor<4x512x!tt.ptr<bf16>>
    %58 = arith.extf %57 : tensor<4x512xbf16> to tensor<4x512xf32>
    %59 = tt.load %41, %56, %cst : tensor<4x512x!tt.ptr<bf16>>
    %60 = arith.extf %59 : tensor<4x512xbf16> to tensor<4x512xf32>
    %61 = tt.load %46, %56, %cst_4 : tensor<4x512x!tt.ptr<f32>>
    %62 = tt.load %51, %56, %cst : tensor<4x512x!tt.ptr<bf16>>
    %63 = arith.extf %62 : tensor<4x512xbf16> to tensor<4x512xf32>
    %64 = arith.mulf %60, %63 : tensor<4x512xf32>
    %65 = arith.addi %7, %c1_i64 : i64
    %66 = arith.addi %14, %c16_i64 : i64
    %67 = arith.minsi %4, %66 : i64
    %68 = arith.minsi %65, %67 : i64
    %69 = tt.splat %arg6 : f32 -> tensor<4xf32>
    %70 = arith.muli %7, %c1024_i64 : i64
    %71 = arith.addi %16, %70 : i64
    %72 = tt.addptr %arg4, %71 : !tt.ptr<bf16>, i64
    %73 = arith.muli %23, %cst_2 : tensor<4xi64>
    %74 = tt.splat %72 : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %75 = arith.muli %7, %c128_i64 : i64
    %76 = arith.addi %17, %75 : i64
    %77 = tt.addptr %arg5, %76 : !tt.ptr<f32>, i64
    %78 = arith.muli %23, %cst_1 : tensor<4xi64>
    %79 = tt.splat %77 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %80 = arith.subi %c0_i64, %14 : i64
    scf.for %arg9 = %14 to %68 step %c1_i64  : i64 {
      %81 = arith.muli %arg9, %c4096_i64 : i64
      %82 = arith.addi %15, %81 : i64
      %83 = tt.addptr %arg1, %82 : !tt.ptr<bf16>, i64
      %84 = tt.splat %83 : !tt.ptr<bf16> -> tensor<4x1x!tt.ptr<bf16>>
      %85 = tt.addptr %84, %30 : tensor<4x1x!tt.ptr<bf16>>, tensor<4x1xi64>
      %86 = tt.broadcast %85 : tensor<4x1x!tt.ptr<bf16>> -> tensor<4x512x!tt.ptr<bf16>>
      %87 = tt.addptr %86, %35 : tensor<4x512x!tt.ptr<bf16>>, tensor<4x512xi32>
      %88 = tt.addptr %arg2, %82 : !tt.ptr<f32>, i64
      %89 = tt.splat %88 : !tt.ptr<f32> -> tensor<4x1x!tt.ptr<f32>>
      %90 = tt.addptr %89, %30 : tensor<4x1x!tt.ptr<f32>>, tensor<4x1xi64>
      %91 = tt.broadcast %90 : tensor<4x1x!tt.ptr<f32>> -> tensor<4x512x!tt.ptr<f32>>
      %92 = tt.addptr %91, %35 : tensor<4x512x!tt.ptr<f32>>, tensor<4x512xi32>
      %93 = tt.load %87, %56, %cst : tensor<4x512x!tt.ptr<bf16>>
      %94 = arith.extf %93 : tensor<4x512xbf16> to tensor<4x512xf32>
      %95 = tt.load %92, %56, %cst_4 : tensor<4x512x!tt.ptr<f32>>
      %96 = arith.subf %61, %95 : tensor<4x512xf32>
      %97 = math.exp2 %96 : tensor<4x512xf32>
      %98 = arith.mulf %94, %97 : tensor<4x512xf32>
      %99 = arith.select %55, %98, %cst_4 : tensor<4x512xi1>, tensor<4x512xf32>
      %100 = arith.mulf %58, %99 : tensor<4x512xf32>
      %101 = "tt.reduce"(%100) <{axis = 1 : i32}> ({
      ^bb0(%arg10: f32, %arg11: f32):
        %118 = arith.addf %arg10, %arg11 : f32
        tt.reduce.return %118 : f32
      }) : (tensor<4x512xf32>) -> tensor<4xf32>
      %102 = arith.mulf %101, %69 : tensor<4xf32>
      %103 = arith.mulf %64, %99 : tensor<4x512xf32>
      %104 = "tt.reduce"(%103) <{axis = 1 : i32}> ({
      ^bb0(%arg10: f32, %arg11: f32):
        %118 = arith.addf %arg10, %arg11 : f32
        tt.reduce.return %118 : f32
      }) : (tensor<4x512xf32>) -> tensor<4xf32>
      %105 = arith.cmpi slt, %arg9, %7 : i64
      %106 = arith.select %105, %cst_3, %cst_5 : f32
      %107 = tt.splat %106 : f32 -> tensor<4xf32>
      %108 = arith.mulf %104, %107 : tensor<4xf32>
      %109 = arith.remsi %arg9, %c128_i64 : i64
      %110 = tt.splat %109 : i64 -> tensor<4xi64>
      %111 = arith.addi %73, %110 : tensor<4xi64>
      %112 = tt.addptr %74, %111 : tensor<4x!tt.ptr<bf16>>, tensor<4xi64>
      %113 = arith.truncf %102 : tensor<4xf32> to tensor<4xbf16>
      tt.store %112, %113, %24 : tensor<4x!tt.ptr<bf16>>
      %114 = arith.addi %arg9, %80 : i64
      %115 = tt.splat %114 : i64 -> tensor<4xi64>
      %116 = arith.addi %78, %115 : tensor<4xi64>
      %117 = tt.addptr %79, %116 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
      tt.store %117, %108, %24 : tensor<4x!tt.ptr<f32>>
    }
    tt.return
  }
}
