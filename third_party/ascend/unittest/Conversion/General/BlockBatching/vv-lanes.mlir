// RUN: split-file %s %t
// RUN: %PYTHON %S/Inputs/rewrite.py %t/lanes.mlir --factor 3 --axis -1 --layout semantic_only | FileCheck %s
// RUN: %PYTHON %S/Inputs/rewrite.py %t/tile.mlir --factor 4 --axis -1 | FileCheck %s --check-prefix=DECLINE
// RUN: %PYTHON %S/Inputs/rewrite.py %t/tile.mlir --factor 64 --axis -1 > %t/grouped.mlir
// RUN: FileCheck %s --check-prefix=TILE --implicit-check-not=cf.cond_br < %t/grouped.mlir
// RUN: triton-opt --canonicalize --cse --triton-to-linalg=global-kernel=false --canonicalize %t/grouped.mlir | \
// RUN:   FileCheck %s --check-prefix=LAYOUT --implicit-check-not=ta.batch_tiles
// RUN: sed 's/, ta.batch_tiles = 56 : i32//' %t/grouped.mlir | \
// RUN:   triton-opt --canonicalize --cse --triton-to-linalg=global-kernel=false --canonicalize | \
// RUN:   FileCheck %s --check-prefix=UNMARKED --implicit-check-not=linalg.transpose --implicit-check-not=scf.for
// RUN: sed '/%r5 = /,/%v6 = /d; s/%v6/%v5/' %t/tile.mlir > %t/odd.mlir
// RUN: %PYTHON %S/Inputs/rewrite.py %t/odd.mlir --factor 64 --axis -1 | \
// RUN:   triton-opt --canonicalize --cse --triton-to-linalg=global-kernel=false --canonicalize | \
// RUN:   FileCheck %s --check-prefix=ODD --implicit-check-not=scf.for
// RUN: sed '/%r5 = /,/tt.reduce.return/s/arith.addf/arith.maximumf/' %t/tile.mlir > %t/different.mlir
// RUN: %PYTHON %S/Inputs/rewrite.py %t/different.mlir --factor 64 --axis -1 | \
// RUN:   triton-opt --canonicalize --cse --triton-to-linalg=global-kernel=false --canonicalize | \
// RUN:   FileCheck %s --check-prefix=DIFFERENT --implicit-check-not=scf.for

// CHECK: compile_status: REWRITTEN
// CHECK: selected_axis: 2
// CHECK: hacc.block_mapping_owner = "block_batching"
// CHECK: tt.func public @arbitrary_name
// CHECK-SAME: %__hacc_original_grid_x: i32
// CHECK-SAME: %__hacc_original_grid_y: i32
// CHECK-SAME: %__hacc_original_grid_z: i32
// CHECK: tensor<3x4xf32>
// CHECK-NOT: tt.get_num_programs
// CHECK: tt.return

//--- lanes.mlir
module {
  tt.func public @arbitrary_name(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %n: i32) {
    %p = tt.get_program_id z : i32
    %g = tt.get_num_programs z : i32
    %gf = arith.sitofp %g : i32 to f32
    %gv = tt.splat %gf : f32 -> tensor<4xf32>
    %b = arith.constant 4 : i32
    %base = arith.muli %p, %b : i32
    %range = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %basev = tt.splat %base : i32 -> tensor<4xi32>
    %idx = arith.addi %basev, %range : tensor<4xi32>
    %nv = tt.splat %n : i32 -> tensor<4xi32>
    %mask = arith.cmpi slt, %idx, %nv : tensor<4xi32>
    %xp = tt.splat %x : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %yp = tt.splat %y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xa = tt.addptr %xp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %ya = tt.addptr %yp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %zero = arith.constant dense<0.0> : tensor<4xf32>
    %v = tt.load %xa, %mask, %zero : tensor<4x!tt.ptr<f32>>
    %result = arith.addf %v, %gv : tensor<4xf32>
    tt.store %ya, %result, %mask : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}

// Each program normalizes one tile. Only the full vector may drop the tail.
// DECLINE: compile_status: REJECTED
// DECLINE: reason: MULTI_BLOCK_ENTRY_BODY
// DECLINE: unchanged: true
// TILE: compile_status: REWRITTEN
// TILE: selected_axis: 0
// TILE: ta.batch_tiles = 56 : i32
// TILE: tt.load {{.*}}tensor<64x8x8x!tt.ptr<f32>>
// TILE: "tt.reduce"{{.*}}axis = 2
// TILE: "tt.reduce"{{.*}}axis = 1
// TILE: tt.store {{.*}}tensor<64x8x8x!tt.ptr<f32>>

// Guard the 56 groups once. Keep the lane dimension out of both reductions.
// LAYOUT-DAG: %[[TWO:.*]] = arith.constant 2 : index
// LAYOUT-DAG: %[[GROUPS:.*]] = arith.constant 56 : i32
// LAYOUT: %[[DONE:.*]] = arith.cmpi sge, {{.*}}, %[[GROUPS]] : i32
// LAYOUT: scf.if %[[DONE]]
// LAYOUT: } else {
// LAYOUT: linalg.transpose {{.*}}tensor<64x72xf32>{{.*}}permutation = [1, 0]
// LAYOUT: tensor.extract_slice {{.*}}[65, 64]
// LAYOUT: linalg.reduce {{.*}}tensor<8x8x64xf32>{{.*}}dimensions = [1]
// LAYOUT: linalg.reduce {{.*}}dimensions = [0]
// LAYOUT: %[[RESULT:.*]] = scf.for {{.*}} to %[[TWO]] step {{.*}} iter_args({{.*}}) -> (tensor<8x8x64xf32>)
// LAYOUT: linalg.reduce {{.*}}dimensions = [1]
// LAYOUT: linalg.reduce {{.*}}dimensions = [0]
// LAYOUT: scf.yield {{.*}} : tensor<8x8x64xf32>
// LAYOUT: tensor.collapse_shape %[[RESULT]]
// LAYOUT: tensor.insert_slice {{.*}}into tensor<65x72xf32>
// LAYOUT: linalg.transpose {{.*}}tensor<64x72xf32>{{.*}}permutation = [1, 0]
// LAYOUT: bufferization.materialize_in_destination {{.*}}tensor<64x8x8xf32>

// Without the marker even an identical 64-lane shape keeps its original axes.
// UNMARKED: linalg.reduce {{.*}}tensor<64x8x8xf32>{{.*}}dimensions = [2]
// UNMARKED: linalg.reduce {{.*}}dimensions = [1]
// UNMARKED: bufferization.materialize_in_destination

// Five reductions can still be transposed, but cannot form repeated pairs.
// ODD: linalg.transpose
// ODD-COUNT-5: arith.divf
// ODD-NOT: arith.divf
// ODD: bufferization.materialize_in_destination

// A different final combiner must prevent folding the two remaining rounds.
// DIFFERENT: linalg.transpose
// DIFFERENT-COUNT-5: arith.divf
// DIFFERENT: arith.maximumf
// DIFFERENT: arith.divf
// DIFFERENT: bufferization.materialize_in_destination

//--- tile.mlir
module attributes {ta.enable_program_layouts = true, hacc.block_batching_grid = [3584, 1, 1]} {
  tt.func public @normalize(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
    %pid = tt.get_program_id x : i32
    %n = arith.constant 3584 : i32
    %done = arith.cmpi sge, %pid, %n : i32
    cf.cond_br %done, ^exit, ^body
  ^exit:
    tt.return
  ^body:
    %stride = arith.constant 64 : i32
    %offset = arith.muli %pid, %stride : i32
    %src = tt.addptr %x, %offset : !tt.ptr<f32>, i32
    %dst = tt.addptr %y, %offset : !tt.ptr<f32>, i32
    %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %width = arith.constant dense<8> : tensor<8xi32>
    %base = arith.muli %range, %width : tensor<8xi32>
    %rows = tt.expand_dims %base {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %cols = tt.expand_dims %range {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %i = tt.broadcast %rows : tensor<8x1xi32> -> tensor<8x8xi32>
    %j = tt.broadcast %cols : tensor<1x8xi32> -> tensor<8x8xi32>
    %idx = arith.addi %i, %j : tensor<8x8xi32>
    %xp = tt.splat %src : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
    %yp = tt.splat %dst : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
    %xa = tt.addptr %xp, %idx : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi32>
    %ya = tt.addptr %yp, %idx : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi32>
    %v0 = tt.load %xa : tensor<8x8x!tt.ptr<f32>>
    %r0 = "tt.reduce"(%v0) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
    }) : (tensor<8x8xf32>) -> tensor<8xf32>
    %e0 = tt.expand_dims %r0 {axis = 1 : i32} : tensor<8xf32> -> tensor<8x1xf32>
    %b0 = tt.broadcast %e0 : tensor<8x1xf32> -> tensor<8x8xf32>
    %v1 = arith.divf %v0, %b0 : tensor<8x8xf32>
    %r1 = "tt.reduce"(%v1) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
    }) : (tensor<8x8xf32>) -> tensor<8xf32>
    %e1 = tt.expand_dims %r1 {axis = 0 : i32} : tensor<8xf32> -> tensor<1x8xf32>
    %b1 = tt.broadcast %e1 : tensor<1x8xf32> -> tensor<8x8xf32>
    %v2 = arith.divf %v1, %b1 : tensor<8x8xf32>
    %r2 = "tt.reduce"(%v2) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
    }) : (tensor<8x8xf32>) -> tensor<8xf32>
    %e2 = tt.expand_dims %r2 {axis = 1 : i32} : tensor<8xf32> -> tensor<8x1xf32>
    %b2 = tt.broadcast %e2 : tensor<8x1xf32> -> tensor<8x8xf32>
    %v3 = arith.divf %v2, %b2 : tensor<8x8xf32>
    %r3 = "tt.reduce"(%v3) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
    }) : (tensor<8x8xf32>) -> tensor<8xf32>
    %e3 = tt.expand_dims %r3 {axis = 0 : i32} : tensor<8xf32> -> tensor<1x8xf32>
    %b3 = tt.broadcast %e3 : tensor<1x8xf32> -> tensor<8x8xf32>
    %v4 = arith.divf %v3, %b3 : tensor<8x8xf32>
    %r4 = "tt.reduce"(%v4) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
    }) : (tensor<8x8xf32>) -> tensor<8xf32>
    %e4 = tt.expand_dims %r4 {axis = 1 : i32} : tensor<8xf32> -> tensor<8x1xf32>
    %b4 = tt.broadcast %e4 : tensor<8x1xf32> -> tensor<8x8xf32>
    %v5 = arith.divf %v4, %b4 : tensor<8x8xf32>
    %r5 = "tt.reduce"(%v5) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
    }) : (tensor<8x8xf32>) -> tensor<8xf32>
    %e5 = tt.expand_dims %r5 {axis = 0 : i32} : tensor<8xf32> -> tensor<1x8xf32>
    %b5 = tt.broadcast %e5 : tensor<1x8xf32> -> tensor<8x8xf32>
    %v6 = arith.divf %v5, %b5 : tensor<8x8xf32>
    tt.store %ya, %v6 : tensor<8x8x!tt.ptr<f32>>
    tt.return
  }
}
