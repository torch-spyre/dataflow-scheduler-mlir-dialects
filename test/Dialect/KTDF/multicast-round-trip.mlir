// RUN: dataflow-scheduler-dialects-opt -allow-unregistered-dialect --split-input-file %s | dataflow-scheduler-dialects-opt -allow-unregistered-dialect --split-input-file | FileCheck %s
// RUN: dataflow-scheduler-dialects-opt -allow-unregistered-dialect --split-input-file --cse %s | FileCheck %s --check-prefix=CSE

// Compute-tile groups, inside a function with a grid and without one.

// CHECK-LABEL: func.func @tile_groups()
// CHECK-NEXT:    %[[G0:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0, 0], [0, 1], [3, 7]]> : !ktdf.compute_tile_group
// CHECK-NEXT:    %[[G1:.*]] = ktdf.construct_compute_tile_group<{{\[}}[2, 5]]> : !ktdf.compute_tile_group
// CHECK-NEXT:    "test.use"(%[[G0]], %[[G1]]) : (!ktdf.compute_tile_group, !ktdf.compute_tile_group) -> ()
func.func @tile_groups() attributes {grid = [4, 8]} {
  %g0 = ktdf.construct_compute_tile_group<[[0, 0], [0, 1], [3, 7]]> : !ktdf.compute_tile_group
  %g1 = ktdf.construct_compute_tile_group<[[2, 5]]> : !ktdf.compute_tile_group
  "test.use"(%g0, %g1) : (!ktdf.compute_tile_group, !ktdf.compute_tile_group) -> ()
  return
}

// CHECK-LABEL: func.func @tile_groups_no_grid()
// CHECK-NEXT:    ktdf.construct_compute_tile_group<{{\[}}[0], [100]]> : !ktdf.compute_tile_group
func.func @tile_groups_no_grid() {
  %g = ktdf.construct_compute_tile_group<[[0], [100]]> : !ktdf.compute_tile_group
  "test.use"(%g) : (!ktdf.compute_tile_group) -> ()
  return
}

// -----

// Multicast groups: memory-to-core (no producer), core-to-core (single-tile
// producer), and a legal 1-consumer group.

// CHECK-LABEL: func.func @multicast_groups()
// CHECK:         %[[CT:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0], [1], [2], [3]]>
// CHECK:         %[[P:.*]] = ktdf.construct_compute_tile_group<{{\[}}[4]]>
// CHECK:         %[[ONE:.*]] = ktdf.construct_compute_tile_group<{{\[}}[5]]>
// CHECK:         %{{.*}} = ktdf.construct_multicast_group<consumers = %[[CT]]> : !ktdf.multicast_group
// CHECK:         %{{.*}} = ktdf.construct_multicast_group<producer = %[[P]], consumers = %[[CT]]> : !ktdf.multicast_group
// CHECK:         %{{.*}} = ktdf.construct_multicast_group<consumers = %[[ONE]]> : !ktdf.multicast_group
func.func @multicast_groups() attributes {grid = [8]} {
  %ct = ktdf.construct_compute_tile_group<[[0], [1], [2], [3]]> : !ktdf.compute_tile_group
  %p = ktdf.construct_compute_tile_group<[[4]]> : !ktdf.compute_tile_group
  %one = ktdf.construct_compute_tile_group<[[5]]> : !ktdf.compute_tile_group
  %mem2core = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
  %core2core = ktdf.construct_multicast_group<producer = %p, consumers = %ct> : !ktdf.multicast_group
  %single = ktdf.construct_multicast_group<consumers = %one> : !ktdf.multicast_group
  "test.use"(%mem2core, %core2core, %single) : (!ktdf.multicast_group, !ktdf.multicast_group, !ktdf.multicast_group) -> ()
  return
}

// Tile groups produced by an arbitrary op are accepted (nothing to check).

// CHECK-LABEL: func.func @opaque_operands(
// CHECK:         ktdf.construct_multicast_group<producer = %{{.*}}, consumers = %{{.*}}>
func.func @opaque_operands(%p: !ktdf.compute_tile_group, %ct: !ktdf.compute_tile_group) {
  %mc = ktdf.construct_multicast_group<producer = %p, consumers = %ct> : !ktdf.multicast_group
  "test.use"(%mc) : (!ktdf.multicast_group) -> ()
  return
}

// -----

// data_transfer with 0, 1, and 4 multicast groups.

// CHECK-LABEL: func.func @data_transfer_multicast(
// CHECK:         ktdf.data_transfer from %{{.*}}[%{{.*}}, %{{.*}}] size [1, 64] to %{{.*}}[%{{.*}}] size [64] : memref<4x64xf16, "DDR">, memref<64xf16, "L1">
// CHECK:         ktdf.data_transfer from %{{.*}}[%{{.*}}, %{{.*}}] size [1, 64] to %{{.*}}[%{{.*}}] size [64] multicast_info = [%[[MC0:.*]]] : memref<4x64xf16, "DDR">, memref<64xf16, "L1">
// CHECK:         ktdf.data_transfer from %{{.*}}[%{{.*}}, %{{.*}}] size [1, 64] to %{{.*}}[%{{.*}}] size [64] multicast_info = [%[[MC0]], %{{.*}}, %{{.*}}, %{{.*}}] : memref<4x64xf16, "DDR">, memref<64xf16, "L1">
func.func @data_transfer_multicast(%i: index) attributes {grid = [4, 8]} {
  %c0 = arith.constant 0 : index
  %A = memref.alloc() : memref<4x64xf16, "DDR">
  %l1 = memref.alloc() : memref<64xf16, "L1">
  %ct0 = ktdf.construct_compute_tile_group<[[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7]]> : !ktdf.compute_tile_group
  %ct1 = ktdf.construct_compute_tile_group<[[1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6], [1, 7]]> : !ktdf.compute_tile_group
  %ct2 = ktdf.construct_compute_tile_group<[[2, 0], [2, 1], [2, 2], [2, 3], [2, 4], [2, 5], [2, 6], [2, 7]]> : !ktdf.compute_tile_group
  %ct3 = ktdf.construct_compute_tile_group<[[3, 0], [3, 1], [3, 2], [3, 3], [3, 4], [3, 5], [3, 6], [3, 7]]> : !ktdf.compute_tile_group
  %mc0 = ktdf.construct_multicast_group<consumers = %ct0> : !ktdf.multicast_group
  %mc1 = ktdf.construct_multicast_group<consumers = %ct1> : !ktdf.multicast_group
  %mc2 = ktdf.construct_multicast_group<consumers = %ct2> : !ktdf.multicast_group
  %mc3 = ktdf.construct_multicast_group<consumers = %ct3> : !ktdf.multicast_group
  ktdf.data_transfer from %A[%i, %c0] size [1, 64] to %l1[%c0] size [64]
    : memref<4x64xf16, "DDR">, memref<64xf16, "L1">
  ktdf.data_transfer from %A[%i, %c0] size [1, 64] to %l1[%c0] size [64]
    multicast_info = [%mc0]
    : memref<4x64xf16, "DDR">, memref<64xf16, "L1">
  ktdf.data_transfer from %A[%i, %c0] size [1, 64] to %l1[%c0] size [64]
    multicast_info = [%mc0, %mc1, %mc2, %mc3]
    : memref<4x64xf16, "DDR">, memref<64xf16, "L1">
  return
}

// -----

// Both construct ops are Pure: identical groups CSE into one value.

// CSE-LABEL: func.func @cse_identical_groups()
// CSE-NEXT:    %[[CT:.*]] = ktdf.construct_compute_tile_group<{{\[}}[0], [1]]>
// CSE-NEXT:    %[[MC:.*]] = ktdf.construct_multicast_group<consumers = %[[CT]]>
// CSE-NEXT:    "test.use"(%[[MC]], %[[MC]])
func.func @cse_identical_groups() {
  %ct0 = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
  %ct1 = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
  %mc0 = ktdf.construct_multicast_group<consumers = %ct0> : !ktdf.multicast_group
  %mc1 = ktdf.construct_multicast_group<consumers = %ct1> : !ktdf.multicast_group
  "test.use"(%mc0, %mc1) : (!ktdf.multicast_group, !ktdf.multicast_group) -> ()
  return
}
