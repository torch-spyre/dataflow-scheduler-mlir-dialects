// RUN: dataflow-scheduler-dialects-opt -allow-unregistered-dialect --split-input-file --verify-diagnostics %s

func.func @empty_tile_group() {
  // expected-error@+1 {{expects at least one compute tile}}
  %g = ktdf.construct_compute_tile_group<[]> : !ktdf.compute_tile_group
  return
}

// -----

func.func @rank_zero_tile_group() {
  // expected-error@+1 {{expects compute-tile points of rank at least 1}}
  %g = ktdf.construct_compute_tile_group<[[]]> : !ktdf.compute_tile_group
  return
}

// -----

func.func @mixed_rank_tile_group() {
  // expected-error@+1 {{expects all compute-tile points to have rank 2; point #1 has rank 1}}
  %g = ktdf.construct_compute_tile_group<[[0, 0], [1]]> : !ktdf.compute_tile_group
  return
}

// -----

func.func @duplicate_tile() {
  // expected-error@+1 {{has duplicate compute-tile point #2}}
  %g = ktdf.construct_compute_tile_group<[[0, 0], [0, 1], [0, 0]]> : !ktdf.compute_tile_group
  return
}

// -----

func.func @out_of_grid() attributes {grid = [4, 8]} {
  // expected-error@+1 {{compute-tile point #1 is outside the grid: coordinate 8 of dimension 1 is not in [0, 8)}}
  %g = ktdf.construct_compute_tile_group<[[0, 0], [0, 8]]> : !ktdf.compute_tile_group
  return
}

// -----

func.func @negative_coordinate() attributes {grid = [4, 8]} {
  // expected-error@+1 {{compute-tile point #0 is outside the grid: coordinate -1 of dimension 0 is not in [0, 4)}}
  %g = ktdf.construct_compute_tile_group<[[-1, 0]]> : !ktdf.compute_tile_group
  return
}

// -----

func.func @grid_rank_mismatch() attributes {grid = [4, 8]} {
  // expected-error@+1 {{compute-tile point #0 has rank 1, but the grid has rank 2}}
  %g = ktdf.construct_compute_tile_group<[[0]]> : !ktdf.compute_tile_group
  return
}

// -----

func.func @producer_two_tiles() {
  %p = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
  %ct = ktdf.construct_compute_tile_group<[[2], [3]]> : !ktdf.compute_tile_group
  // expected-error@+1 {{expects a producer of exactly one compute tile; got 2}}
  %mc = ktdf.construct_multicast_group<producer = %p, consumers = %ct> : !ktdf.multicast_group
  return
}

// -----

func.func @producer_in_consumers() {
  %p = ktdf.construct_compute_tile_group<[[2]]> : !ktdf.compute_tile_group
  %ct = ktdf.construct_compute_tile_group<[[2], [3]]> : !ktdf.compute_tile_group
  // expected-error@+1 {{expects the producer not to be one of the consumers}}
  %mc = ktdf.construct_multicast_group<producer = %p, consumers = %ct> : !ktdf.multicast_group
  return
}

// -----

func.func @producer_rank_mismatch() {
  %p = ktdf.construct_compute_tile_group<[[0, 0]]> : !ktdf.compute_tile_group
  %ct = ktdf.construct_compute_tile_group<[[2], [3]]> : !ktdf.compute_tile_group
  // expected-error@+1 {{expects the producer to have the consumers' rank (1); got 2}}
  %mc = ktdf.construct_multicast_group<producer = %p, consumers = %ct> : !ktdf.multicast_group
  return
}

// -----

func.func @multicast_on_fifo_source() {
  %c0 = arith.constant 0 : index
  %ct = ktdf.construct_compute_tile_group<[[0], [1]]> : !ktdf.compute_tile_group
  %mc = ktdf.construct_multicast_group<consumers = %ct> : !ktdf.multicast_group
  %fifo = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>
  %l1 = memref.alloc() : memref<64xf16, "L1">
  // expected-error@+1 {{multicast_info requires a memref source}}
  ktdf.data_transfer from %fifo to %l1[%c0] size [64] multicast_info = [%mc]
    : !ktdf.fifo.slot<"L1LU" -> "SFU", 64xf16>, memref<64xf16, "L1">
  return
}

// -----

// expected-note@+1 {{prior use here}}
func.func @multicast_info_wrong_type(%t: !ktdf.token) {
  %c0 = arith.constant 0 : index
  %A = memref.alloc() : memref<64xf16, "DDR">
  %l1 = memref.alloc() : memref<64xf16, "L1">
  // expected-error@+1 {{use of value '%t' expects different type than prior uses}}
  ktdf.data_transfer from %A[%c0] size [64] to %l1[%c0] size [64] multicast_info = [%t]
    : memref<64xf16, "DDR">, memref<64xf16, "L1">
  return
}
