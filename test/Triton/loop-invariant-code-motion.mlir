// RUN: triton-opt --split-input-file %s -triton-licm | FileCheck %s
// RUN: triton-opt --split-input-file %s -triton-licm="enable-memory-contracts=false" | FileCheck %s --check-prefix=NO-CONTRACT
// RUN: triton-opt --split-input-file %s -triton-licm="enable-drf-licm=true enable-memory-contracts=false" | FileCheck %s --check-prefix=DRF
// RUN: triton-opt --split-input-file %s -triton-promote-private-state | FileCheck %s --check-prefix=PROMOTE
// RUN: triton-opt --split-input-file %s --triton-forward-private-tiles | FileCheck %s --check-prefix=TILES
// RUN: triton-opt --split-input-file %s --triton-forward-private-tiles="grid-x=2 intervals=false" | FileCheck %s --check-prefix=SHORT
// RUN: triton-opt --split-input-file %s --triton-forward-private-tiles="grid-x=3 erase-stores=false" | FileCheck %s --check-prefix=DENSE-GRID
// RUN: triton-opt --split-input-file %s -triton-prefetch-replicated | FileCheck %s --check-prefix=PREFETCH
// RUN: triton-opt --split-input-file %s -triton-prefetch-replicated=max-registers=1 | FileCheck %s --check-prefix=BUDGET
// RUN: triton-opt --split-input-file %s -triton-prefetch-replicated=shared-body | FileCheck %s --check-prefix=SHARED
// RUN: env TRITON_OPTIMIZATION_DIAGNOSTICS=1 triton-opt --split-input-file %s -triton-licm -o /dev/null 2>&1 | FileCheck %s --check-prefix=DECISION
// RUN: env TRITON_OPTIMIZATION_DIAGNOSTICS=0 triton-opt --split-input-file %s -triton-licm -o /dev/null 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET

// QUIET-NOT: TRITON_OPT
// DECISION-DAG: TRITON_OPT licm_load accepted hoisted tt.load
// DECISION-DAG: TRITON_OPT licm_load rejected loop_local_pointer tt.load
// DECISION-DAG: TRITON_OPT licm_load rejected unproven_memory_stability tt.load
// DECISION-DAG: TRITON_OPT licm_load rejected volatile tt.load

tt.func @hoist_load_without_mask(%arg0: tensor<1024x!tt.ptr<f32>>, %arg1: tensor<1024xi32>, %arg2: tensor<1024xi32>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  // Check if the load is hoisted
  // CHECK-LABEL: hoist_load_without_mask
  // NO-CONTRACT-LABEL: hoist_load_without_mask
  // NO-CONTRACT: tt.load
  // NO-CONTRACT: scf.for
  // NO-CONTRACT-NOT: tt.load
  // NO-CONTRACT: tt.return
  // CHECK: %[[TRIP_COUNT_CMP:.*]] = arith.cmpi slt, %[[LB:.*]], %[[UB:.*]]
  // CHECK: %[[SPLAT:.*]] = tt.splat %[[TRIP_COUNT_CMP]]
  // CHECK: %[[LOAD:.*]] = tt.load %[[_:.*]], %[[SPLAT]]
  // CHECK: arith.addf %[[LOAD]], %[[LOAD]]
  // CHECK: scf.for
  // CHECK-NOT: tt.load
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    %2 = tt.load %arg0 : tensor<1024x!tt.ptr<f32>>
    %3 = arith.addf %2, %2 : tensor<1024xf32>
    %4 = arith.addf %arg6, %3 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

tt.func @hoist_two_loads_without_mask(%arg0: tensor<1024x!tt.ptr<f32>>, %arg1: tensor<1024xi32>, %arg2: tensor<1024xi32>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>, %arg6: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  // CHECK-LABEL: hoist_two_loads_without_mask
  // CHECK: %[[TRIP_COUNT_CMP_1:.*]] = arith.cmpi slt, %[[LB:.*]], %[[UB:.*]]
  // CHECK: %[[SPLAT_1:.*]] = tt.splat %[[TRIP_COUNT_CMP_1]]
  // CHECK: %[[LOAD_1:.*]] = tt.load %[[_:.*]], %[[SPLAT_1]]
  // CHECK: %[[TRIP_COUNT_CMP_2:.*]] = arith.cmpi slt, %[[LB]], %[[UB]]
  // CHECK: %[[SPLAT_2:.*]] = tt.splat %[[TRIP_COUNT_CMP_2]]
  // CHECK: %[[LOAD_2:.*]] = tt.load %[[_:.*]], %[[SPLAT_2]]
  // CHECK: arith.addf %[[LOAD_1]], %[[LOAD_2]]
  // CHECK: scf.for
  // CHECK-NOT: tt.load
  %1 = scf.for %arg8 = %arg3 to %arg4 step %c1_i32 iter_args(%arg7 = %cst) -> (tensor<1024xf32>)  : i32 {
    %2 = tt.load %arg0 : tensor<1024x!tt.ptr<f32>>
    %3 = tt.load %arg6 : tensor<1024x!tt.ptr<f32>>
    %4 = arith.addf %2, %3 : tensor<1024xf32>
    %5 = arith.addf %arg7, %4 : tensor<1024xf32>
    scf.yield %5 : tensor<1024xf32>
  }
  tt.store %arg5, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

tt.func @hoist_load_with_mask(%arg0: tensor<1024x!tt.ptr<f32>>, %arg1: tensor<1024xi32>, %arg2: tensor<1024xi32>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  // Check if the load is hoisted
  // CHECK-LABEL: hoist_load_with_mask
  // CHECK: %[[MASK:.*]] = arith.cmpi
  // CHECK: %[[TRIP_COUNT_CMP:.*]] = arith.cmpi slt, %[[LB:.*]], %[[UB:.*]]
  // CHECK: %[[SPLAT:.*]] = tt.splat %[[TRIP_COUNT_CMP]]
  // CHECK: %[[AND:.*]] = arith.andi %[[SPLAT]], %[[MASK]]
  // CHECK: %[[LOAD:.*]] = tt.load %[[_:.*]], %[[AND]]
  // CHECK: arith.addf %[[LOAD]], %[[LOAD]]
  // CHECK: scf.for
  // CHECK-NOT: tt.load
  %0 = arith.cmpi slt, %arg1, %arg2 : tensor<1024xi32>
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    %2 = tt.load %arg0, %0 : tensor<1024x!tt.ptr<f32>>
    %3 = arith.addf %2, %2 : tensor<1024xf32>
    %4 = arith.addf %arg6, %3 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1, %0 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

tt.func @cannot_hoist_with_print_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %arg1: tensor<1024xi32>, %arg2: tensor<1024xi32>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  // CHECK-NOT: tt.load
  // CHECK: scf.for
  // CHECK: tt.load
  // CHECK: arith.addf
  // CHECK: arith.addf
  %0 = arith.cmpi slt, %arg1, %arg2 : tensor<1024xi32>
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    %2 = tt.load %arg0, %0 : tensor<1024x!tt.ptr<f32>>
    %3 = arith.addf %2, %2 : tensor<1024xf32>
    %4 = arith.addf %arg6, %3 : tensor<1024xf32>
    tt.print " x: " {hex = false, isSigned = array<i32: 0>} : %4 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1, %0 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

tt.func @cannot_hoist_with_assert_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %arg1: tensor<1024xi32>, %arg2: tensor<1024xi32>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  // CHECK-NOT: tt.load
  // CHECK: scf.for
  // CHECK: tt.load
  // CHECK: arith.addf
  // CHECK: arith.addf
  %0 = arith.cmpi slt, %arg1, %arg2 : tensor<1024xi32>
  %cmp = arith.cmpi sge, %arg4, %arg3 : i32
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    tt.assert %cmp, "cond must be true " : i1
    %2 = tt.load %arg0, %0 : tensor<1024x!tt.ptr<f32>>
    %3 = arith.addf %2, %2 : tensor<1024xf32>
    %4 = arith.addf %arg6, %3 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1, %0 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

tt.func @cannot_hoist_with_store_in_loop(%arg0: tensor<1024x!tt.ptr<f32>>, %arg1: tensor<1024xi32>, %arg2: tensor<1024xi32>, %arg3: i32, %arg4 : i32, %arg5: tensor<1024x!tt.ptr<f32>>, %tmp: tensor<1024x!tt.ptr<f32>>) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  %c1_i32 = arith.constant 1 : i32
  // CHECK-NOT: tt.load
  // CHECK: scf.for
  // CHECK: tt.load
  // CHECK: arith.addf
  // CHECK: arith.addf
  %0 = arith.cmpi slt, %arg1, %arg2 : tensor<1024xi32>
  %1 = scf.for %arg7 = %arg3 to %arg4 step %c1_i32 iter_args(%arg6 = %cst) -> (tensor<1024xf32>)  : i32 {
    %2 = tt.load %arg0, %0 : tensor<1024x!tt.ptr<f32>>
    %3 = arith.addf %2, %2 : tensor<1024xf32>
    %4 = arith.addf %arg6, %3 : tensor<1024xf32>
    tt.store %tmp, %4, %0 : tensor<1024x!tt.ptr<f32>>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %arg5, %1, %0 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

tt.func @hoist_cond_no_hoist_load_from_scf_while(%ptr: tensor<1024x!tt.ptr<f32>>, %arg1: i32, %arg2 : i32) {
  %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
  // CHECK-LABEL: hoist_cond_no_hoist_load_from_scf_while
  // CHECK: %[[CST42:.*]] = arith.constant 42
  // CHECK: %[[ADD:.*]] = arith.addi %[[_:.*]], %[[CST42]]
  // CHECK: %[[COND:.*]] = arith.cmpi slt, %[[ADD]], %[[_:.*]]
  // CHECK: scf.while
  // CHECK: do
  // CHECK: tt.load
  // CHECK: arith.addf
  // CHECK: scf.yield
  %1 = scf.while (%arg0 = %cst) : (tensor<1024xf32>) -> (tensor<1024xf32>) {
    %cst_42 = arith.constant 42 : i32
    %add_42 = arith.addi %arg1, %cst_42 : i32
    %2 = arith.cmpi slt, %add_42, %arg2 : i32
    scf.condition(%2) %arg0 : tensor<1024xf32>
  } do {
  ^bb0(%arg0: tensor<1024xf32>):
    %3 = tt.load %ptr : tensor<1024x!tt.ptr<f32>>
    %4 = arith.addf %3, %3 : tensor<1024xf32>
    scf.yield %4 : tensor<1024xf32>
  }
  tt.store %ptr, %1 : tensor<1024x!tt.ptr<f32>>
  tt.return
}

// -----

tt.func @do_not_hoist_from_for_with_licm_disabled(%lb: i32, %ub: i32, %step: i32, %a: i32, %b: i32) -> i32 {
  // CHECK-LABEL: do_not_hoist_from_for_with_licm_disabled
  // CHECK-NOT: arith.addi
  // CHECK: scf.for
  // CHECK: arith.addi
  %result = scf.for %i = %lb to %ub step %step iter_args(%value = %a) -> i32 : i32 {
    %sum = arith.addi %a, %b : i32
    scf.yield %sum : i32
  } {llvm.loop_annotation = #llvm.loop_annotation<licm = <disable = true>>}
  tt.return %result : i32
}

// -----

// The contract is about memory contents through all aliases, not just the
// absence of stores through %weights. The entry guard must survive hoisting.
// CHECK-LABEL: @immutable_with_output_store
// NO-CONTRACT-LABEL: @immutable_with_output_store
// NO-CONTRACT-NOT: tt.load
// NO-CONTRACT: scf.for
// NO-CONTRACT: tt.load
// NO-CONTRACT: tt.store
// CHECK: %[[ENTRY:.*]] = arith.cmpi slt
// CHECK: %[[GUARD:.*]] = arith.andi %[[ENTRY]], %{{.*}}
// CHECK: tt.load %{{.*}}, %[[GUARD]]
// CHECK: scf.for
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @immutable_with_output_store(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32, %mask: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights, %mask : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_zero_is_not_a_contract
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
tt.func @immutable_zero_is_not_a_contract(%weights: !tt.ptr<f32> {tt.experimental_immutable = 0 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_volatile_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load %{{.*}} {isVolatile = true}
tt.func @immutable_volatile_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights {isVolatile = true} : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_constant_entry_while
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: tt.load %{{.*}}, %[[TRUE]]
// CHECK: scf.while
// CHECK: do
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @immutable_constant_entry_while(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %end = scf.while (%i = %c0) : (i32) -> i32 {
    %cond = arith.cmpi slt, %i, %c8 : i32
    scf.condition(%cond) %i : i32
  } do {
  ^bb0(%i: i32):
    %value = tt.load %weights : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %value : !tt.ptr<f32>
    %next = arith.addi %i, %c1 : i32
    scf.yield %next : i32
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_unknown_entry_while
// CHECK-NOT: tt.load
// CHECK: scf.while
// CHECK: do
// CHECK: tt.load
tt.func @immutable_unknown_entry_while(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.while (%i = %c0) : (i32) -> i32 {
    %cond = arith.cmpi slt, %i, %n : i32
    scf.condition(%cond) %i : i32
  } do {
  ^bb0(%i: i32):
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
    %next = arith.addi %i, %c1 : i32
    scf.yield %next : i32
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_zero_trip_while
// CHECK: %[[FALSE:.*]] = arith.constant false
// CHECK: tt.load %{{.*}}, %[[FALSE]]
// CHECK: scf.while
// CHECK: do
// CHECK-NOT: tt.load
tt.func @immutable_zero_trip_while(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.while (%i = %c0) : (i32) -> i32 {
    %cond = arith.cmpi slt, %i, %c0 : i32
    scf.condition(%cond) %i : i32
  } do {
  ^bb0(%i: i32):
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
    %next = arith.addi %i, %c1 : i32
    scf.yield %next : i32
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_derived_tensor_pointer
// CHECK: tt.splat
// CHECK: tt.addptr
// CHECK: tt.load
// CHECK: scf.for
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @immutable_derived_tensor_pointer(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: tensor<32x!tt.ptr<f32>>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %offsets = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %base = tt.splat %weights : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %offsets : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %value = tt.load %ptrs : tensor<32x!tt.ptr<f32>>
    tt.store %out, %value : tensor<32x!tt.ptr<f32>>
  }
  tt.return
}

// -----

// A contract on values must not speculate an address ahead of a device assert.
// CHECK-LABEL: @immutable_assert_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.assert
// CHECK: tt.load
tt.func @immutable_assert_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32, %valid: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    tt.assert %valid, "address must be valid" : i1
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Unknown pointer provenance does not inherit the contract.
// CHECK-LABEL: @immutable_select_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
tt.func @immutable_select_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %other: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32, %choose: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %ptr = arith.select %choose, %weights, %other : !tt.ptr<f32>
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %ptr : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// The caller provides disjoint access footprints. The pass proves the input
// is not modified; the caller asserts neither initialization nor immutability.
// CHECK-LABEL: @alias_groups_derive_invariant
// NO-CONTRACT-LABEL: @alias_groups_derive_invariant
// NO-CONTRACT-NOT: tt.load
// NO-CONTRACT: scf.for
// NO-CONTRACT: tt.load
// NO-CONTRACT: tt.store
// CHECK: %[[ENTRY:.*]] = arith.cmpi slt
// CHECK: %[[GUARD:.*]] = arith.andi %[[ENTRY]], %{{.*}}
// CHECK: tt.load %{{.*}}, %[[GUARD]]
// CHECK: scf.for
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @alias_groups_derive_invariant(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32, %mask: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights, %mask : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Read-only inputs may alias each other; only overlapping writes prevent reuse.
// CHECK-LABEL: @alias_groups_readonly_aliases
// CHECK: tt.load
// CHECK: tt.load
// CHECK: scf.for
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @alias_groups_readonly_aliases(%a: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %b: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %x = tt.load %a : !tt.ptr<f32>
    %y = tt.load %b : !tt.ptr<f32>
    %sum = arith.addf %x, %y : f32
    tt.store %out, %sum : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @alias_groups_overlapping_write_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
tt.func @alias_groups_overlapping_write_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %alias: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %alias, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// An unannotated writer may overlap every annotated input region.
// CHECK-LABEL: @alias_groups_unknown_writer_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
tt.func @alias_groups_unknown_writer_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// A missing group on the read argument also supplies no disjointness fact.
// CHECK-LABEL: @alias_groups_unknown_reader_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
tt.func @alias_groups_unknown_reader_stays(%weights: !tt.ptr<f32>, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// The summary covers the function, including writes outside the candidate loop.
// CHECK-LABEL: @alias_groups_write_before_loop_stays
// CHECK: tt.store
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
tt.func @alias_groups_write_before_loop_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %zero = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  tt.store %weights, %zero : !tt.ptr<f32>
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// A negative group ID supplies no disjointness fact.
// CHECK-LABEL: @alias_groups_negative_id_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
tt.func @alias_groups_negative_id_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = -1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @alias_groups_unknown_origin_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
tt.func @alias_groups_unknown_origin_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out1: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %out2: !tt.ptr<f32> {tt.experimental_alias_group = 2 : i32}, %n: i32, %choose: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %out = arith.select %choose, %out1, %out2 : !tt.ptr<f32>
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

tt.func private @unknown_effect(!tt.ptr<f32>)

// CHECK-LABEL: @alias_groups_unknown_call_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.call
// CHECK: tt.load
tt.func @alias_groups_unknown_call_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    tt.call @unknown_effect(%out) : (!tt.ptr<f32>) -> ()
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// The new inference path preserves the same zero-trip guard as explicit facts.
// CHECK-LABEL: @alias_groups_zero_trip_while
// CHECK: %[[FALSE:.*]] = arith.constant false
// CHECK: tt.load %{{.*}}, %[[FALSE]]
// CHECK: scf.while
// CHECK: do
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @alias_groups_zero_trip_while(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.while (%i = %c0) : (i32) -> i32 {
    %cond = arith.cmpi slt, %i, %c0 : i32
    scf.condition(%cond) %i : i32
  } do {
  ^bb0(%i: i32):
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
    %next = arith.addi %i, %c1 : i32
    scf.yield %next : i32
  }
  tt.return
}

// -----

// CHECK-LABEL: @alias_groups_volatile_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load %{{.*}} {isVolatile = true}
tt.func @alias_groups_volatile_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights {isVolatile = true} : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Calls and publication/ordering effects are outside the bounded effect model.
// CHECK-LABEL: @alias_groups_atomic_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.atomic_rmw
// CHECK: tt.load
tt.func @alias_groups_atomic_stays(%weights: !tt.ptr<i32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<i32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    %old = tt.atomic_rmw add, relaxed, gpu, %out, %c1 : (!tt.ptr<i32>, i32) -> i32
    %value = tt.load %weights : !tt.ptr<i32>
    tt.store %out, %value : !tt.ptr<i32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @alias_groups_assert_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.assert
// CHECK: tt.load
tt.func @alias_groups_assert_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32, %valid: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    tt.assert %valid, "address must be valid" : i1
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// A constant outer condition alone cannot bypass a nonterminating before region.
// CHECK-LABEL: @alias_groups_nonterminating_before_stays
// CHECK-NOT: tt.load
// CHECK: scf.while
// CHECK: scf.while
// CHECK: tt.load
tt.func @alias_groups_nonterminating_before_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}) {
  %true = arith.constant true
  scf.while : () -> () {
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      scf.yield
    }
    scf.condition(%true)
  } do {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
    scf.yield
  }
  tt.return
}

// -----

// A positive for trip count does not make a load after a nested loop reachable.
// CHECK-LABEL: @alias_groups_nonterminating_for_prefix_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: scf.while
// CHECK: tt.load
tt.func @alias_groups_nonterminating_for_prefix_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  scf.for %i = %c0 to %n step %c1 : i32 {
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      scf.yield
    }
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// The same prefix restriction applies to the after-region of a while loop.
// CHECK-LABEL: @alias_groups_nonterminating_after_prefix_stays
// CHECK-NOT: tt.load
// CHECK: scf.while
// CHECK: scf.while
// CHECK: tt.load
tt.func @alias_groups_nonterminating_after_prefix_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}) {
  %true = arith.constant true
  scf.while : () -> () {
    scf.condition(%true)
  } do {
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      scf.yield
    }
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
    scf.yield
  }
  tt.return
}

// -----

// A disjoint parameter can hoist past advancing read/write streams. The stream
// load itself remains in the loop even though its allocation root is known.
// CHECK-LABEL: @alias_groups_pointer_streams
// CHECK: %[[ENTRY:.*]] = arith.cmpi slt
// CHECK: %[[WEIGHT:.*]] = tt.load %{{.*}}, %[[ENTRY]]
// CHECK: scf.for
// CHECK: %[[ELEMENT:.*]] = tt.load
// CHECK: arith.addf %[[ELEMENT]], %[[WEIGHT]]
// CHECK: tt.store
// CHECK: tt.addptr
// CHECK: scf.yield
tt.func @alias_groups_pointer_streams(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %input: !tt.ptr<f32> {tt.experimental_alias_group = 2 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %ends:2 = scf.for %i = %c0 to %n step %c1 iter_args(%r = %input, %w = %out) -> (!tt.ptr<f32>, !tt.ptr<f32>) : i32 {
    %element = tt.load %r : !tt.ptr<f32>
    %weight = tt.load %weights : !tt.ptr<f32>
    %value = arith.addf %element, %weight : f32
    tt.store %w, %value : !tt.ptr<f32>
    %rn = tt.addptr %r, %c1 : !tt.ptr<f32>, i32
    %wn = tt.addptr %w, %c1 : !tt.ptr<f32>, i32
    scf.yield %rn, %wn : !tt.ptr<f32>, !tt.ptr<f32>
  }
  tt.return
}

// -----

// Same-root proof does not override an actual alias with the written stream.
// CHECK-LABEL: @alias_groups_pointer_stream_alias_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
// CHECK: tt.store
tt.func @alias_groups_pointer_stream_alias_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.for %i = %c0 to %n step %c1 iter_args(%w = %out) -> (!tt.ptr<f32>) : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %w, %value : !tt.ptr<f32>
    %next = tt.addptr %w, %c1 : !tt.ptr<f32>, i32
    scf.yield %next : !tt.ptr<f32>
  }
  tt.return
}

// -----

// The initial pointer's disjointness is insufficient when a later iteration
// writes to a pointer derived from the parameter allocation.
// CHECK-LABEL: @alias_groups_pointer_root_change_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
// CHECK: tt.store
tt.func @alias_groups_pointer_root_change_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.for %i = %c0 to %n step %c1 iter_args(%w = %out) -> (!tt.ptr<f32>) : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %w, %value : !tt.ptr<f32>
    %changed = tt.addptr %weights, %c1 : !tt.ptr<f32>, i32
    scf.yield %changed : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Cross-carried pointers can exchange allocation roots. Do not confuse the
// presence of a recurrence with preservation of each individual root.
// CHECK-LABEL: @alias_groups_pointer_cross_carry_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
// CHECK: tt.store
tt.func @alias_groups_pointer_cross_carry_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %ends:2 = scf.for %i = %c0 to %n step %c1 iter_args(%w = %out, %other = %weights) -> (!tt.ptr<f32>, !tt.ptr<f32>) : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %w, %value : !tt.ptr<f32>
    scf.yield %other, %w : !tt.ptr<f32>, !tt.ptr<f32>
  }
  tt.return
}

// -----

// Conditional root changes remain unsupported, even if an initial pointer has
// a declared disjoint region.
// CHECK-LABEL: @alias_groups_pointer_select_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
// CHECK: tt.store
tt.func @alias_groups_pointer_select_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32, %cond: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.for %i = %c0 to %n step %c1 iter_args(%w = %out) -> (!tt.ptr<f32>) : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %w, %value : !tt.ptr<f32>
    %next = tt.addptr %w, %c1 : !tt.ptr<f32>, i32
    %selected = arith.select %cond, %next, %weights : !tt.ptr<f32>
    scf.yield %selected : !tt.ptr<f32>
  }
  tt.return
}

// -----

// A validated loop result keeps its root for subsequent memory-effect analysis.
// CHECK-LABEL: @alias_groups_pointer_result
// CHECK: scf.for
// CHECK: scf.yield
// CHECK: arith.cmpi slt
// CHECK: tt.load
// CHECK: scf.for
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @alias_groups_pointer_result(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.for %i = %c0 to %n step %c1 iter_args(%w = %out) -> (!tt.ptr<f32>) : i32 {
    %next = tt.addptr %w, %c1 : !tt.ptr<f32>, i32
    scf.yield %next : !tt.ptr<f32>
  }
  scf.for %j = %c0 to %n step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    %dst = tt.addptr %end, %j : !tt.ptr<f32>, i32
    tt.store %dst, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// A nested result may advance the outer pointer, provided each inner backedge
// derives only from its own carried pointer and its init derives from the outer.
// CHECK-LABEL: @alias_groups_nested_pointer_stream
// CHECK: tt.load
// CHECK: scf.for
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @alias_groups_nested_pointer_stream(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.for %i = %c0 to %n step %c1 iter_args(%outer = %out) -> (!tt.ptr<f32>) : i32 {
    %inner_end = scf.for %j = %c0 to %n step %c1 iter_args(%inner = %outer) -> (!tt.ptr<f32>) : i32 {
      %value = tt.load %weights : !tt.ptr<f32>
      tt.store %inner, %value : !tt.ptr<f32>
      %next = tt.addptr %inner, %c1 : !tt.ptr<f32>, i32
      scf.yield %next : !tt.ptr<f32>
    }
    scf.yield %inner_end : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Signed -1 < 1 would incorrectly enable a load on this unsigned zero-trip path.
// CHECK-LABEL: @alias_groups_unsigned_entry_guard
// CHECK: %[[ENTRY:.*]] = arith.cmpi ult
// CHECK: tt.load %{{.*}}, %[[ENTRY]]
// CHECK: scf.for unsigned
// CHECK-NOT: tt.load
// CHECK: tt.store
tt.func @alias_groups_unsigned_entry_guard(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}) {
  %cneg1 = arith.constant -1 : i32
  %c1 = arith.constant 1 : i32
  scf.for unsigned %i = %cneg1 to %c1 step %c1 : i32 {
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Initialized immutable global memory is independent of the CTA publication
// protocol. Keep both barriers and combine the original mask with loop entry.
// CHECK-LABEL: @immutable_cta_barrier_tensor_mask
// CHECK: %[[ENTRY:.*]] = arith.cmpi slt
// CHECK: %[[SPLAT:.*]] = tt.splat %[[ENTRY]]
// CHECK: %[[MASK:.*]] = arith.andi %[[SPLAT]], %{{.*}}
// CHECK: %[[LOAD:.*]] = tt.load %{{.*}}, %[[MASK]]
// CHECK: arith.addf %[[LOAD]], %[[LOAD]]
// CHECK: scf.for
// CHECK: ttg.barrier all
// CHECK-NOT: tt.load
// CHECK: tt.store
// CHECK: ttg.barrier all
// CHECK-NOT: tt.load
// CHECK: tt.return
tt.func @immutable_cta_barrier_tensor_mask(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: tensor<32x!tt.ptr<f32>>, %n: i32, %mask: tensor<32xi1>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %offset = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %base = tt.splat %weights : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
  %ptr = tt.addptr %base, %offset : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
  scf.for %i = %c0 to %n step %c1 : i32 {
    ttg.barrier all
    %value = tt.load %ptr, %mask : tensor<32x!tt.ptr<f32>>
    %twice = arith.addf %value, %value : tensor<32xf32>
    tt.store %out, %twice : tensor<32x!tt.ptr<f32>>
    ttg.barrier all
  }
  tt.return
}

// -----

// Even an immutable input must not be accessed on a zero-trip path.
// CHECK-LABEL: @immutable_cta_barrier_zero_trip_while
// CHECK: %[[FALSE:.*]] = arith.constant false
// CHECK: tt.load %{{.*}}, %[[FALSE]]
// CHECK: scf.while
// CHECK: do
// CHECK: ttg.barrier all
// CHECK-NOT: tt.load
// CHECK: tt.store
// CHECK: ttg.barrier all
tt.func @immutable_cta_barrier_zero_trip_while(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %end = scf.while (%i = %c0) : (i32) -> i32 {
    %cond = arith.cmpi slt, %i, %c0 : i32
    scf.condition(%cond) %i : i32
  } do {
  ^bb0(%i: i32):
    ttg.barrier all
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
    ttg.barrier all
    %next = arith.addi %i, %c1 : i32
    scf.yield %next : i32
  }
  tt.return
}

// -----

// Disjointness alone does not promise initialized-at-entry contents.
// CHECK-LABEL: @alias_only_cta_barrier_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: ttg.barrier all
// CHECK: tt.load
tt.func @alias_only_cta_barrier_stays(%weights: !tt.ptr<f32> {tt.experimental_alias_group = 0 : i32}, %out: !tt.ptr<f32> {tt.experimental_alias_group = 1 : i32}, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    ttg.barrier all
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @mutable_cta_barrier_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: ttg.barrier all
// CHECK: tt.load
tt.func @mutable_cta_barrier_stays(%weights: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    ttg.barrier all
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// The new exception is restricted to global pointer arguments.
// CHECK-LABEL: @immutable_nonglobal_pointer_barrier_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: ttg.barrier all
// CHECK: tt.load
tt.func @immutable_nonglobal_pointer_barrier_stays(%weights: !tt.ptr<f32, "constant"> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    ttg.barrier all
    %value = tt.load %weights : !tt.ptr<f32, "constant">
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_warp_barrier_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: ttg.barrier warp local
// CHECK: tt.load
tt.func @immutable_warp_barrier_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    ttg.barrier warp local
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_cta_barrier_volatile_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: ttg.barrier all
// CHECK: tt.load %{{.*}} {isVolatile = true}
tt.func @immutable_cta_barrier_volatile_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    ttg.barrier all
    %value = tt.load %weights {isVolatile = true} : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Async completion protocols remain outside the ordinary-effect model.
// CHECK-LABEL: @immutable_cta_barrier_async_wait_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: ttg.async_wait
// CHECK: ttg.barrier all
// CHECK: tt.load
tt.func @immutable_cta_barrier_async_wait_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    ttg.async_wait {num = 0 : i32}
    ttg.barrier all
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

tt.func private @barrier_unknown_effect(!tt.ptr<f32>)

// CHECK-LABEL: @immutable_cta_barrier_call_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.call
// CHECK: ttg.barrier all
// CHECK: tt.load
tt.func @immutable_cta_barrier_call_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    tt.call @barrier_unknown_effect(%out) : (!tt.ptr<f32>) -> ()
    ttg.barrier all
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// CHECK-LABEL: @immutable_cta_barrier_assert_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.assert
// CHECK: ttg.barrier all
// CHECK: tt.load
tt.func @immutable_cta_barrier_assert_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32, %valid: i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %n step %c1 : i32 {
    tt.assert %valid, "read must be reachable" : i1
    ttg.barrier all
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// A barrier does not make the later load reachable after a divergent region.
// CHECK-LABEL: @immutable_cta_barrier_nonreached_prefix_stays
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: scf.while
// CHECK: ttg.barrier all
// CHECK: tt.load
tt.func @immutable_cta_barrier_nonreached_prefix_stays(%weights: !tt.ptr<f32> {tt.experimental_immutable = 1 : i32}, %out: !tt.ptr<f32>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  scf.for %i = %c0 to %n step %c1 : i32 {
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      scf.yield
    }
    ttg.barrier all
    %value = tt.load %weights : !tt.ptr<f32>
    tt.store %out, %value : !tt.ptr<f32>
  }
  tt.return
}

// -----

// The no-contract default keeps the reads in the loop. Race freedom only
// permits motion in the version with two guaranteed readers.
// CHECK-LABEL: @drf_replicated
// CHECK-NOT: scf.if
// CHECK-NOT: tt.load
// CHECK: scf.for
// CHECK: tt.load
// DRF-LABEL: @drf_replicated(
// DRF-SAME: %[[W:.*]]: !tt.ptr<f32>, %[[B:.*]]: !tt.ptr<f32>, %{{.*}}: !tt.ptr<f32>, %[[N:.*]]: i32, %[[MASK:.*]]: i1
// DRF: %[[PID:.*]] = tt.get_program_id x
// DRF: %[[GRID:.*]] = tt.get_num_programs x
// DRF: %[[OTHER:.*]] = arith.constant
// DRF: %[[ONE:.*]] = arith.constant 1 : i32
// DRF: %[[P:.*]] = arith.cmpi sgt, %[[GRID]], %[[ONE]]
// DRF: %[[R:.*]] = arith.cmpi sgt, %[[N]], %[[ONE]]
// DRF: %[[PAIR:.*]] = arith.andi %[[P]], %[[R]]
// DRF: %[[ACTIVE:.*]] = arith.cmpi slt, %[[PID]], %[[N]]
// DRF: %[[GUARD:.*]] = arith.andi %[[PAIR]], %[[ACTIVE]]
// DRF: scf.if %[[GUARD]]
// DRF: tt.load %[[W]], %[[MASK]], %[[OTHER]]
// DRF: tt.load %[[B]] :
// DRF: arith.addf
// DRF: scf.for
// DRF-NOT: tt.load
// DRF: tt.store
// DRF: } else {
// DRF-NOT: tt.load
// DRF: scf.for
// DRF: tt.load %[[W]], %[[MASK]], %[[OTHER]]
// DRF: tt.load %[[B]] :
// DRF: tt.store
// DRF: tt.return
tt.func @drf_replicated(%w: !tt.ptr<f32>, %b: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32, %enabled: i1) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  %other = arith.constant 7.0 : f32
  scf.for %i = %pid to %rows step %grid : i32 {
    %val = tt.load %w, %enabled, %other : !tt.ptr<f32>
    %bias = tt.load %b : !tt.ptr<f32>
    %sum = arith.addf %val, %bias : f32
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %sum : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Even a common address can be private to one program under its mask.
// DRF-LABEL: @drf_pid_mask
// DRF-NOT: scf.if
// DRF-NOT: tt.load
// DRF: scf.for
// DRF: tt.load
tt.func @drf_pid_mask(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  %zero = arith.constant 0 : i32
  %mask = arith.cmpi eq, %pid, %zero : i32
  scf.for %i = %pid to %rows step %grid : i32 {
    %val = tt.load %w, %mask : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %val, %mask : !tt.ptr<f32>
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_pid_bound
// DRF-NOT: scf.if
// DRF-NOT: tt.load
// DRF: scf.for
// DRF: tt.load
tt.func @drf_pid_bound(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  %limit = arith.subi %rows, %pid : i32
  scf.for %i = %pid to %limit step %grid : i32 {
    %val = tt.load %w : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %val : !tt.ptr<f32>
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_one_row
// DRF-NOT: scf.if
// DRF: scf.for
// DRF: tt.load
tt.func @drf_one_row(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  %one = arith.constant 1 : i32
  scf.for %i = %pid to %one step %grid : i32 {
    %val = tt.load %w : !tt.ptr<f32>
    tt.store %out, %val : !tt.ptr<f32>
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_volatile
// DRF-NOT: scf.if
// DRF: scf.for
// DRF: tt.load
tt.func @drf_volatile(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  scf.for %i = %pid to %rows step %grid : i32 {
    %val = tt.load %w {isVolatile = true} : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %val : !tt.ptr<f32>
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_sync
// DRF-NOT: scf.if
// DRF: scf.for
// DRF: tt.load
tt.func @drf_sync(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  scf.for %i = %pid to %rows step %grid : i32 {
    %val = tt.load %w : !tt.ptr<f32>
    ttg.barrier all
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %val : !tt.ptr<f32>
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_helper
// DRF-NOT: scf.if
// DRF: scf.for
// DRF: tt.load
tt.func private @drf_helper(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  scf.for %i = %pid to %rows step %grid : i32 {
    %val = tt.load %w : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %val : !tt.ptr<f32>
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_conditional_loop
// DRF: scf.if
// DRF-NOT: scf.if
// DRF-NOT: tt.load
// DRF: scf.for
// DRF: tt.load
tt.func @drf_conditional_loop(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  %zero = arith.constant 0 : i32
  %first = arith.cmpi eq, %pid, %zero : i32
  scf.if %first {
    scf.for %i = %pid to %rows step %grid : i32 {
      %val = tt.load %w : !tt.ptr<f32>
      %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
      tt.store %dst, %val : !tt.ptr<f32>
    }
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_multicta
// DRF-NOT: scf.if
// DRF: scf.for
// DRF: tt.load
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @drf_multicta(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32) {
    %pid = tt.get_program_id x : i32
    %grid = tt.get_num_programs x : i32
    scf.for %i = %pid to %rows step %grid : i32 {
      %val = tt.load %w : !tt.ptr<f32>
      %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
      tt.store %dst, %val : !tt.ptr<f32>
    }
    tt.return
  }
}

// -----

// A loop-invariant row count loaded from memory can differ across programs.
// DRF-LABEL: @drf_loaded_bound
// DRF: tt.load
// DRF-NOT: scf.if
// DRF-NOT: tt.load
// DRF: scf.for
// DRF: tt.load
tt.func @drf_loaded_bound(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %counts: !tt.ptr<i32>) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  %p = tt.addptr %counts, %pid : !tt.ptr<i32>, i32
  %rows = tt.load %p : !tt.ptr<i32>
  scf.for %i = %pid to %rows step %grid : i32 {
    %val = tt.load %w : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %val : !tt.ptr<f32>
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_atomic_outside_loop
// DRF: tt.atomic_rmw
// DRF-NOT: scf.if
// DRF-NOT: tt.load
// DRF: scf.for
// DRF: tt.load
tt.func @drf_atomic_outside_loop(%w: !tt.ptr<f32>, %out: !tt.ptr<f32>, %rows: i32, %count: !tt.ptr<i32>) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  %one = arith.constant 1 : i32
  %old = tt.atomic_rmw add, acq_rel, gpu, %count, %one : (!tt.ptr<i32>, i32) -> i32
  scf.for %i = %pid to %rows step %grid : i32 {
    %val = tt.load %w : !tt.ptr<f32>
    %dst = tt.addptr %out, %i : !tt.ptr<f32>, i32
    tt.store %dst, %val : !tt.ptr<f32>
  }
  tt.return
}

// -----

// A replicated pointer and mask do not make masked-off results invariant.
// DRF-LABEL: @drf_varying_other
// DRF-NOT: scf.if
// DRF: scf.for
// DRF: tt.load
tt.func @drf_varying_other(%w: !tt.ptr<i32>, %out: !tt.ptr<i32>, %rows: i32, %enabled: i1) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  scf.for %i = %pid to %rows step %grid : i32 {
    %val = tt.load %w, %enabled, %i : !tt.ptr<i32>
    %dst = tt.addptr %out, %i : !tt.ptr<i32>, i32
    tt.store %dst, %val : !tt.ptr<i32>
  }
  tt.return
}

// -----

// DRF-LABEL: @drf_carried
// DRF: %[[RESULT:.*]] = scf.if
// DRF: tt.load
// DRF: %[[FAST:.*]] = scf.for
// DRF-NOT: tt.load
// DRF: scf.yield %[[FAST]]
// DRF: } else {
// DRF: %[[SLOW:.*]] = scf.for
// DRF: tt.load
// DRF: scf.yield %[[SLOW]]
// DRF: tt.return %[[RESULT]]
tt.func @drf_carried(%w: !tt.ptr<i32>, %out: !tt.ptr<i32>, %rows: i32) -> i32 {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  %sum = scf.for %i = %pid to %rows step %grid iter_args(%acc = %pid) -> (i32) : i32 {
    %val = tt.load %w : !tt.ptr<i32>
    %next = arith.addi %val, %acc : i32
    %dst = tt.addptr %out, %i : !tt.ptr<i32>, i32
    tt.store %dst, %next : !tt.ptr<i32>
    scf.yield %next : i32
  }
  tt.return %sum : i32
}

// -----

// The index load can move, but its inactive lanes have no defined value.
// In particular they cannot prove equality of a subsequent address.
// DRF-LABEL: @drf_undefined_index
// DRF: scf.if
// DRF: tt.load
// DRF: scf.for
// DRF: tt.addptr
// DRF: tt.load
// DRF: tt.store
tt.func @drf_undefined_index(%indices: !tt.ptr<i32>, %state: !tt.ptr<f32>, %n: i32, %enabled: i1) {
  %pid = tt.get_program_id x : i32
  %grid = tt.get_num_programs x : i32
  scf.for %i = %pid to %n step %grid : i32 {
    %id = tt.load %indices, %enabled : !tt.ptr<i32>
    %src = tt.addptr %state, %id : !tt.ptr<f32>, i32
    %v = tt.load %src, %enabled : !tt.ptr<f32>
    %dst = tt.addptr %state, %i : !tt.ptr<f32>, i32
    tt.store %dst, %v, %enabled : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Participation is not guaranteed if only one column has a nonzero count.
// DRF-LABEL: @drf_column_local_count
// DRF-NOT: scf.if
// DRF: scf.for
// DRF: tt.load
tt.func @drf_column_local_count(%counts: !tt.ptr<i32>, %state: !tt.ptr<f32>) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %col = tt.get_program_id y : i32
  %ptr = tt.addptr %counts, %col : !tt.ptr<i32>, i32
  %n = tt.load %ptr : !tt.ptr<i32>
  scf.for %i = %zero to %n step %one : i32 {
    %v = tt.load %state : !tt.ptr<f32>
    %dst = tt.addptr %state, %i : !tt.ptr<f32>, i32
    tt.store %dst, %v : !tt.ptr<f32>
  }
  tt.return
}

// -----

// The initializer seeds a register tile. The original load's inactive
// elements must be restored before the reduction on every iteration.
// PROMOTE-LABEL: @promote_masked
// PROMOTE-NOT: tt.store
// PROMOTE: arith.cmpi slt
// PROMOTE: scf.if
// PROMOTE-NOT: tt.load
// PROMOTE: %[[LAST:.*]] = scf.for {{.*}} iter_args
// PROMOTE: arith.select
// PROMOTE: "tt.reduce"
// PROMOTE-NOT: tt.store
// PROMOTE: scf.yield
// PROMOTE: tt.store {{.*}}, %[[LAST]],
// PROMOTE: } else {
// PROMOTE: tt.store
// PROMOTE: scf.for
// PROMOTE: tt.load
// PROMOTE: tt.store
// PROMOTE: tt.return
tt.func @promote_masked(%p: !tt.ptr<f32>, %active: tensor<16xi1>, %n: i32) {
  %lb = arith.constant 0 : i32
  %step = arith.constant 1 : i32
  %ones = arith.constant dense<1.0> : tensor<16xf32>
  %other = arith.constant dense<3.0> : tensor<16xf32>
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %b = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ptr = tt.addptr %b, %i : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  tt.store %ptr, %ones, %active : tensor<16x!tt.ptr<f32>>
  scf.for %j = %lb to %n step %step : i32 {
    %x = tt.load %ptr, %active, %other : tensor<16x!tt.ptr<f32>>
    %sum = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b1: f32):
      %v = arith.addf %a, %b1 : f32
      tt.reduce.return %v : f32
    }) : (tensor<16xf32>) -> f32
    %y = tt.splat %sum : f32 -> tensor<16xf32>
    tt.store %ptr, %y, %active : tensor<16x!tt.ptr<f32>>
  }
  tt.return
}

// -----

// A runtime stride read from a masked load is not safe to use in a
// control-flow guard. No access need execute when the tile is empty.
// PROMOTE-LABEL: @promote_undefined_stride
// PROMOTE-NOT: scf.if
// PROMOTE: scf.for
// PROMOTE: tt.load
// PROMOTE: tt.store
tt.func @promote_undefined_stride(%p: !tt.ptr<f32>, %s: !tt.ptr<i32>, %n: i32) {
  %lb = arith.constant 0 : i32
  %step = arith.constant 1 : i32
  %enabled = arith.cmpi sgt, %n, %lb : i32
  %stride = tt.load %s, %enabled : !tt.ptr<i32>
  %ss = tt.splat %stride : i32 -> tensor<16xi32>
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %off = arith.muli %i, %ss : tensor<16xi32>
  %b = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ptr = tt.addptr %b, %off : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  scf.for %j = %lb to %n step %step : i32 {
    %x = tt.load %ptr : tensor<16x!tt.ptr<f32>>
    %y = arith.addf %x, %x : tensor<16xf32>
    tt.store %ptr, %y : tensor<16x!tt.ptr<f32>>
  }
  tt.return
}

// -----

// The combiner can observe the previous store. A pure annotation on the
// enclosing reduce alone does not prove the body free of memory accesses.
// PROMOTE-LABEL: @promote_nested_observer
// PROMOTE-NOT: scf.if
// PROMOTE: scf.for
// PROMOTE: "tt.reduce"
// PROMOTE: tt.load
// PROMOTE: tt.store
tt.func @promote_nested_observer(%p: !tt.ptr<f32>, %n: i32) {
  %lb = arith.constant 0 : i32
  %step = arith.constant 1 : i32
  %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %b = tt.splat %p : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
  %ptr = tt.addptr %b, %i : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
  scf.for %j = %lb to %n step %step : i32 {
    %x = tt.load %ptr : tensor<16x!tt.ptr<f32>>
    %sum = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b1: f32):
      %z = tt.load %p : !tt.ptr<f32>
      %s = arith.addf %a, %b1 : f32
      %v = arith.addf %s, %z : f32
      tt.reduce.return %v : f32
    }) : (tensor<16xf32>) -> f32
    %y = tt.splat %sum : f32 -> tensor<16xf32>
    tt.store %ptr, %y : tensor<16x!tt.ptr<f32>>
  }
  tt.return
}

// -----

// Two readers reach the else arm. Keep the masked read's padding, the
// dependent state read and write, and the CTA barrier on both paths.
// PREFETCH: module attributes {ttg.drf_prefetch_axis = 1 : i32, ttg.drf_prefetch_begin = 0 : i32, ttg.drf_prefetch_end = 2 : i32
// PREFETCH-SAME: ttg.drf_prefetch_loads = 1 : i32, ttg.drf_prefetch_program_axis = 1 : i32
// PREFETCH-SAME: ttg.drf_prefetch_step = 4 : i32, ttg.drf_prefetch_trips = -1 : i32, ttg.drf_prefetch_upper_arg = 2 : i32
// PREFETCH-LABEL: @prefetch_two_readers
// PREFETCH: scf.if
// PREFETCH: } else {
// PREFETCH: tt.get_num_programs y
// PREFETCH: scf.if
// PREFETCH: %[[FIRST:.*]] = tt.load {{.*}}, {{.*}}, {{.*}} :
// PREFETCH: scf.for {{.*}} iter_args(%[[CUR:.*]] = %[[FIRST]])
// PREFETCH: arith.cmpi ult
// PREFETCH: scf.if
// PREFETCH: tt.load {{.*}}, {{.*}}, {{.*}} :
// PREFETCH: scf.yield
// PREFETCH: } else {
// PREFETCH: scf.yield %[[CUR]]
// PREFETCH: %[[OLD:.*]] = tt.load
// PREFETCH: arith.addf %[[OLD]], %[[CUR]]
// PREFETCH: tt.store
// PREFETCH-NEXT: ttg.barrier all
// PREFETCH-NEXT: scf.yield
// PREFETCH: } else {
// PREFETCH: scf.for
// PREFETCH: tt.load
// PREFETCH: tt.load
// PREFETCH: tt.store
// PREFETCH-NEXT: ttg.barrier all
// SHARED-LABEL: @prefetch_two_readers
// SHARED: %[[GRID:.*]] = tt.get_num_programs y
// SHARED: %[[PEERS:.*]] = arith.cmpi sgt, %[[GRID]], %c1_i32
// SHARED: %[[TRIPS:.*]] = arith.cmpi sgt, %arg2, %c4_i32
// SHARED: %[[GUARD:.*]] = arith.andi %[[PEERS]], %[[TRIPS]]
// SHARED-NOT: tt.load
// SHARED: %[[SEED:.*]] = scf.if %[[GUARD]] -> (f32)
// SHARED: %[[FIRST:.*]] = tt.load {{.*}}, {{.*}}, %cst
// SHARED-NEXT: scf.yield %[[FIRST]]
// SHARED-NEXT: } else {
// SHARED-NOT: tt.load
// SHARED: scf.for %[[IV:.*]] = {{.*}} iter_args(%[[CUR:.*]] = %[[SEED]])
// SHARED: %[[NEXT:.*]] = arith.addi %[[IV]], %c4_i32
// SHARED: %[[MORE:.*]] = arith.cmpi ult, %[[NEXT]], %arg2
// SHARED: %[[ISSUE:.*]] = arith.andi %[[GUARD]], %[[MORE]]
// SHARED: %[[CARRY:.*]] = scf.if %[[ISSUE]]
// SHARED: %[[FUTURE:.*]] = tt.load {{.*}}, {{.*}}, %cst
// SHARED-NEXT: scf.yield %[[FUTURE]]
// SHARED-NEXT: } else {
// SHARED-NEXT: scf.yield %[[CUR]]
// SHARED: %[[PTR:.*]] = tt.addptr %arg0, %[[IV]]
// SHARED: %[[MASK:.*]] = arith.cmpi slt, %[[IV]], %arg3
// SHARED: %[[READ:.*]] = scf.if %[[GUARD]]
// SHARED-NEXT: scf.yield %[[CUR]]
// SHARED-NEXT: } else {
// SHARED-NEXT: %[[FALLBACK:.*]] = tt.load %[[PTR]], %[[MASK]], %cst
// SHARED-NEXT: scf.yield %[[FALLBACK]]
// SHARED: %[[OLD:.*]] = tt.load
// SHARED-NEXT: arith.addf %[[OLD]], %[[READ]]
// SHARED-NEXT: tt.store
// SHARED-NEXT: ttg.barrier all
// SHARED-NEXT: scf.yield %[[CARRY]]
// SHARED-NOT: scf.for
// SHARED-NOT: ttg.barrier
// SHARED: tt.return
tt.func @prefetch_two_readers(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>, %n: i32, %lim: i32) {
  %zero = arith.constant 0 : i32
  %two = arith.constant 2 : i32
  %step = arith.constant 4 : i32
  %fill = arith.constant 3.0 : f32
  %pid = tt.get_program_id y : i32
  %copy = arith.cmpi sge, %pid, %two : i32
  %state = tt.addptr %s, %pid : !tt.ptr<f32>, i32
  scf.if %copy {
    tt.store %state, %fill : !tt.ptr<f32>
  } else {
    scf.for %i = %zero to %n step %step : i32 {
      %p = tt.addptr %a, %i : !tt.ptr<f32>, i32
      %mask = arith.cmpi slt, %i, %lim : i32
      %x = tt.load %p, %mask, %fill : !tt.ptr<f32>
      %old = tt.load %state : !tt.ptr<f32>
      %new = arith.addf %old, %x : f32
      tt.store %state, %new : !tt.ptr<f32>
      ttg.barrier all
    }
  }
  tt.return
}

// -----

// Even a large grid has no peer for the program in this branch.
// PREFETCH-NOT: ttg.drf_prefetch
// SHARED-LABEL: @prefetch_one_reader
// SHARED-NOT: tt.get_num_programs
// SHARED-NOT: iter_args
// SHARED: tt.return
// PREFETCH-LABEL: @prefetch_one_reader
// PREFETCH-NOT: tt.get_num_programs
// PREFETCH: scf.for
// PREFETCH-NOT: iter_args
// PREFETCH: tt.load
// PREFETCH: tt.load
// PREFETCH: tt.return
tt.func @prefetch_one_reader(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>, %n: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %pid = tt.get_program_id y : i32
  %solve = arith.cmpi slt, %pid, %one : i32
  scf.if %solve {
    scf.for %i = %zero to %n step %one : i32 {
      %p = tt.addptr %a, %i : !tt.ptr<f32>, i32
      %x = tt.load %p : !tt.ptr<f32>
      %old = tt.load %s : !tt.ptr<f32>
      %new = arith.addf %old, %x : f32
      tt.store %s, %new : !tt.ptr<f32>
    }
  }
  tt.return
}

// -----

// The last iteration can run in just one program.
// PREFETCH-LABEL: @prefetch_varying_bound
// PREFETCH-NOT: tt.get_num_programs
// PREFETCH: scf.for
// PREFETCH-NOT: iter_args
// PREFETCH: tt.load
// PREFETCH: tt.return
tt.func @prefetch_varying_bound(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %pid = tt.get_program_id x : i32
  %state = tt.addptr %s, %pid : !tt.ptr<f32>, i32
  scf.for %i = %zero to %pid step %one : i32 {
    %p = tt.addptr %a, %i : !tt.ptr<f32>, i32
    %x = tt.load %p : !tt.ptr<f32>
    %old = tt.load %state : !tt.ptr<f32>
    %new = arith.addf %old, %x : f32
    tt.store %state, %new : !tt.ptr<f32>
  }
  tt.return
}

// Packed FP4 scalar loads use a single value, with no tensor layout.
// SHARED-LABEL: @prefetch_packed_scalar
// SHARED: scf.if {{.*}} -> (!tt.fp4e2m1x2)
// SHARED: scf.for {{.*}} iter_args({{.*}}) -> (!tt.fp4e2m1x2)
// SHARED: tt.store
// SHARED-NOT: scf.for
// SHARED: tt.return
// BUDGET-LABEL: @prefetch_packed_scalar
// BUDGET: tt.get_num_programs x
// BUDGET: %[[FIRST:.*]] = tt.load {{.*}} : !tt.ptr<!tt.fp4e2m1x2>
// BUDGET: scf.for {{.*}} iter_args({{.*}} = %[[FIRST]]) -> (!tt.fp4e2m1x2)
// BUDGET: tt.store
// BUDGET: tt.return
tt.func @prefetch_packed_scalar(%a: !tt.ptr<!tt.fp4e2m1x2>, %s: !tt.ptr<!tt.fp4e2m1x2>, %n: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %pid = tt.get_program_id x : i32
  %state = tt.addptr %s, %pid : !tt.ptr<!tt.fp4e2m1x2>, i32
  scf.for %i = %zero to %n step %one : i32 {
    %p = tt.addptr %a, %i : !tt.ptr<!tt.fp4e2m1x2>, i32
    %x = tt.load %p : !tt.ptr<!tt.fp4e2m1x2>
    %old = tt.load %state : !tt.ptr<!tt.fp4e2m1x2>
    %cond = arith.cmpi eq, %i, %zero : i32
    %out = arith.select %cond, %old, %x : !tt.fp4e2m1x2
    tt.store %state, %out : !tt.ptr<!tt.fp4e2m1x2>
  }
  tt.return
}

// -----

// A condition on Y is uniform over the X peers. Unsigned -1 is UINT32_MAX.
// A reversed inclusive comparison must widen before forming the exclusive end.
// PREFETCH: module attributes {ttg.drf_prefetch_axis = 0 : i32, ttg.drf_prefetch_begin = 0 : i32, ttg.drf_prefetch_end = 2147483647 : i32
// PREFETCH-SAME: ttg.drf_prefetch_program_axis = 1 : i32, ttg.drf_prefetch_trips = 3 : i32
// PREFETCH-LABEL: @prefetch_unsigned_range
// PREFETCH: tt.get_num_programs x
tt.func @prefetch_unsigned_range(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>) {
  %zero = arith.constant 0 : i32
  %two = arith.constant 2 : i32
  %five = arith.constant 5 : i32
  %limit = arith.constant -1 : i32
  %x = tt.get_program_id x : i32
  %y = tt.get_program_id y : i32
  %test = arith.cmpi uge, %limit, %y : i32
  %row = arith.muli %y, %five : i32
  %src = tt.addptr %a, %row : !tt.ptr<f32>, i32
  %width = tt.get_num_programs x : i32
  %offset = arith.muli %y, %width : i32
  %index = arith.addi %offset, %x : i32
  %state = tt.addptr %s, %index : !tt.ptr<f32>, i32
  scf.if %test {
    scf.for %i = %zero to %five step %two : i32 {
      %p = tt.addptr %src, %i : !tt.ptr<f32>, i32
      %v = tt.load %p : !tt.ptr<f32>
      %old = tt.load %state : !tt.ptr<f32>
      %new = arith.addf %old, %v : f32
      tt.store %state, %new : !tt.ptr<f32>
    }
  }
  tt.return
}

// -----

// A reduction result can initialize state. Only the clamped read can move.
// PREFETCH: module attributes {ttg.drf_prefetch_axis = 0
// PREFETCH-SAME: ttg.drf_prefetch_loads = 1
// PREFETCH-LABEL: @prefetch_after_reduction
// PREFETCH: scf.for
// PREFETCH: %[[INIT:.*]] = tt.extern_elementwise
// PREFETCH: tt.get_num_programs x
// PREFETCH: %[[MERGED:.*]]:2 = scf.if
// PREFETCH: arith.minsi
// PREFETCH: arith.maxsi
// PREFETCH: %[[SEED:.*]] = tt.load
// PREFETCH: %[[FAST:.*]]:3 = scf.for {{.*}} iter_args(%[[SUM:.*]] = %[[INIT]], %{{.*}} = %{{.*}}, %[[NOW:.*]] = %[[SEED]])
// PREFETCH: %[[NEXT:.*]] = scf.if
// PREFETCH: scf.yield %[[NOW]]
// PREFETCH: %[[OLD:.*]] = tt.load
// PREFETCH: %[[ADD:.*]] = arith.addf %[[SUM]], %[[NOW]]
// PREFETCH: tt.store
// PREFETCH-NEXT: scf.yield %[[ADD]], %[[NOW]], %[[NEXT]]
// PREFETCH: scf.yield %[[FAST]]#0, %[[FAST]]#1
// PREFETCH: } else {
// PREFETCH: %[[SLOW:.*]]:2 = scf.for
// PREFETCH: scf.yield %[[SLOW]]#0, %[[SLOW]]#1
// PREFETCH: arith.addf %[[MERGED]]#0, %[[MERGED]]#1
// SHARED-LABEL: @prefetch_after_reduction
// SHARED: scf.for
// SHARED: %[[INIT:.*]] = tt.extern_elementwise
// SHARED: tt.get_num_programs x
// SHARED: %[[SEED:.*]] = scf.if
// SHARED: %[[OUT:.*]]:3 = scf.for {{.*}} iter_args(%[[SUM:.*]] = %[[INIT]], %{{.*}} = %{{.*}}, %[[NOW:.*]] = %[[SEED]])
// SHARED: %[[NEXT:.*]] = scf.if
// SHARED: scf.yield %[[NOW]]
// SHARED: %[[READ:.*]] = scf.if
// SHARED-NEXT: scf.yield %[[NOW]]
// SHARED-NEXT: } else {
// SHARED-NEXT: {{.*}} = tt.load
// SHARED: %[[ADD:.*]] = arith.addf %[[SUM]], %[[READ]]
// SHARED: scf.yield %[[ADD]], %[[READ]], %[[NEXT]]
// SHARED-NOT: scf.for
// SHARED: arith.addf %[[OUT]]#0, %[[OUT]]#1
tt.func @prefetch_after_reduction(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>, %n: i32, %limit: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %init = arith.constant 1.0 : f32
  %pid = tt.get_program_id x : i32
  %state = tt.addptr %s, %pid : !tt.ptr<f32>, i32
  %r = scf.for %j = %zero to %n step %one iter_args(%v = %init) -> (f32) : i32 {
    %val = tt.load %state : !tt.ptr<f32>
    %sum = arith.addf %v, %val : f32
    scf.yield %sum : f32
  }
  %seed = tt.extern_elementwise %r {libname = "", libpath = "", pure = true, symbol = "__nv_rsqrtf"} : (f32) -> f32
  %out:2 = scf.for %i = %zero to %n step %one iter_args(%acc = %seed, %last = %init) -> (f32, f32) : i32 {
    %min = arith.minsi %i, %limit : i32
    %idx = arith.maxsi %min, %zero : i32
    %p = tt.addptr %a, %idx : !tt.ptr<f32>, i32
    %x = tt.load %p : !tt.ptr<f32>
    %old = tt.load %state : !tt.ptr<f32>
    %sum = arith.addf %acc, %x : f32
    %next = arith.addf %old, %sum : f32
    tt.store %state, %next : !tt.ptr<f32>
    scf.yield %sum, %x : f32, f32
  }
  %both = arith.addf %out#0, %out#1 : f32
  tt.store %state, %both : !tt.ptr<f32>
  tt.return
}

// -----

// Both loops transform, but one loop's participation cannot describe both.
// PREFETCH-NOT: ttg.drf_prefetch
// PREFETCH-LABEL: @prefetch_two_candidates
// PREFETCH: tt.get_num_programs x
// PREFETCH: %[[MERGED:.*]] = scf.if
// PREFETCH: tt.get_num_programs x
// PREFETCH: scf.for {{.*}} iter_args(%{{.*}} = %[[MERGED]],
// SHARED-NOT: ttg.drf_prefetch
// SHARED-LABEL: @prefetch_two_candidates
// SHARED: tt.get_num_programs x
// SHARED: %[[FIRST:.*]]:2 = scf.for
// SHARED: tt.get_num_programs x
// SHARED: scf.for {{.*}} iter_args(%{{.*}} = %[[FIRST]]#0,
tt.func @prefetch_two_candidates(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>, %n: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %init = arith.constant 0.0 : f32
  %pid = tt.get_program_id x : i32
  %state = tt.addptr %s, %pid : !tt.ptr<f32>, i32
  %r = scf.for %i = %zero to %n step %one iter_args(%v = %init) -> (f32) : i32 {
    %p = tt.addptr %a, %i : !tt.ptr<f32>, i32
    %x = tt.load %p : !tt.ptr<f32>
    %old = tt.load %state : !tt.ptr<f32>
    %sum = arith.addf %old, %x : f32
    tt.store %state, %v : !tt.ptr<f32>
    scf.yield %sum : f32
  }
  %out = scf.for %j = %zero to %n step %one iter_args(%w = %r) -> (f32) : i32 {
    %q = tt.addptr %a, %j : !tt.ptr<f32>, i32
    %y = tt.load %q : !tt.ptr<f32>
    %prev = tt.load %state : !tt.ptr<f32>
    %add = arith.addf %prev, %y : f32
    tt.store %state, %w : !tt.ptr<f32>
    scf.yield %add : f32
  }
  tt.store %state, %out : !tt.ptr<f32>
  tt.return
}

// -----

// Even initially equal pointers, masks and padding may change on a backedge.
// A sibling result also cannot establish pointer equality.
// PREFETCH-LABEL: @prefetch_dependent_operands
// PREFETCH-NOT: tt.get_num_programs
// PREFETCH: tt.return
// SHARED-LABEL: @prefetch_dependent_operands
// SHARED-NOT: tt.get_num_programs
// SHARED: tt.return
tt.func @prefetch_dependent_operands(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>, %n: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %init = arith.constant 0.0 : f32
  %on = arith.constant true
  %pid = tt.get_program_id x : i32
  %state = tt.addptr %s, %pid : !tt.ptr<f32>, i32
  %r = scf.for %j = %zero to %n step %one iter_args(%v = %zero) -> (i32) : i32 {
    %off = arith.addi %v, %pid : i32
    scf.yield %off : i32
  }
  %out:3 = scf.for %i = %zero to %n step %one iter_args(%offset = %zero, %mask = %on, %pad = %init) -> (i32, i1, f32) : i32 {
    %p = tt.addptr %a, %i : !tt.ptr<f32>, i32
    %q = tt.addptr %p, %offset : !tt.ptr<f32>, i32
    %t = tt.addptr %p, %r : !tt.ptr<f32>, i32
    %x = tt.load %q : !tt.ptr<f32>
    %y = tt.load %t : !tt.ptr<f32>
    %z = tt.load %p, %mask, %init : !tt.ptr<f32>
    %w = tt.load %p, %on, %pad : !tt.ptr<f32>
    %old = tt.load %state : !tt.ptr<f32>
    %cond = arith.cmpi slt, %pid, %i : i32
    tt.store %state, %x : !tt.ptr<f32>
    scf.yield %pid, %cond, %old : i32, i1, f32
  }
  tt.return
}

// -----

// Preincremented loads need one addptr in the prologue and one more in
// the lookahead. The yielded pointer advances only once per iteration.
// PREFETCH-LABEL: @prefetch_advanced_pointer
// PREFETCH: %[[P1:.*]] = tt.addptr %arg0, %arg3
// PREFETCH-NEXT: %[[SEED:.*]] = tt.load %[[P1]]
// PREFETCH: scf.for {{.*}} iter_args(%[[P:.*]] = %arg0, %[[READ:.*]] = %[[SEED]])
// PREFETCH: %[[NEXT:.*]] = tt.addptr %[[P]], %arg3
// PREFETCH: scf.if
// PREFETCH: %[[AHEAD:.*]] = tt.addptr %[[NEXT]], %arg3
// PREFETCH-NEXT: {{.*}} = tt.load %[[AHEAD]]
// PREFETCH: scf.yield %[[NEXT]],
// SHARED-LABEL: @prefetch_advanced_pointer
// SHARED: %[[P1:.*]] = tt.addptr %arg0, %arg3
// SHARED-NEXT: {{.*}} = tt.load %[[P1]]
// SHARED: scf.for {{.*}} iter_args(%[[P:.*]] = %arg0,
// SHARED: %[[NEXT:.*]] = tt.addptr %[[P]], %arg3
// SHARED: %[[AHEAD:.*]] = tt.addptr %[[NEXT]], %arg3
// SHARED-NEXT: {{.*}} = tt.load %[[AHEAD]]
// SHARED: {{.*}} = tt.load %[[NEXT]]
// SHARED: scf.yield %[[NEXT]],
tt.func @prefetch_advanced_pointer(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>, %n: i32, %stride: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %pid = tt.get_program_id x : i32
  %state = tt.addptr %s, %pid : !tt.ptr<f32>, i32
  %end = scf.for %i = %zero to %n step %one iter_args(%p = %a) -> (!tt.ptr<f32>) : i32 {
    %next = tt.addptr %p, %stride : !tt.ptr<f32>, i32
    %x = tt.load %next : !tt.ptr<f32>
    %old = tt.load %state : !tt.ptr<f32>
    %sum = arith.addf %old, %x : f32
    tt.store %state, %sum : !tt.ptr<f32>
    scf.yield %next : !tt.ptr<f32>
  }
  tt.return
}

// -----

// Reject a nonuniform seed, a nonuniform stride and a cross-fed backedge.
// PREFETCH-LABEL: @prefetch_diverging_pointers
// PREFETCH-NOT: tt.get_num_programs
// PREFETCH: tt.return
// SHARED-LABEL: @prefetch_diverging_pointers
// SHARED-NOT: tt.get_num_programs
// SHARED: tt.return
tt.func @prefetch_diverging_pointers(%a: !tt.ptr<f32>, %s: !tt.ptr<f32>, %n: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %pid = tt.get_program_id x : i32
  %start = tt.addptr %a, %pid : !tt.ptr<f32>, i32
  %state = tt.addptr %s, %pid : !tt.ptr<f32>, i32
  %out:3 = scf.for %i = %zero to %n step %one iter_args(%p = %start, %q = %a, %r = %a) -> (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>) : i32 {
    %x = tt.load %p : !tt.ptr<f32>
    %y = tt.load %q : !tt.ptr<f32>
    %z = tt.load %r : !tt.ptr<f32>
    %old = tt.load %state : !tt.ptr<f32>
    %next = tt.addptr %p, %one : !tt.ptr<f32>, i32
    %other = tt.addptr %q, %pid : !tt.ptr<f32>, i32
    tt.store %state, %z : !tt.ptr<f32>
    scf.yield %next, %other, %next : !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>
  }
  tt.return
}

// -----

// Only the inactive tails of these tiles overlap. Forward the masked load
// with its fill. A later load with a smaller mask observes the second
// store to the first tile, so retain that store and the partial read.
// TILES-LABEL: @forward_adjacent_prefixes
// TILES: %[[P:.*]] = tt.addptr {{.*}} : tensor
// TILES: %[[Q:.*]] = tt.addptr {{.*}} : tensor
// TILES: %[[M:.*]] = arith.cmpi slt
// TILES-NEXT: tt.store %[[Q]], %[[FILL:.*]], %[[M]]
// TILES-NEXT: %[[X:.*]] = arith.select %[[M]], %{{.*}}, %[[FILL]]
// TILES-NEXT: tt.store %[[P]], %[[X]], %[[M]]
// TILES-NEXT: %[[PART:.*]] = tt.load %[[P]],
// TILES-NEXT: tt.store %[[P]], %[[PART]], %[[M]]
// SHORT-LABEL: @forward_adjacent_prefixes
// SHORT: tt.store
// SHORT-NEXT: tt.store
// SHORT-NEXT: {{.*}} = tt.load
// DENSE-GRID-LABEL: @forward_adjacent_prefixes
// DENSE-GRID: tt.store
// DENSE-GRID-NEXT: tt.store
// DENSE-GRID-NEXT: {{.*}} = arith.select
tt.func @forward_adjacent_prefixes(%p: !tt.ptr<f32>) {
  %five = arith.constant 5 : i32
  %short = arith.constant dense<3> : tensor<8xi32>
  %bound = arith.constant dense<5> : tensor<8xi32>
  %val = arith.constant dense<1.0> : tensor<8xf32>
  %fill = arith.constant dense<-1.0> : tensor<8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %partial = arith.cmpi slt, %i, %short : tensor<8xi32>
  %ten = arith.constant 10 : i32
  %pid = tt.get_program_id x : i32
  %offset = arith.muli %pid, %ten : i32
  %row = tt.addptr %p, %offset : !tt.ptr<f32>, i32
  %q = tt.addptr %row, %five : !tt.ptr<f32>, i32
  %a = tt.splat %row : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %b = tt.splat %q : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %a, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %near = tt.addptr %b, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %mask = arith.cmpi slt, %i, %bound : tensor<8xi32>
  tt.store %ptr, %val, %mask : tensor<8x!tt.ptr<f32>>
  tt.store %near, %fill, %mask : tensor<8x!tt.ptr<f32>>
  %x = tt.load %ptr, %mask, %fill : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %x, %mask : tensor<8x!tt.ptr<f32>>
  %y = tt.load %ptr, %partial, %fill : tensor<8x!tt.ptr<f32>>
  tt.store %ptr, %y, %mask : tensor<8x!tt.ptr<f32>>
  tt.return
}

// -----

// Three programs writing complete rows of widths 4 and 8 cannot alias
// under DRF. Two can align their single interior boundary. A third array
// writing only two of five elements per row can overlap even at grid 3.
// TILES-LABEL: @forward_dense_rows
// TILES: tt.load
// TILES-NEXT: tt.store
// TILES-NEXT: {{.*}} = tt.load
// SHORT-LABEL: @forward_dense_rows
// SHORT: tt.load
// SHORT-NEXT: tt.store
// SHORT-NEXT: {{.*}} = tt.load
// DENSE-GRID-LABEL: @forward_dense_rows
// DENSE-GRID: tt.store
// DENSE-GRID-NEXT: tt.store
// DENSE-GRID-NEXT: %[[X:.*]] = arith.select
// DENSE-GRID-NEXT: tt.store {{.*}}, %[[X]],
// DENSE-GRID-NEXT: %[[Y:.*]] = tt.load
// DENSE-GRID-NEXT: {{.*}} = arith.addf %[[X]], %[[Y]]
tt.func @forward_dense_rows(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>, %r: !tt.ptr<f32>) {
  %four = arith.constant 4 : i32
  %five = arith.constant 5 : i32
  %eight = arith.constant 8 : i32
  %cap = arith.constant dense<4> : tensor<8xi32>
  %tail = arith.constant dense<2> : tensor<8xi32>
  %val = arith.constant dense<1.0> : tensor<8xf32>
  %fill = arith.constant dense<0.0> : tensor<8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %pid = tt.get_program_id x : i32
  %po = arith.muli %pid, %four : i32
  %qo = arith.muli %pid, %eight : i32
  %ro = arith.muli %pid, %five : i32
  %pa = tt.addptr %p, %po : !tt.ptr<f32>, i32
  %qa = tt.addptr %q, %qo : !tt.ptr<f32>, i32
  %ra = tt.addptr %r, %ro : !tt.ptr<f32>, i32
  %a = tt.splat %pa : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %b = tt.splat %qa : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %c = tt.splat %ra : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %a, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %wide = tt.addptr %b, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %partial = tt.addptr %c, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %m = arith.cmpi slt, %i, %cap : tensor<8xi32>
  %n = arith.cmpi slt, %i, %tail : tensor<8xi32>
  tt.store %ptr, %val, %m : tensor<8x!tt.ptr<f32>>
  tt.store %wide, %fill : tensor<8x!tt.ptr<f32>>
  %x = tt.load %ptr, %m, %fill : tensor<8x!tt.ptr<f32>>
  tt.store %partial, %x, %n : tensor<8x!tt.ptr<f32>>
  %y = tt.load %ptr, %m, %fill : tensor<8x!tt.ptr<f32>>
  %sum = arith.addf %x, %y : tensor<8xf32>
  tt.store %ptr, %sum, %m : tensor<8x!tt.ptr<f32>>
  tt.return
}

// -----

// The signed loop implies iv < n. Pad the seed (including zero trips) and
// each update. A side store before the exact overwrite can alias the state.
// TILES-LABEL: @forward_masked_recurrence
// TILES: tt.store %[[P:.*]], %[[INIT:.*]], %[[MASK:.*]] :
// TILES-NEXT: ttg.barrier all
// TILES-NEXT: %[[SEED:.*]] = arith.select %[[MASK]], %[[INIT]], %[[PAD:.*]] :
// TILES-NEXT: %[[RES:.*]] = scf.for {{.*}} iter_args(%[[S:.*]] = %[[SEED]])
// TILES-NOT: tt.load
// TILES: %[[NEXT:.*]] = arith.addf %[[S]], %[[INIT]]
// TILES-NEXT: tt.store
// TILES-NEXT: tt.store %[[P]], %[[NEXT]], %[[INNER:.*]] :
// TILES-NEXT: ttg.barrier all
// TILES-NEXT: %[[YIELD:.*]] = arith.select %[[INNER]], %[[NEXT]], %[[PAD]]
// TILES-NEXT: scf.yield %[[YIELD]]
// TILES-NOT: tt.load
// TILES: tt.store {{.*}}, %[[RES]] :
tt.func @forward_masked_recurrence(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>, %n: i32, %flag: i1) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %init = arith.constant dense<1.0> : tensor<8xf32>
  %pad = arith.constant dense<-2.0> : tensor<8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %eight = arith.constant 8 : i32
  %pid = tt.get_program_id x : i32
  %offset = arith.muli %pid, %eight : i32
  %row = tt.addptr %p, %offset : !tt.ptr<f32>, i32
  %dst = tt.addptr %q, %offset : !tt.ptr<f32>, i32
  %base = tt.splat %row : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %other = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %out = tt.addptr %other, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %mask = tt.splat %flag : i1 -> tensor<8xi1>
  tt.store %ptr, %init, %mask : tensor<8x!tt.ptr<f32>>
  ttg.barrier all
  scf.for %iv = %zero to %n step %one : i32 {
    %in = arith.cmpi slt, %iv, %n : i32
    %enabled = arith.andi %flag, %in : i1
    %inner = tt.splat %enabled : i1 -> tensor<8xi1>
    %state = tt.load %ptr, %inner, %pad : tensor<8x!tt.ptr<f32>>
    %next = arith.addf %state, %init : tensor<8xf32>
    tt.store %out, %state : tensor<8x!tt.ptr<f32>>
    tt.store %ptr, %next, %inner : tensor<8x!tt.ptr<f32>>
    ttg.barrier all
  }
  %result = tt.load %ptr, %mask, %pad : tensor<8x!tt.ptr<f32>>
  tt.store %out, %result : tensor<8x!tt.ptr<f32>>
  tt.return
}

// -----

// A possible alias after the state write can change the next iteration.
// TILES-LABEL: @retain_clobbered_recurrence
// TILES: scf.for
// TILES: tt.load
// TILES: tt.store
// TILES-NEXT: tt.store
// TILES: tt.load
tt.func @retain_clobbered_recurrence(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>, %n: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %init = arith.constant dense<1.0> : tensor<8xf32>
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %eight = arith.constant 8 : i32
  %pid = tt.get_program_id x : i32
  %offset = arith.muli %pid, %eight : i32
  %row = tt.addptr %p, %offset : !tt.ptr<f32>, i32
  %dst = tt.addptr %q, %offset : !tt.ptr<f32>, i32
  %base = tt.splat %row : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %other = tt.splat %dst : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %out = tt.addptr %other, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %ptr = tt.addptr %base, %i : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  tt.store %ptr, %init : tensor<8x!tt.ptr<f32>>
  scf.for %iv = %zero to %n step %one : i32 {
    %state = tt.load %ptr : tensor<8x!tt.ptr<f32>>
    %next = arith.addf %state, %init : tensor<8xf32>
    tt.store %ptr, %next : tensor<8x!tt.ptr<f32>>
    tt.store %out, %state : tensor<8x!tt.ptr<f32>>
  }
  %result = tt.load %ptr : tensor<8x!tt.ptr<f32>>
  tt.store %out, %result : tensor<8x!tt.ptr<f32>>
  tt.return
}
