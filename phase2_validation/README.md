# Phase 2 Validation

This directory holds the local Phase 2 comparison contract for the DASHI
grokking-law work.

## Purpose

This repo does not own the accepted Phase 1 baseline. The accepted baseline
lives upstream in `../dashifine`. This directory records the manually curated
reference numbers and the comparison surface used by the local Phase 2 harness.

The local job is:

- translate the Leech architectural prior into a modular-arithmetic classifier
- run the same grokking-style trajectory analysis surface
- compare the translated Leech result against the accepted DASHI baseline

## Files

- `dashifine_shared_onset_logistic_baseline.json`
  - manual baseline summary copied from accepted upstream artifacts
- `dashifine_shared_onset_logistic_baseline.md`
  - human-readable baseline note

## Shared Report Surface

Every Phase 2 validation leg should report:

- task
- architecture
- optimizer
- train/test split
- `t_fit`
- `t50`
- `t95`
- shared-onset coefficient `c`
- fixed shared-onset logistic MSE
- fitted-onset logistic MSE
- `t95 ~ 1 / weight_decay` fit quality
- alignment error under `t50` normalization
- alignment error under `t95` normalization
- final train/test accuracy
- short qualitative note on whether the trajectory family looks preserved

## Current Defaults

- second architecture: translated Leech modular classifier
- second optimizer: SGD with momentum
- related task: modular addition
- early stop: stop after 5 logged checkpoints at or above test accuracy `0.97`


## X369 application runtime

The same directory now contains the dependency-free CPU semantic oracle and
matching packed WGSL kernel for the downstream Nemotron/Dory/LoopedWSP
programs.

The carrier is:

```
(5 * 2) * 3^9 + (3 * 2) * 3^2 = 196884
```

The five-dot-two factor is an explicit action/chart factor for the antipodal
five construction, not ten independent banks.

Implemented in this cut:

- corrected fine/coarse carrier layout;
- explicit action tables;
- balanced-trit packing;
- C3 phase multiplication and cancellation;
- recurrent pull/clamp loop;
- compiled algorithmic-head ABI;
- VTT, ImageNet-1K, and YOLO-style prototype-head interfaces;
- antipodal-five/fibre-pulling renderer sampler;
- checkpoint provenance manifest;
- matching packed WGSL kernel.

Run the reference tests:

```sh
python -m unittest -v phase2_validation/test_x369_application_runtime.py
```

The head classes are executable inference interfaces. They do not claim trained
weights, dataset accuracy, or benchmark performance until a real export
manifest supplies prototypes and an end-to-end evaluation is run.


## Resident learner

The learner is now implemented as finite-state quotient/intertwiner acquisition.
Each observation runs recurrent pull, exact candidate evaluation, residual-credit
mutation, elimination, and promotion. This is not an Adam/AdamW optimizer.

- CPU oracle: x369_application_runtime.py, class ResidentLearner
- Fused GPU ABI: x369_resident_learner.wgsl
- Tests: six standard-library tests, including elimination and promotion

The remaining validation is execution on native RADV and Chrome WebGPU with
real observations and learned-rule quality receipts.


## Exact source port

The source-owned constructive decoder exposes six coordinates as (M3,D3).
The existing source seed chart is the exact nine-trit carrier (M3,D3,0_3).
`phase2_validation/x369_source_port.py` now implements that inverse without
rounding: non-ternary recurrent coordinates are refused, while exact trits are
ranked reversibly into `[0, 3^9)` and can be unranked back to the same nine
coordinates.

Stage13 is not silently zero-padded. Its additional four coordinates must be
provided by an explicit source residual owner. The learner can therefore now
consume exact native observations from the existing decoder wherever the
checkpoint state is in the admitted ternary chart; arbitrary real histories
remain retained/refused rather than mislabelled.


## Native X369 address source

Learner addresses are now derived from the native X369 source action, not from
`decode_history`'s six-coordinate semantic consumer readout. Starting from
the source seed `(M3,D3,0_3)`, the existing signed-S3 control action produces
the native nine-trit state; reversible balanced-ternary rank gives
`source_address ∈ [0,3^9)`. The six-float decoder is retained only for
semantic parity/residual comparison. New module:
`phase2_validation/x369_native_source_address.py`.

The fused GPU entrypoint is `x369_native_resident_learner.wgsl`. It derives
each native address in-dispatch from the packed seed and cumulative controls,
emits the address ring, and performs resident candidate evaluation in the same
dispatch. `decode_history` is not part of this hot path; it remains an
optional semantic residual audit.

### Native RADV runner

`native_x369_runner.c` loads that WGSL through the installed `wgpu-native` C
ABI and requests the Vulkan backend, so Mesa RADV is used instead of the
browser/WASM path. The ICD selection follows the documented dashiCORE Vulkan
route in `gpu_vulkan_dispatcher.py` and `CORE_TRANSITION.md`.

From the repository root:

```sh
phase2_validation/run_native_x369.sh 4 4096 256
```

The arguments are `streams observations candidates`. The runner prints the
adapter/backend, observation throughput, candidate-observation throughput,
native-address samples, and learner metrics. Override the ICD with
`VK_ICD_FILENAMES=/path/to/icd.json` when needed.

### Fused token training kernel

`x369_fused_token_credit.wgsl` combines token-triplet histogram reduction and
the 423-class cumulative credit update in one compute dispatch. The histogram
lives in workgroup memory, a barrier makes it visible, and the same dispatch
consumes it for credit updates.

```sh
phase2_validation/run_fused_token_credit.sh 1048576 6 423
```

The arguments are `windows digits rows`. This reports kernel-level windows/s
and transition/s on the selected Vulkan adapter. The benchmark input is
deterministic synthetic token data; it is a throughput receipt, not a
six-domain quality result.
