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
PYTHONPATH=phase2_validation python -m unittest -v phase2_validation/test_x369_application_runtime.py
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


## Source-owned observation admission

The resident learner is fail-closed at the source boundary. It consumes an
exact `source_address â [0, 3^9)`; six real-valued semantic coordinates are
not an address and are never quantized or reindexed here.

`x369_source_observation_contract.py` accepts a source packet only when the
original interpreter supplies:

- the exact native nine trits and explicit nine Stage13 slot addresses;
- the complete thirteen-trit Stage13 packet;
- all five independently governed indices; and
- the exact native source address.

The supplied checkpoint replay currently passes strict loading and CPU
recurrent replay, but emits only six semantic coordinates. Since the original
Stage13/source port is absent, the adapter correctly refuses admission. This
is a source-owner integration gate, not a learner regression or a reason to
invent a semantic-to-address mapping.


## Exact source port implementation

The source-owned constructive decoder defines its admitted semantic inverse as
(M3,D3), and the marked source chart is the exact native packet (M3,D3,0_3).
`phase2_validation/x369_source_port.py` now performs that inverse without
rounding, ranks the ordered nine signed trits reversibly into
`source_address â [0,3^9)`, and provides exact unrank recovery. Non-ternary
recurrent states refuse admission. Stage13 remains nine native trits plus an
explicit four-trit residual and five source indices; those residuals are not
invented from the semantic six.


## Native X369 address source

Learner addresses are now derived from the native X369 source action, not from
`decode_history`'s six-coordinate semantic consumer readout. Starting from
the source seed `(M3,D3,0_3)`, the existing signed-S3 control action produces
the native nine-trit state; reversible balanced-ternary rank gives
`source_address â [0,3^9)`. The six-float decoder is retained only for
semantic parity/residual comparison. New module:
`phase2_validation/x369_native_source_address.py`.


## Training dashboard and grokking diagnosis

Round 26 has a generated dashboard snapshot under
`receipts/x369_dashboard_round26/`. It records the accepted six-domain
receipt as an authoritative JSONL event, a machine-readable snapshot, and a
static HTML view. With only one trajectory point it reports
`insufficient_trajectory`; it does not call the current 37.3264% dev score a
grokking event.

Generate a later snapshot with:

```bash
PYTHONPATH=. python -m phase2_validation.x369_training_dashboard \
  --receipt receipts/x369_round26_six_domain_receipt.json \
  --history receipts/x369_dashboard_history.jsonl \
  --output-dir receipts/x369_dashboard_round26
```

The core path has no third-party dependency. `--tensorboard` adds scalar
events when PyTorch TensorBoard is installed; `--wandb-project NAME` adds a
W&B projection when `wandb` is installed. The next campaign must append fixed-
step dev and all-six-heldout points for at least three seeds before making a
delayed-generalisation claim.


## Geometric trace instrumentation

The first real CPU replay trace is emitted by `x369_geometric_trace.py`. It
creates the DuckDB tables `trace_runs`, `trace_steps`, `carrier_patches`,
`phase_transports`, `rule_events`, and `readouts`, then exports a queried
viewer slice. Token logits and attention remain explicitly `not_emitted`
because the resident CPU oracle does not produce them.

Run it with the existing ITIR-suite environment:

```bash
PYTHONPATH=phase2_validation \
  /home/c/Documents/code/ITIR-suite/.venv/bin/python \
  phase2_validation/x369_geometric_trace.py \
  --db phase2_validation/receipts/x369_geometric_trace.duckdb \
  --view-json phase2_validation/receipts/x369_geometric_trace.json
```

Open `receipts/x369_geometric_trace_demo/index.html` through a local HTTP
server. It loads the JSON slice queried from DuckDB and has no embedded demo
records.


## Token and routing inspection

The dashboard also accepts a read-only token inspection stream. The stream is
JSON containing either an array of step records or an object with a `steps`
array. A step may provide `logits` plus `token_labels`, precomputed `topk`,
and either an `attention` or X369 `routing` matrix:

```json
[
  {
    "position": 12,
    "input_token": "the",
    "target_token": "red",
    "predicted_token": "blue",
    "logits": [0.1, 2.4, 1.7],
    "token_labels": ["red", "blue", "green"],
    "routing": [[0.1, 0.9], [0.8, 0.2]],
    "query_tokens": ["the", "red"],
    "key_tokens": ["the", "red"]
  }
]
```

Generate the combined dashboard with:

```bash
PYTHONPATH=. python -m phase2_validation.x369_training_dashboard \
  --receipt receipts/x369_round26_six_domain_receipt.json \
  --inspection runs/token_inspection.json \
  --top-k 8 \
  --output-dir receipts/x369_dashboard_latest
```

The inspector reports top-k token probability, logit margin, entropy, target
agreement, candidate/residual fields, and an attention/routing heatmap. It does
not infer attention from text continuations. Current Round 26 receipts emit
sample continuations but no logits or matrices, so those fields correctly show
`not emitted` until the evaluator exports them.
