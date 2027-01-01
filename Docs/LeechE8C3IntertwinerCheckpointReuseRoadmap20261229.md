# Leech-LILA ↔ E₈/C₃ Intertwiner Reuse Roadmap

**Date:** 2026-12-29  
**Repository owner:** `chboishabba/DASHIg`  
**Status:** correspondence audit and implementation roadmap; no learned-neural equivalence is promoted.

## Executive decision

The packed balanced-ternary/E₈/C₃ architecture has a genuine correspondence with the existing Leech-LILA work, but it is an adapter-level correspondence, not an identity of models.

The existing Leech-LILA implementation already provides:

- a frozen 24-dimensional blockwise Q/K transform;
- a resonance loss and resonance readout;
- history/KV-cache-aware inference;
- activation capture and lossless 24-channel transport experiments;
- checkpoints containing model, optimizer, scheduler, loss, step, and config state.

The new architecture provides a different carrier and transport layer:

- (10 \cdot 3^9 + 54 = 196,884) packed state slots;
- the fine sector `(5·2) × 3^9`, plus the coarse sector `(3×2) × 3^2`; `5·2` is an action/chart factor, not ten independent antipodal banks;
- an explicit 54-slot control/hub sector;
- an E₈ nearest-point seam;
- a separate C₃ phase alphabet and commuting/cancellation seam;
- typed fibre pulling, residual retention, and same-object transport obligations.

The correct next move is therefore:

1. reuse the trained Leech checkpoints as frozen teachers and probe sources;
2. extract real tensors and route/history traces;
3. construct and measure an explicit adapter into the new carrier;
4. promote only an adapter with a measured round-trip/parity/logit contract;
5. train a packed student only after the frozen-checkpoint probe is informative.

## What corresponds

### 1. The 24D block is the shared seam

`LeechTransformer/models/model.py` applies the same frozen 24×24 orthogonal kernel to blockwise Q and K coordinates. The new carrier naturally groups three 8D E₈ charts inside each 24D block:

[
24 = 3 \cdot 8.
]

That arithmetic identifies a candidate decomposition, not an isometry. The adapter must provide an explicit map (T: \mathbb{R}^{24}\to E_8^3), record its residual, and test whether the map preserves the action actually used by the checkpoint.

### 2. Resonance is a probe, not the packed state

Leech-LILA's `LeechResonanceLoss` and `DreamDecoder` provide useful observables for selecting and auditing states. They do not by themselves prove:

- balanced-ternary closure;
- 240-root E₈ quantization;
- C₃ phase equivariance;
- ten-bank antipodal transport;
- Griess multiplication;
- or a trained-model intertwiner.

They should be reused as measurements during the adapter probe.

### 3. History and transport already have formal owners

The existing `dashi_agda` formal lane contains:

- `DASHI.Reasoning.LeechSignedHistoryExpertBidiExact`;
- `DASHI.Unified.LeechQualityGuardTOEBridgeExact`;
- `DASHI.Reasoning.LeechQualityGateTeacherErasureExact`;
- `DASHI.Reasoning.LeechLayerErrorTransportExact`;
- `DASHI.Core.ApproximateIntertwinerCompositionExact`;
- `DASHI.Reasoning.LeechE8PriorStrataBidiExact`.

These are reusable contracts for signed history, guarded replay, conditional error transport, and approximate intertwiner composition. They explicitly do **not** currently certify a PyTorch-to-Agda tensor correspondence or learned E₈/Leech quality.

## What does not correspond automatically

1. The current Leech kernel is documented in the implementation as a QR PoC basis, not a literal enumeration of Leech minimal vectors. Do not call the existing Q/K matrix a proved Leech lattice action without a separate source and numerical audit.

2. The 24D-to-three-8D split is not a proved E₈ isometry. A dimension match is not a same-object weld.

3. (10\cdot3^9+54=196,884) is a carrier-size design choice and an important Monster/Griess-related count, but it does not make the runtime state a Griess algebra or a Monster representation.

4. Signed balanced trits ({-1,0,+1}) and C₃ phases ({0,1,\zeta,\zeta^2}) are different alphabets. They require separate encoders, actions, and receipts.

5. The visual fibre renderer is an algebraic lookup/intertwiner demo, not conventional ray tracing, and not evidence of a trained vision model.

6. A finite formal theorem about a carrier or transport chart does not establish neural quality, safety, semantic stability, or a distributed speedup.

## Checkpoint reuse protocol

Existing Leech-LILA checkpoints are reusable, but initially as immutable teacher/probe inputs rather than as direct weights for the packed model.

### Step R0 — inventory and provenance

For every checkpoint, record:

- exact download URL and source repository;
- SHA-256 of the downloaded file;
- checkpoint step, validation loss, model config, tokenizer identity, and dtype;
- whether optimizer and scheduler state are present;
- original-author attribution: Anatolii Kornienko / Leech-LILA, DOI 10.5281/zenodo.18784424.

Do not copy checkpoint binaries into DASHIg unless licensing, storage, and provenance are explicitly handled. The current LeechTransformer README already links the 122K, 157K, 200K, 300K, 330K, and 340K checkpoints.

### Step R1 — CPU-first tensor capture

Reuse `LeechTransformer/scripts/capture_activations.py` with a fixed prompt suite and CPU inference first. Capture:

- block outputs;
- attention outputs;
- FFN outputs;
- final-normalized hidden states;
- Q/K/V-derived 24D blocks where the capture hook is extended;
- generated token sequence and checkpoint metadata.

The existing host's unsupported GPU failure history means a GPU run must be a separate, explicitly validated comparison, not the first source of truth.

### Step R2 — fit an explicit adapter

Construct an adapter with named components:

[
\text{Leech tensor}
\to \text{24D block chart}
\to 3\times E_8\text{ candidate blocks}
\to \text{balanced-trit / phase projections}
\to \text{10-bank + 54-hub state}.
]

The adapter must export:

- source object ID and checkpoint hash;
- target carrier revision;
- chart/action identifiers;
- quantization residuals;
- E₈ decode residuals;
- antipodal and C₃ commutation residuals;
- retained history/residual bytes;
- inverse/reconstruction status.

No `refl` alias or cardinality equality is an acceptable substitute for this manifest.

### Step R3 — frozen teacher parity gate

Compare the original checkpoint against the adapted/reconstructed path on held-out prompts:

- token-level logits: max error, mean error, KL, and cross-entropy delta;
- generated tokens under deterministic decoding;
- hidden-state reconstruction error per layer;
- resonance/stable-rank/condition-number observables;
- adapter throughput, memory, and packing cost;
- history/KV-cache continuity across incremental decoding.

The adapter is admitted only if the thresholds are declared before measurement and the complete source/target manifest is retained. Otherwise the checkpoint remains a teacher-only comparator.

### Step R4 — student promotion

Only after R3 passes should we train:

1. a frozen-checkpoint adapter;
2. a small packed student with the adapter initialized from R3;
3. a teacher-distilled packed student;
4. a fully trained packed model, if the adapter remains useful.

Every stage needs a matched non-geometric control and the existing DASHI timing/quality report surface.

## Roadmap phases and deliverables

### Phase 2A — correspondence audit (**this PR: complete**)

- record the 24D ↔ (3\times E_8) candidate seam;
- separate signed trits from C₃ phases;
- identify checkpoint reuse as teacher/probe reuse;
- preserve Leech-LILA and DASHI ownership;
- record formal boundaries and non-claims.

### Phase 2B — checkpoint probe (**next implementation cut**)

Deliverables:

- `phase2_validation/leech_checkpoint_manifest.py`;
- `phase2_validation/leech_checkpoint_intertwiner_probe.py`;
- `phase2_validation/checkpoint_intertwiner_report.py`;
- deterministic prompt suite and tensor-capture manifest;
- CPU-first report for one public checkpoint, then the best available checkpoint;
- no checkpoint binary committed to DASHIg.

Acceptance:

- exact source hash and model config;
- real captured tensors;
- explicit adapter matrix/chart;
- residual and parity tables;
- original-vs-adapted logits/CE/KL;
- fail-closed status if any same-object field is absent.

### Phase 2C — adapter and runtime comparison

Deliverables:

- packed-state adapter;
- E₈/C₃/antipodal action tests;
- no-history-loss and versioned residual transport;
- wgpu/WASM demonstration connected to an actual captured checkpoint or a clearly synthetic fixture;
- matched dense/Leech/packed controls.

Acceptance:

- no synthetic fixture is reported as checkpoint evidence;
- checkpoint quality does not regress beyond the predeclared gate;
- total useful tokens/s includes encode, transport, decode, and synchronization costs.

### Phase 3 — formal handoff to `dashi_agda`

Deliverables:

- source/target carrier records;
- same-object checkpoint manifest record;
- explicit approximate-intertwiner residual;
- proof that residuals compose through the existing approximate-intertwiner owner;
- separate proof obligations for E₈ root membership, C₃ action, antipodal action, and history transport.

The existing `E8RootEnumeration` lane still records missing membership, parity, duplicate-freedom, and completeness witnesses. The 240-root CPU test in the WASM demo must not be reported as an Agda-kernel closure.

### Phase 4 — trained packed student

Only if Phase 2C passes:

- initialize from the checkpoint adapter;
- train with teacher logits plus task loss;
- compare against a capacity-matched non-geometric packed model;
- measure quality, active state, memory, throughput, and stability;
- publish a checkpoint only with a complete model/config/tokenizer/optimizer manifest.

## Immediate max-cut

1. Do R0/R1 on one existing Leech checkpoint.
2. Add the 24D-to-(3\times8D) adapter as a measured candidate, not an assertion.
3. Derive the 10-bank chart and 54-hub from declared summaries; do not silently invent hidden state.
4. Run the frozen-teacher parity gate.
5. Reuse the existing approximate-intertwiner and signed-history formal owners only after the runtime manifest exists.
6. Keep the original Phase 2 grokking ladder, neutral baseline, and LILA log adapters active; this new lane supplements them and does not replace their empirical obligations.

## Attribution and safety boundary

Original Leech-LILA model and checkpoint work remains attributed to Anatolii Kornienko and its cited DOI. The DASHI adapter, carrier contracts, checkpoint audit, and formal transport receipts are new DASHI work. Existing E₈, Leech, Monster, 369, codec, and formal owners remain credited in their canonical repositories.

This document does not claim that the architecture is already a trained VTT, ImageNet, YOLO, Nemotron, Griess, Monster, or Leech-equivalent model. It defines the shortest testable route to determine which parts can actually be reused.


## Existing X369 resident-token-stream performance evidence

The checkpoint-reuse plan must include the already-pushed resident-token-stream lane, rather than treating Leech-LILA as the only performance source. The authoritative reported heads are:

- dashiCORE 096fd29;
- LeechTransformer c701cd4;
- branch research/x369-resident-token-stream-20261217.

The reported validation surface is **92/92 Rust x369 unit tests passing**, with gpu_fibre_readout_parity: true, and all five X369 Agda formalism owners replaying successfully under Agda 2.9.

The throughput figures must remain separately labelled:

| Lane | Reported result | Interpretation |
|---|---:|---|
| GPU training kernel | **32.49M tok/s** | Device-side training throughput; not autoregressive generation |
| End-to-end training wall | **2.92M tok/s** | Whole run across 91,979 matrices, including wall overhead |
| 128-step generation | **6,436 tok/s** | Current relevant resident-stream generation result; mean_unique_tokens = 68.25 / 128 |
| Compositional corpus | **49.21M transitions** | Six-domain corpus, including **5.21M** from dashiTRADE |

The corresponding quality receipts are dev_exact = 37.33% (up to 38.20% on the five-domain base), heldout_qa_denoise = 53.40%, heldout_tinystories = 26.67%, heldout_agda = 23.94%, heldout_openmath = 20.99%, heldout_lean = 19.15%, and heldout_trade = 15.14%. Verifier RL reports 72 quotient updates, 3 tag-6 residual steers, and 24/24 post-tag-7 first-token hits without overwriting compositional matrices.

This changes the reuse priority: the X369 resident stream is the high-throughput runtime target and should be compared against the Leech checkpoint path. The Leech checkpoint is still a frozen teacher/probe source; the resident stream is not evidence that a Leech checkpoint has already been transplanted into the packed carrier.

The remaining performance deliverables are:

1. train the tag = 240u F3TernaryAddressBank over multiple epochs and the full 49.21M-transition corpus;
2. close post_gpu_solved from 0/24 by halting at newline/EOS or stepping interactively against Lean/Agda;
3. isolate and commit the Agda 2.9 fixes plus the transitive MoonshineEarn scope repair;
4. run the 30–60 minute supervised KWin-lease campaign and connect the SLR incidence target panel and reciprocal FlyStudent benchmarks.

Until those are complete, **6,436 tok/s generation** is the resident-stream result to use for apples-to-apples serving comparisons; **32.49M tok/s** remains a training-kernel result.


## Application programs from the Nemotron/Dory/LoopedWSP design document

The source document contains several downstream programs beyond the Leech checkpoint adapter. They are now recorded as a separate application track rather than being silently treated as completed by the carrier demo.

| Program | Intended reuse of the carrier | Current status |
|---|---|---|
| Dory/Nemotron looped decoder | Replace or augment loop-conditioning with compiled E8/X369 actions; reserve algorithmic heads; clamp recurrent state between loops; distil 16→4→1 or 4→2→1 loops | Design only |
| LoopedWSP hybrid heads | Run exact counters, BFS, arithmetic, constraint, syntax, and type-checking heads beside learned heads through one typed recurrent ABI | Design only |
| WebGPU/WASM Griess runtime | Resident packed state, E8 Voronoi seam, SWAR ternary/C3 operators, browser compute and render loop | Synthetic/demo surface; checkpoint attachment still required |
| Streaming VTT | 8/16-band audio front-end, E8 quantisation, CTC/subword readout, streaming state retention, depth-ladder distillation | Design only; requires real audio training/evaluation |
| ImageNet classifier | Patch/fibre input, multi-scale fine-sector processing, 1,000-class readout | Design only; requires real dataset and accuracy benchmark |
| YOLO-style vision head | Multi-scale spatial readout, objectness/class logits, box-offset decoding, temporal state retention | Design only; requires real detection training/evaluation |
| Algebraic renderer | Antipodal-five over the 27-cube, 27→27²→27³ fibre pulling, C3 phase cancellation, camera/light action through the coarse sector | Synthetic renderer concept; not evidence of a trained vision or physical ray-tracing system |

The corrected carrier interpretation applies to all of these programs:

- fine sector: (5·2) × 3^9;
- coarse sector: (3×2) × 3^2;
- 5·2 is the action/chart factor behind the antipodal-five construction, not ten literal banks;
- the two C3-conjugate sheets and retained fibre/residual history must remain explicit.

### Application-track acceptance gates

No application is promoted from design to implementation until the shared carrier gate is paid:

1. a real source/target manifest and matched-node layout;
2. explicit action tables for the fine and coarse sectors;
3. CPU reference and packed GPU parity;
4. same-object C3/zeta phase transport and retained residual/history;
5. a real dataset-specific head and metric;
6. a dense/non-geometric control;
7. end-to-end wall-time measurements, not kernel-only rates.

The intended order is:

1. finish the Leech/X369 checkpoint adapter and parity gate;
2. expose a stable recurrent-head ABI;
3. implement Dory/LoopedWSP algorithmic heads;
4. implement one real streaming audio task;
5. implement one real vision classification task;
6. implement detection and algebraic rendering as separate consumers.

The source document claims such as >100× real-time, <0.8 ms webcam inference, and 120+ FPS remain hypotheses until reproduced with real inputs, complete wall timing, and quality metrics.


## Implementation cut completed

The first executable application cut is now present under phase2_validation:

- x369_application_runtime.py: dependency-free CPU oracle with the corrected fine/coarse layout, explicit action tables, SWAR packing, C3 phases, recurrent pull/clamp, algorithmic-head ABI, VTT/ImageNet/YOLO interfaces, renderer sampler, and checkpoint manifest;
- x369_application.wgsl: matching packed kernel using the same (5·2)×3^9 + (3×2)×3^2 coordinate model;
- test_x369_application_runtime.py: five standard-library tests for dimensions, packing, C3 cancellation, action pull, and renderer phase output.

This closes the shared runtime/API implementation gate. It does not close learned application quality: the prototype heads still require real exported weights, real datasets, dense controls, and end-to-end metrics.


## Resident finite-state learner cut

The max-cut learner is now implemented as a finite quotient/intertwiner acquisition path:

1. recurrent carrier pull under the explicit fine/coarse action tables;
2. exact observation/target evaluation;
3. residual-credit increment for failed candidates;
4. atomic candidate elimination;
5. promotion when one candidate survives;
6. reuse of the promoted transition rule on later resident steps.

The CPU oracle is in phase2_validation/x369_application_runtime.py, with standard-library coverage in test_x369_application_runtime.py. The storage-buffer WGSL candidate/reduction ABI is in x369_resident_learner.wgsl. It uses packed carrier state, compact rule records, credit masks, an observation ring, and a deterministic final promotion pass; it does not introduce Adam/AdamW state or a dense optimizer. The explicit per-observation WGSL carrier-update dispatch and CPU trace-parity receipt remain open.

This closes the CPU learner implementation cut. The remaining work is the WGSL state-update/parity weld, runtime admission on both native RADV and Chrome WebGPU, then real checkpoint/corpus observations and quality receipts.
