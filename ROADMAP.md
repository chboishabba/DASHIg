# ML Roadmap

## Summary

This repo is pursuing a comparative machine-learning program rather than a single isolated grokking result. The guiding question is how useful structure and symmetry arise in learning systems, and which route produces the clearest, fastest, and most transferable behavior:

- discovered via compression-driven dynamics
- injected as an architectural prior
- analyzed through observer/entropy geometry

The current active result is the grokking time-rescaling law, but Phase 1 ownership now lives upstream in `../dashifine`. This repo starts from Phase 2: external validation and comparison, with `LeechTransformer/` as the main second-architecture candidate and `../dashi_agda` carrying the separate broader formalism track.

## Program Tracks

### 1. Compression-First Learning

This is the main DASHI-facing track. It uses grokking experiments and related learners to test whether stable structure emerges from learning dynamics rather than from hard-coded symmetry.

Primary baseline ownership:

- `../dashifine` for the Phase 1 law and its local reproduction artifacts
- `../dashi_agda` for the broader formal framing beyond the benchmark layer

Current concrete assets:

- `26_grok_critical_scan.py`
- `26_grok_sweep_adaptive.py`
- `26_grok_sweep_adaptive_spv2.py`
- `GROKKING_TIME_RESCALING_NOTE.md`

Core benchmark:

- time-to-generalization
- trajectory shape under time normalization
- representation/geometry diagnostics after the law is stable

### 2. Architectural-Prior Learning

This track uses explicit geometric priors as a comparison point for compression-first discovery. The current concrete instance is `LeechTransformer/`, which builds Leech-lattice structure directly into the model.

Question:

- what is gained or lost when symmetry is injected architecturally instead of discovered dynamically?

### 3. Observer / Entropy Geometry

This track uses `cognitive-observer-simulation/` to study entropy scaling, phase transitions, and representational geometry in an analytical simulation setting.

Question:

- can entropy/phase-transition analyses help interpret or compare the structures found in the learning tracks?

## Phase Order

### Phase 1. Lock the Grokking Law

Goal:

- treat the current flagship empirical law as the accepted upstream baseline for this repo.

Primary owner:

- `../dashifine`

Required inputs into this repo:

- baseline `t50` extraction
- shared-onset fit summary
- logistic post-onset fit summary
- comparison of `t50` vs `t95`

### Phase 2. External Validation

Goal:

- test whether the law survives outside the original setup and whether the LeechTransformer mechanism can be translated into a defensible second-architecture comparison against the DASHI baseline.

Highest-value checks:

- second architecture via `LeechTransformer/`
- neutral industry-standard baseline
- second optimizer
- closely related task

This is the main job of this repo. External validation matters more than expanding interpretations before the law is tested elsewhere.

Current Phase 2 reading:

- the translated Leech modular classifier clearly solves the task
- logistic growth still fits better than Gompertz in the current Leech runs
- the shared normalized onset moves substantially earlier than the baseline (`~0.325` vs `~0.8055`)
- the inverse-weight-decay timing screen is much noisier than in the baseline
- the first `lambda_geo = 0` prelim on `wd = 0.22, 0.30` does not restore the baseline law:
  - `shared_c ≈ 0.389`
  - fixed logistic MSE `≈ 0.0292`
  - fitted logistic MSE `≈ 0.0238`
  - both points still grok cleanly
- the neutral plain-transformer prelim on the same slice also groks cleanly:
  - `shared_c ≈ 0.340`
  - fixed logistic MSE `≈ 0.0228`
  - fitted logistic MSE `≈ 0.0223`
  - it is in the same broad timing regime as the Leech prelim, not an obviously dominated baseline

Important boundary on that prelim:

- the apparent `t95 ~ 1 / wd` `R^2 = 1.0` is from only two points and should not be treated as evidence of a clean recovered screen

So the immediate next step is still not "run longer" and not yet "change optimizer/task". The `lambda_geo = 0` prelim suggests resonance penalty alone is not the whole story, and the neutral baseline prelim means there is not yet a strong case that Leech is uniquely faster than standard architectures on this slice. The next discriminating check is therefore:

- `lambda_geo = 1e-3` prelim on the same representative band

Sub-phase ordering inside Phase 2:

1. Architecture ablation first:
   - `lambda_geo = 0`
   - `lambda_geo = 1e-3`
   - `lambda_geo = 1e-2` control
2. Neutral standard baseline on the same modular benchmark surface:
   - plain small transformer or MLP
   - same task, split, optimizer family, and report surface
3. Use the three representative-band prelims (`lambda_geo = 0`, `lambda_geo = 1e-3`, plain baseline) to decide whether the full overnight ladder is justified before spending that runtime.
4. Second optimizer after at least one Leech or standard-baseline result looks scientifically comparable.
5. Closely related task after that.

Additional external signals now on the table from `SPUTNIKAI/sovereign-lila-e8#3`:

- continued pretraining on a larger corpus reportedly lowers stable rank further while increasing condition numbers, and the transcribed `345k` -> `400k` table suggests that trend is still continuing rather than plateauing
- an anecdotal "horror phase" appears in E8 but not Leech
- unsupported GPU-path garbage output appears alongside normal CPU inference, which should currently be treated as a runtime issue rather than a semantic result
- the extracted GPU wrapper can start but still triggers the known KFD-reset / black-screen failure class after roughly `15` to `30` minutes on this host

These do not change the current ordering. They do change what should be measured once raw external logs are in hand:

- representation compression under domain shift
- whether semantic-quality transitions align with derivative-transition timing
- whether geometric priors reduce the occupancy of bad intermediate modes
- whether any claimed semantic effect survives CPU-vs-GPU and supported-vs-unsupported runtime checks
- whether a candidate GPU lane is operationally stable enough to be trusted for unattended experiments at all

### Phase 3. Cross-Paradigm Comparison

Goal:

- compare the upstream compression-first baseline against architectural priors using a shared reporting surface.

Primary comparator:

- `LeechTransformer/`

Required comparison step:

- translate the LeechTransformer mechanism into an apples-to-apples test surface against the DASHI baseline rather than comparing raw repositories at face value

Shared comparison axes:

- relative speedup against a neutral standard baseline
- time-to-generalization
- trajectory-law stability
- onset fraction / growth-factor stability
- representation geometry
- training stability / sensitivity

### Phase 4. Geometry and Mechanism

Goal:

- study why the law appears, without replacing the law itself with interpretation.

Work in this phase:

- geometry-after-grok analysis
- metastable-escape interpretation checks
- observer/entropy analyses as interpretive tools
- external stable-rank / condition-number alignment against transition timing
- bad-intermediate-mode / shadow-structure checks using checkpointed samples or audits
- inference-path robustness checks so runtime artifacts are not mistaken for model geometry
- host-stability checks for GPU lanes that appear to work initially but later trigger KFD-reset failures

Rule:

- mechanism remains secondary to empirical validation until Phase 2 is completed
- if Leech preserves growth-family evidence but shifts onset/shape, document that as partial transfer rather than forcing a binary success/failure reading

### Phase 5. Return to Broader DASHI Formalism

Goal:

- hand validated ML findings back to the broader DASHI formalism effort.

Primary owner:

- `../dashi_agda`

Deferred topics:

- formalism write-up
- prime-based learners beyond the current benchmark layer
- broader geometry/physics closure agenda

## Current Defaults

- flagship empirical claim: shared-onset logistic law under `t50` normalization
- immediate next scientific step in this repo: finish the `lambda_geo = 1e-3` representative-band Leech prelim, then compare it against the existing `lambda_geo = 0`, `lambda_geo = 1e-2`, and plain-baseline readouts before making strong external claims about relative speedups
- mechanism status: metastable delayed plateau is interpretation, not flagship claim
- external semantic-stability anecdotes are hypothesis-generating evidence only until tied to raw logs, checkpoints, and the shared timing surface
- unsupported GPU-path corruption is not model evidence by default
- a GPU lane that triggers black-screen KFD resets is not a valid default compute surface even if it begins executing the workload
- roadmap audience: internal research planning for this repo and its embedded comparison projects


## 11 November 2026 — prior executed Leech-vs-plain baseline for the LILA handoff

This repository already executed **the architectural-prior comparison
requested again in the LeechTransformer research discussion**. It is
the source owner and should not be counted as a newly missing
implementation in that project's roadmap.

Actual source artifacts:
- `leech_arch_ablation_prelim/mul_adamw_lambda_0/scan.csv`
  for the translated Leech modular model;
- `plain_baseline_prelim/scan.csv` for the neutral standard transformer;
- `derivative_comparison_prelim.csv` for normalized trajectory
  derivatives; and `COMPACTIFIED_CONTEXT.md` for interpretation.

**Measured 2-WD/1-seed result:** modular multiplication mod 97,
30% train split, 192 hidden features, 8 heads, 2 layers,
AdamW LR 0.001; weight decay 0.22 and 0.30. At
`lambda_geo=0`, Leech had `t50=5060/6220`,
`t95=5500/12500`, final test losses
`0.010609/0.011186`; plain transformer
`t50=4520/8320`, `t95=6900/9300`,
final test losses `0.005975/0.010468`.
Both models achieved 100% test accuracy. Mixed onset
ordering and similar derivative patterns provide no
consistent Leech superiority on these two cases.
This does **not** falsify or reproduce Kornienko's
original TinyStories BPC/compression claim.

Next *unpaid* experimental work is **not** to invent
another modular comparison harness. Reuse the current
data, logs, and control architecture for
`lambda_geo=1e-3`, `lambda_geo=1e-2`,
multiple random seeds and a shared-attention
implementation gauge/identity-control arm.
Then report separately an original-author
TinyStories/BPC metric-faithful reproduction
in LeechTransformer (if source datasets/checkpoints
are available). This repo's `LeechSelfAttention`
and plain `nn.MultiheadAttention` are different
implementation families, so their relative timings
are architectural comparisons, not a pure isolated
causal geometry ablation.

The original dense LILA GPU 200-step trainer and
C2 quality probes now belong to LeechTransformer PR #4
and must not overwrite this prior local empirical
result. This cross-project correction does not claim
any newly run benchmark.


## 11 November 2026 — grokking ownership and LILA integration correction

The original **dashifine Phase 1** result is already a source-documented
7-weight-decay (0.20–0.40) p=97 delayed-generalisation empirical
trajectory: `t/t50` rise collapse, fitted shared normalized onset
`t0≈0.8055*t50`, shared post-onset logistic MSE ≈0.000360
versus per-run onset ≈0.000351. The empirical law is an
established **observational baseline** for this programme; the proposed
slow-manifold/metastability/inverse-`wd` mechanism and universality
are **not** established neural theorems.

This repository's **Phase 2 tests already executed** a translated
Leech architecture (`lambda_geo=0`) and neutral plain transformer
on the same p=97 modular multiplication task, weight decays 0.22/0.30,
seed 0 and 30% training examples. Both reached 100% test accuracy.
Leech `t50=5060/6220` versus plain `4520/8320`;
Leech `t95=5500/12500` versus plain `6900/9300`.
There is no consistent Leech timing dominance. Normalized onset
`c≈0.3893` Leech zero-geometry vs `c≈0.3397` plain;
initial Leech `c≈0.3254` versus upstream `c≈0.8055`.
Original saved FFT did not isolate a unique Leech spike signature;
derivative peaks about `1.069` Leech and `1.271` plain (n=2 each).

**Exact next phase/deliverables without rediscovering old runs:**

1. Complete **`lambda_geo=1e-3` and `1e-2`** on the existing
   `29_leech_arch_ablation_prelim.py` family and 0.22/0.30 band.
2. Make a same-architecture shared-Q/K orthogonal on/off negative
   control, holding architecture/parameter initialisation, token data,
   optimizer and activation semantics constant. Existing Leech-vs-plain
   MHA comparisons do not isolate geometry causally.
3. Broaden seeds, weight decays, optimiser and related tasks only
   after the small controlled ablation answers whether the
   geometric penalty influences trajectory shape/timing.
4. Use existing `35–38_lila_*` log adapters to join the
   original LILA checkpoint and phase-200 GPU-native training traces,
   separate from previously reported 340K–400K upstream logs.
5. Coordinate with LeechTransformer's independent heldout geometry
   and LLM-guided neuron-steering programme; measure steering effects
   across memorisation, onset, generalisation rise and late phases,
   with predeclared external evaluation and random/equal-norm controls.
6. Return any reproducible carrier/action facts to the actual
   E8→369, dialectic/trialectic and ternary pants source owners in
   `dashi_agda`; formal finite carriers do not imply a
   learned-neural mechanism or smooth gluing result.

**Status:** Phase 1 empirical reference **DONE in tested regime**;
Phase 2 translated Leech/plain two-setting prelim **DONE**;
nonzero-`lambda_geo`, same-architecture causal geometry,
independent LM heldout/timing, LLM steering and original
Agda learned-carrier correspondence remain **OPEN**.
No new GPU experiment, ablation or grokking theorem is claimed
by this roadmap-only update.


## 11 November 2026 — formal-first learning efficiency and original Sophontic/AdamW handoff

The originally intended Leech/LILA claim concerns
**faster learning/generalisation, fewer genuinely
active neurons or FLOPs, better compression and
quality at fixed resource budget**. Final modular
test accuracy 100% for both translated Leech
and plain baseline does not decide this. Existing
`t50,t95` evidence on WD .22/.30 remains mixed.
Measure predeclared right-censored time to
heldout-quality threshold, per-token active units,
actual FLOPs, memory, throughput and whole
model bits. Same-task multi-seed timing and
same-attention-implementation controlled
geometry on/off are still open.

An authoritative **formal-first complete-system
ledger** is now in
`chboishabba/dashi_agda/Docs/LILAWholeSystemLearningEfficiencySophonticAdamWFormalMaxCut20261111.md`.
Reuse `GrokkingOperatorContract`, `GrokkingCOLBridge`,
`DASHIgGrokkingEmpiricalBridgeExact`,
`GrokkingCircuitTemporalAlignmentExact`,
`FullLearningStateFutureQuotientExact`,
`GrokkingInvariantSubspaceSelectionExact`,
and model-specific PR #1094/#1095/#1265
Sophontic paired intervention, Weyl and
forward-only Dust donors. The missing source
bridge is actual complete-state AdamW
(weights, moments, RNG, data schedule)
plus real `lambda_geo` loss and original
source model tensor semantics, then an
admissible time-to-quality/resources Pareto
comparison and stage-aligned paired neural
steering experiment.

No new simulation or hardware benchmark is
claimed by this roadmap change. The existing
translated Leech/plain preliminary experiments
and dashifine seven-setting grokking law remain
prior evidence, not new deliverables.


## 29 December 2026 — Leech-LILA ↔ E₈/C₃ intertwiner reuse cut

The new correspondence audit is recorded in
`Docs/LeechE8C3IntertwinerCheckpointReuseRoadmap20261229.md`.

The conclusion is adapter-level correspondence, not model identity:

- Leech-LILA contributes the real 24D frozen Q/K path, resonance observables,
  checkpoint format, activation capture, and lossless 24-channel transport work.
- The E₈/C₃ carrier contributes explicit fibre addresses, the fine/coarse sector chart,
  a 54-slot control sector, phase separation, and residual-carrying transport.
- The current Leech kernel implementation is a QR PoC basis; it must not be
  silently promoted to a literal Leech-lattice action.
- Existing checkpoints are reusable first as frozen teachers/probe sources.
  Direct transplant into the packed carrier is not currently justified.
- The immediate next cut is CPU-first checkpoint capture, an explicit
  24D-to-`3×8D` adapter, and a frozen-teacher logit/hidden-state parity gate.

This supplements rather than replaces the existing Phase 2 grokking,
neutral-baseline, lambda-geometry, LILA-log, and GPU-stability obligations.
Formal handoff remains downstream in `dashi_agda`; the existing Agda Leech
and approximate-intertwiner owners are reusable only once a same-object runtime
manifest exists.


## 29 December 2026 — X369 resident-token-stream performance evidence

The Leech-LILA checkpoint reuse lane is now cross-referenced against the already-pushed X369 resident-token-stream work:

- dashiCORE 096fd29
- LeechTransformer c701cd4
- research/x369-resident-token-stream-20261217

This lane has 92/92 Rust x369 unit tests passing, gpu_fibre_readout_parity: true, and successful Agda 2.9 replay of the five X369 formalism owners.

Keep its performance numbers semantically separate:

- **32.49M tok/s** GPU training kernel throughput;
- **2.92M tok/s** end-to-end training wall throughput across 91,979 matrices;
- **6,436 tok/s** 128-step generation (mean_unique_tokens = 68.25 / 128);
- **49.21M transitions**, including 5.21M dashiTRADE transitions.

The 6,436 tok/s number is the current useful generation/serving comparator. The 32.49M number must not be reported as generation throughput. The X369 lane becomes the resident-stream runtime target for Phase 2C, while Leech checkpoints remain frozen teachers/probe inputs until an explicit adapter and parity manifest exists.

Open performance work is full-corpus/multi-epoch training of the 240u address bank, verifier halting/interactive proof closure (post_gpu_solved is still 0/24), isolated Agda 2.9/MoonshineEarn repair, and the supervised KWin-lease H3/H6 campaign.


## 29 December 2026 — downstream application program track

The original Nemotron/Dory/LoopedWSP design document contains downstream programs distinct from the Leech/X369 carrier and checkpoint-adapter work:

- Dory/Nemotron looped-decoder integration;
- compiled LoopedWSP algorithmic heads;
- a WebGPU/WASM resident Griess runtime;
- streaming VTT/audio;
- ImageNet classification;
- YOLO-style detection;
- an algebraic renderer based on antipodal-five, recursive fibre pulling, and C3 phase cancellation.

These are now tracked as downstream application programs, not as completed results. Their shared carrier is the corrected fine/coarse decomposition:

- (5·2) × 3^9 fine sector;
- (3×2) × 3^2 coarse sector;
- explicit C3-conjugate sheets and retained fibre/residual history.

The application order is: checkpoint adapter and parity, recurrent-head ABI, Dory/LoopedWSP heads, one real audio task, one real vision task, then detection and rendering. Performance claims in the source document remain unverified until real end-to-end measurements and task metrics exist.


## 29 December 2026 — executable downstream application cut

The first executable cut now lives in phase2_validation:

- corrected fine/coarse carrier oracle;
- explicit action tables and antipodal-five fibre pull;
- packed balanced-trit and C3 phase primitives;
- recurrent state-clamp loop;
- compiled Dory/LoopedWSP head ABI;
- VTT, ImageNet-1K, and YOLO-style inference interfaces;
- algebraic renderer sampler;
- matching WGSL kernel;
- standard-library regression tests.

This completes the shared runtime and consumer API layer. It does not claim trained VTT/ImageNet/YOLO weights, dataset accuracy, or the source document's throughput claims. Those remain the next empirical cut after checkpoint export and real-data training.


## 29 December 2026 — resident finite-state learner implemented

The missing learner cut is now implemented. It is a resident quotient/intertwiner acquisition loop, not classical dense optimizer training:

- recurrent fine/coarse carrier pull;
- exact observation check;
- residual-credit mutation;
- candidate elimination;
- unique-rule promotion;
- reuse of the promoted rule.

The CPU semantic oracle and six standard-library tests are in phase2_validation. The WGSL storage-buffer ABI now has correct packed-trit/sign/destination handling, retained elimination, and a deterministic final promotion pass. Its per-observation recurrent pull still requires the explicit state-update dispatch before the candidate pass; native RADV/Chrome execution and full GPU learner parity remain empirical verification steps.


## 2026-12-30 — resident learner source-boundary audit

The resident learner max-cut is implemented as a finite quotient/intertwiner
acquisition loop, but its real-corpus admission is now explicitly source-bound.
The supplied checkpoint was strictly loaded and replayed by the existing CPU
interpreter; that interpreter emits six real-valued semantic coordinates only.
It does not emit the native nine-trit value, an address in `[0, 3^9)`, or the
Stage13 source ports required by the learner.

The formal/source owners confirm the distinction:

- `X369NativeNineStageThirteenChartExact.agda` defines a chosen nine-plus-four
  chart and exact reopening, but explicitly does not assert that arbitrary
  neural history admits the chart.
- `x369_hypervoxel_stage13_pants_same_object.py` requires the original source
  to provide native9, source13, native slots, source bytes, and five independent
  indices; it has no default semantic-to-address decoder.
- The source admission path returns
  `missing_original_source_interpreter` when that callback is unavailable.

Accordingly, PR #4 now includes
`phase2_validation/x369_source_observation_contract.py` and regression tests
that reject semantic-six output, invalid addresses, incomplete Stage13 packets,
and missing source interpreters. No fabricated quantizer, address ordering, or
inequivalent observation stream is admitted.

The next true max-cut is the original checkpoint-compatible source port:
`decode_history → (native9, source13, native_slots, five indices, source_address)`,
followed by source-address round-trip and successor/future-factorization
receipts. Native RADV/Chrome execution and RX 580 acceptance remain separate
runtime gates; ROCm's Polaris10 rejection is not a learner result.


## Exact source port implementation

The source-owned constructive decoder defines its admitted semantic inverse as
(M3,D3), and the marked source chart is the exact native packet (M3,D3,0_3).
`phase2_validation/x369_source_port.py` now performs that inverse without
rounding, ranks the ordered nine signed trits reversibly into
`source_address ∈ [0,3^9)`, and provides exact unrank recovery. Non-ternary
recurrent states refuse admission. Stage13 remains nine native trits plus an
explicit four-trit residual and five source indices; those residuals are not
invented from the semantic six.


## Native X369 address source

Learner addresses are now derived from the native X369 source action, not from
`decode_history`'s six-coordinate semantic consumer readout. Starting from
the source seed `(M3,D3,0_3)`, the existing signed-S3 control action produces
the native nine-trit state; reversible balanced-ternary rank gives
`source_address ∈ [0,3^9)`. The six-float decoder is retained only for
semantic parity/residual comparison. New module:
`phase2_validation/x369_native_source_address.py`.


## 2027-01-02 — six-domain acceptance, grokking distance, and observability max-cut

The fresh Round 26 receipt is now the controlling resident-stream baseline:

- `LeechTransformer` manifest/interpreter fix: `b19c7b5`;
- DASHIg six-domain receipts/preflight: `8201e5b`;
- exactly `49,212,344` corpus transitions across 23 shards;
- all six held-outs present and manifest total equal to the compositional pipeline;
- single-trade parity `745 == 745`;
- `gpu_fibre_readout_parity = true`;
- 20-epoch sampled training: `59,351,040` transitions;
- GPU kernel `34.64M tok/s`, end-to-end `2.98M tok/s`;
- fresh `dev_exact = 37.3264%`.

This establishes reproducibility, not grokking. The current dashboard snapshot
therefore reports `insufficient_trajectory`: only one accepted quality point is
available. A grokking claim requires a checkpoint trajectory with a pre-rise
plateau, a delayed held-out jump, and post-jump persistence. The dashboard
classifies this conservatively as `insufficient_trajectory`, `plateau_or_gradual`,
`transition_candidate`, or `grokking_candidate`; it does not infer a phase
transition from a single high score.

The executable observability cut is
`phase2_validation/x369_training_dashboard.py`:

- authoritative append-only `events.jsonl` and `snapshot.json`;
- local `index.html` dashboard artifact;
- optional TensorBoard scalar projection;
- optional W&B scalar and trajectory-Table projection when the package and credentials exist;
- domain, throughput, manifest, parity, and grokking-state fields in one schema;
- no synchronous per-token logging on the hot path.

Interpretability is staged after the learner weld, not substituted for it:
TransformerLens/SAELens/Neuronpedia become appropriate only once the resident
runtime exports checkpointed residual, head, routing, and candidate-state
activations. Until then, structured source-address/candidate/residual tables
are the faithful interpretability surface for this finite-state model.

The dashboard now includes a read-only token inspector. Given emitted logits it
computes top-k token probabilities, logit margin, and entropy; given an emitted
attention or X369 routing/fibre-pull matrix it renders a heatmap and per-query
peak summaries. It labels missing matrices `not_emitted` and never reconstructs
attention from a continuation string. The current Round 26 receipts contain
sample continuations but no logits or matrices, so the inspector is ready for
the next evaluator export rather than pretending those explanations exist.

The next resident-stream phase is:

1. attach the dashboard to multi-epoch `tag=240` full-corpus training;
2. record fixed-step dev/all-six-heldout trajectories across at least three seeds;
3. detect whether held-out exactness has a delayed jump rather than gradual drift;
4. only then label the run as grokking or reject the hypothesis;
5. retain the WGSL per-observation state-update/parity weld as a separate P0.

The formal companion P0 remains the SU3 finite-window continuity obligation:

`∀ L ∈ Lset, ContinuousOn (fun β => su3WilsonActionDensityVariance L β) (Set.Icc beta₀ beta₁)`.

Once inhabited, the existing finite-lattice/closed-interval compactness path
should produce the uniform strict positivity constant `κVar` and normalized L5
floor. No arbitrary-observable or infinite-β obligation is reopened.


## 2027-01-02 — geometric mechanistic interpretability max-cut

The primary interpretation path is now architecture-native. X369 should be
analysed as a geometric execution trace, not forced into a TransformerLens or
SAE feature vocabulary:

`native9/address → fibre → antipodal/sheet action → C3/zeta transport → residual → rule lifecycle → next state → readout`.

The full phase plan and acceptance gates are in
`Docs/X369GeometricMechanisticInterpretabilityRoadmap20270102.md`.

The ordering is:

1. inventory the Agda constructors and map them to runtime fields;
2. emit a compact deterministic per-step trace;
3. render a native timeline/fibre/rule/readout viewer;
4. add exact causal replay and fibre/phase/residual/rule ablations;
5. compare good and bad continuations;
6. optionally export selected traces to Neuronpedia after the native trace is
   authoritative.

Neuronpedia is therefore an interoperability target, not the primary model
description. TransformerLens/SAELens remain appropriate only for a continuous
teacher or readout path that actually emits those activations.

The geometric demo has now been redesigned as a dark left-to-right causal
circuit rather than a card-based admin panel. It shows the active path through
native9, an explicit 3×3 nine-sheet arrangement, E8 chart/fibre, phase
transport, residual, candidate rules, and readout, with dim inactive routes,
dashed eliminated routes, compact carrier patches, and an aligned
baseline/ablation strip. A separate global panel shows a schematic 240-root E8
overview and a depth/loop context lane. The latter distinguishes X369
recurrent passes from the original Sovereign-Lila reference architecture
(12 Transformer layers × 8 heads); it is not claiming that X369 has twelve
Transformer layers. The demo remains illustrative; it is not yet backed by
real replay rows.

Remaining implementation steps are now strictly data/runtime work:

1. create the DuckDB `trace_runs` parent table with schema version, replay seed,
   carrier dimensions, and Agda specification hash;
2. emit `trace_steps`, `carrier_patches`, `phase_transports`, `rule_events`,
   and `readouts` from deterministic CPU replay;
3. replace the demo's embedded trace with DuckDB-backed slices or a static
   DuckDB export;
4. run actual baseline and fibre/phase/residual/rule ablations and populate
   `ablation_runs`;
5. validate all field names against the Agda constructor inventory;
6. add W&B/TensorBoard macro projections only after the native trace is real.

The viewer-specific remaining welds are:

7. replace the illustrative 3×3 sheet coordinates with the Agda-backed sheet
   identity and exact C3/ζ action;
8. replace the schematic 240-root cloud with exported E8 root/chart coordinates
   and selected transport edges;
9. expose genuine recurrent loop/pass/depth records from the learner and keep
   the original LILA 12-layer/8-head comparison as metadata only;
10. add a global/local toggle so the 240-root E8 picture and the selected
    causal neighbourhood can be inspected without conflating their scales.

The discrete-to-wave/readout correction adds a second observability cut:

11. preserve the nine-site centre/DC channel alongside the eight nonconstant
    Fourier coordinates;
12. represent one 24D block as three 8D E8 lanes, and the current 384-wide
    Leech-shaped path as 16 blocks / 48 lanes across 8 heads × 2 blocks;
13. distinguish router logits, geometric/prototype scores, and vocabulary
    logits in receipts and the viewer;
14. classify every throughput claim using the tiered resident-readout receipt
    contract before comparing it with 6,436 tok/s or a 10k tok/s target.



## 2027-01-02 — native9 learner and timestamp-fence weld

The next runtime cut is source-native rather than another visual mock:

1. `phase2_validation/x369_native_learner_trace.py` derives every
   `source_address` from `iter_native_x369_addresses`, replays
   `ResidentLearner.step`, records carrier hashes, candidate survival,
   residual credit, and promotion, and can persist `trace_steps` directly
   into the existing DuckDB.
2. `ResidentLearner.step` now rejects candidate rules whose source fibre
   does not equal the admitted native9 observation address; matching signed
   output alone is insufficient.
3. LeechTransformer now has a strict
   `dashi.x369.timestamp-fence.v1` validator. Vulkan/WebGPU command-buffer
   fences are required before a throughput claim is admitted as resident-logit
   or top-k evidence.
4. Remaining backend work is to attach real Vulkan/WebGPU timestamp queries
   and feed their five stage intervals into that validator.
5. The six-float semantic decoder remains comparison-only and cannot satisfy
   the source-address contract.
