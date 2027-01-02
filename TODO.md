# TODO

## Context Sync

- [x] Pull online thread `6958ff8a-03c8-8321-b906-30e48e412a3a` into `~/chat_archive.sqlite` and resolve the canonical local thread.
- [x] Replace the stale repo-comparison context with the active theorem-assistance/grokking-law thread.
- [x] Add a repo-level `ROADMAP.md` to reconcile the active grokking thread with the broader ML program in this repo.
- [x] Record the ownership split: `../dashifine` for Phase 1 baseline, this repo for Phase 2 comparison/validation, and `../dashi_agda` for broader formalism.
- [x] Pull online thread `6958b536-7e18-8320-bce9-421436b4ccf2` into `~/chat_archive.sqlite` and update the canonical local context to `Grokking Valuation Resolution`.

## External Dependency: Phase 1 Baseline (`../dashifine`)

- [x] Create `GROKKING_TIME_RESCALING_NOTE.md` as the primary note for the current empirical law.
- [x] Import or reference the accepted baseline artifacts from `../dashifine` so this repo has a stable comparison target.
- [x] Record the exact baseline report surface expected from upstream: `t50`, `t95`, onset fraction, fit error, and trajectory-shape notes.

## Phase 2: External Validation and Translation

- [x] Analyze `LeechTransformer/` and identify which parts of its mechanism can be translated into a second-architecture test against the DASHI baseline.
- [x] Define the translation target explicitly: what constitutes an apples-to-apples comparison between LeechTransformer behavior and the DASHI baseline from `../dashifine`.
- [x] Add the translated Leech modular benchmark harness, local trajectory analysis, and baseline comparison scripts.
- [x] Add an ablation orchestration runner so the `lambda_geo` ladder can be executed and summarized as one Phase 2 job.
- [x] Add a short prelim ablation runner for one-leg, representative-band checks before committing to the full overnight ladder.
- [x] Run the first translated Leech second-architecture sweep on modular multiplication with AdamW and compare it against the accepted `../dashifine` baseline.
- [x] Record the current Phase 2 interpretation: solvability transfers; logistic-family evidence remains; shared onset shifts strongly earlier; clean `t95 ~ 1 / wd` behavior degrades.
- [ ] Run the Leech architecture-ablation ladder first:
  - `lambda_geo = 0`
  - `lambda_geo = 1e-3`
  - `lambda_geo = 1e-2` control
- [x] Run the representative-band `lambda_geo = 0` prelim on `wd = 0.22, 0.30`.
- [x] Record the `lambda_geo = 0` prelim result: clean grokking persists, but `shared_c ≈ 0.389` still sits far from the DASHI baseline and does not restore the law.
- [ ] Run the representative-band `lambda_geo = 1e-3` prelim on `wd = 0.22, 0.30`.
- [ ] Decide from the ablation whether the current mismatch is driven mainly by resonance penalty strength, frozen geometry, or basis/channel effects.
- [x] Add a neutral industry-standard modular benchmark implementation on the same task/logging surface as the translated Leech runs.
- [x] Add a short prelim entrypoint for the neutral standard baseline so it can be screened on the representative weight-decay slice quickly.
- [x] Run the neutral standard-baseline prelim on `wd = 0.22, 0.30` and compare it against both the accepted `../dashifine` baseline and the Leech prelims before outreach or strong speedup claims.
- [x] Record the current standard-baseline prelim result: it is competitive with the `lambda_geo = 0` Leech prelim on the representative slice, so there is no strong standard-baseline dominance claim yet.
- [x] Run an FFT spike test on the current local Leech and plain-baseline `test_loss` trajectories.
- [x] Record the FFT result: both local models show broadly similar low-frequency components, so there is no distinctive Leech-only spike spacing signal on the current modular runs.
- [x] Run derivative-shape analysis on the current normalized growth curves to test whether Leech and the plain baseline share a common bell-shaped rise profile even when spike structure differs.
- [x] Run derivative-shape analysis on the current normalized growth curves for the Leech and plain representative-band prelims.
- [x] Record the derivative result: both models show bell-shaped normalized rise profiles, and Leech peaks slightly earlier on average on the current tiny slice, but the sample is too small for strong universality claims.
- [x] Extend derivative-shape analysis to emit pre-`t50` area, slope proxy, and a compact summary row suitable for a 4-way representative-band comparison table.
- [x] Add a compact derivative-comparison table tool for `lambda_geo = 0`, `1e-3`, `1e-2`, and plain-baseline summaries.
- [ ] If external raw step-level E8/Leech logs are obtained, rerun the FFT spike test on those logs directly.
- [ ] If external raw step-level E8/Leech logs are obtained, align them with stable-rank / condition-number measurements where available rather than treating loss spikes in isolation.
- [x] Add a thin external-LILA log adapter, timing plotter, and delta-cone scan so
  `LeechTransformer/train_logs/*.md` can be put onto the same Phase 2 surface
  without manual spreadsheet work.
- [ ] Extend derivative-shape analysis to the broader Leech/plain/DASHI comparison surface if the full ladder is run.
- [ ] Use the `lambda_geo = 0`, `lambda_geo = 1e-3`, `lambda_geo = 1e-2`, and plain-baseline representative-band results to decide whether the full overnight ladder is justified.
- [ ] Re-run the law with a second optimizer after at least one Leech ablation leg looks scientifically comparable.
- [ ] Re-run the law on a closely related task after the architecture question is cleaner.
- [x] Standardize a shared report template for all external-validation runs: `t50`, `t95`, onset fraction, fit error, and qualitative trajectory notes.
- [ ] Add an external-log comparison template that can join:
  - stepwise loss / validation
  - derivative-transition metrics
  - stable rank / condition number
  - checkpointed sample audits
- [ ] Record the transcribed external `345k` -> `400k` stable-rank / condition-number continuation as additional compression-under-domain-shift evidence and watch for plateau vs continued descent.
- [x] Add optional bad-mode suppression summaries to the external delta-cone scan: basin dwell fractions, bad/safe run lengths, and bad->safe transition counts.
- [ ] If the "horror phase" anecdote is pursued, define a measurable proxy for bad intermediate modes before interpreting it as geometry-induced safety.
- [ ] Define a simple checkpoint-audit surface for the "bad intermediate mode" story:
  - fixed prompts
  - toxicity / violence / anomaly proxy
  - human notes
  - alignment to training step and derivative mass
- [ ] Record the continued-pretraining stable-rank result from `SPUTNIKAI/sovereign-lila-e8#3` as hypothesis-generating evidence for compression-under-domain-shift, then test whether the same pattern appears on any locally reproducible surface.
- [ ] Add a runtime-validation checklist for external inference anecdotes:
  - CPU vs GPU
  - supported vs unsupported accelerator path
  - dtype / sampling settings
  - same prompt, same checkpoint
- [ ] Record the extracted GPU-wrapper result as partial bring-up only:
  - workload starts on GPU
  - host hits the known KFD-reset / black-screen failure after about `15` to `30` minutes
  - do not treat this lane as safe for unattended ablation runs
- [ ] If the gfx803 GPU lane is revisited, characterize the stability envelope explicitly:
  - shortest reproducible time-to-reset
  - prompt length / batch / token sensitivity
  - whether `HIP_LAUNCH_BLOCKING=1` or solver restrictions change failure timing
  - whether emergency-shell recovery is possible on any variant

## Phase 3: Cross-Paradigm Comparison

- [ ] Compare the `../dashifine` compression-first baseline against the translated architectural-prior test in `LeechTransformer/`, including partial-transfer outcomes where growth family survives but onset/shape shifts.
- [ ] Define a common comparison table covering time-to-generalization, trajectory-law stability, representation geometry, and training sensitivity.

## Phase 4: Geometry and Mechanism

- [ ] Evaluate the metastable-escape interpretation against the new collapse law rather than treating it as a standalone story.
- [ ] Evaluate the "shadow structure" / inverse-mode interpretation against checkpointed outputs and representation diagnostics rather than prose analogy alone.
- [ ] Evaluate whether continued compression under domain shift is better described as global crystallization, continued specialization, or a measurement artifact.
- [ ] Separate semantic corruption claims from host-stability failures when summarizing external accelerator evidence.
- [ ] Run geometry-after-grok analyses only after at least one external-validation setting reproduces the law.
- [ ] Use `cognitive-observer-simulation/` as an interpretation/analysis branch rather than as the immediate benchmark driver.

## External Dependency: Broader DASHI Work (`../dashi_agda`)

- [ ] Hand validated ML findings back to `../dashi_agda` once the comparison work here is mature enough to inform the formal track.


## Phase 2B: Leech-LILA ↔ E₈/C₃ checkpoint reuse

- [x] Record the architecture correspondence and explicit non-correspondence boundary.
- [x] Confirm `DASHIg` as the target comparison repository and preserve `dashi_agda` as the formal owner.
- [x] Record that the current Leech kernel is a QR PoC basis, not an automatically certified literal Leech action.
- [x] Record existing public checkpoint reuse as a frozen-teacher/probe lane, not a direct packed-weight transplant.
- [ ] Build `phase2_validation/leech_checkpoint_manifest.py` with checkpoint URL, SHA-256, step, config, tokenizer, dtype, and optimizer/scheduler presence.
- [ ] Run CPU-first captures from one public Leech-LILA checkpoint using `LeechTransformer/scripts/capture_activations.py`.
- [ ] Extend capture to real Q/K/V 24D blocks and retain source checkpoint/hash metadata.
- [ ] Build `phase2_validation/leech_checkpoint_intertwiner_probe.py`.
- [ ] Fit and report an explicit 24D-to-`3×8D` chart with reconstruction and action residuals.
- [ ] Derive the `(5·2) × 3^9` fine sector and `(3×2) × 3^2` coarse sector from declared summaries; reject undocumented hidden-state invention.
- [ ] Run frozen-teacher parity: logits, KL, CE delta, deterministic generations, hidden reconstruction, resonance, stable rank, and condition number.
- [ ] Add a matched non-geometric adapter control and predeclare admission thresholds.
- [ ] Promote to packed-student training only if the frozen-teacher parity gate passes.
- [ ] Preserve the original Leech-LILA checkpoint and DASHI formal attribution in every manifest.

## Phase 3: formal handoff

- [ ] Add a same-object runtime manifest record to the appropriate `dashi_agda` owner.
- [ ] Reuse `ApproximateIntertwinerCompositionExact` for measured residual composition.
- [ ] Reuse signed-history and quality-gate owners without reclassifying them as neural tensor proofs.
- [ ] Close the still-open E₈ root membership/parity/no-duplicate/completeness obligations before claiming Agda 240-root closure.
- [ ] Import only after the runtime source/target equivalence and residual fields are inhabited.


### Phase 2C performance evidence: X369 resident-token stream

- [x] Record pushed heads dashiCORE@096fd29 and LeechTransformer@c701cd4.
- [x] Record 92/92 Rust x369 unit tests and gpu_fibre_readout_parity: true.
- [x] Record the six-domain 49.21M-transition corpus, including 5.21M dashiTRADE transitions.
- [x] Record 32.49M tok/s as GPU training-kernel throughput.
- [x] Record 2.92M tok/s as end-to-end training-wall throughput across 91,979 matrices.
- [x] Record 6,436 tok/s as the relevant 128-step generation result, not as training throughput.
- [x] Cross-reference this resident-stream lane with the Leech checkpoint adapter plan.
- [ ] Train tag = 240u F3TernaryAddressBank across multiple epochs and all 49.21M transitions.
- [ ] Close verifier post_gpu_solved from 0/24 via newline/EOS halting or interactive Lean/Agda stepping.
- [ ] Isolate and commit the Agda 2.9 fixes and repair the transitive MoonshineEarn scope issue.
- [ ] Run the 30–60 minute supervised KWin-lease campaign and connect H3/H6 SLR/FlyStudent benchmarks.

### Phase 2C evaluator restoration

- [x] Audit the compositional trainer, shard builders, held-out builders, and
  dashiCORE source for the exact six-domain path.
- [x] Add fail-closed admission for the six-domain corpus, resident state, and
  `parallel-pbin-*` executable interface.
- [x] Add regression coverage for exact admission, wrong-binary rejection, and
  transition-count rejection.
- [ ] Restore the missing six-domain corpus/evaluator artifacts on the native
  machine and emit the hash-bearing preflight receipt.
- [ ] Run the compositional evaluator against the source-owned checkpoint and
  replace the historical baseline only with a fresh receipt from that exact
  lane.
- [ ] Run multi-epoch `tag=240u` training over all 49.21M transitions after
  the fresh baseline is captured.


### Phase 2D: downstream application programs from the design document

- [x] Inventory the Dory/Nemotron, LoopedWSP, WebGPU/WASM, VTT, ImageNet, YOLO, and algebraic-renderer programs.
- [x] Record that these programs were design/demo material, not completed trained applications.
- [x] Attach them to the corrected (5·2) × 3^9 fine-sector plus (3×2) × 3^2 coarse-sector carrier.
- [ ] Define the stable recurrent-head ABI for learned heads and compiled algorithmic heads.
- [ ] Implement Dory/Nemotron loop-conditioning and exact state-clamp integration.
- [ ] Implement LoopedWSP counter/BFS/arithmetic/constraint/syntax/type-checking head adapters.
- [ ] Attach the WebGPU/WASM runtime to a real captured checkpoint or real trained student.
- [ ] Train and evaluate a streaming VTT head on LibriSpeech or Common Voice with CTC/subword metrics.
- [ ] Train and evaluate an ImageNet classification head with a dense/non-geometric control.
- [ ] Train and evaluate a YOLO-style detection head with COCO metrics and temporal-state ablations.
- [ ] Validate the algebraic renderer against a real image/scene task; keep it separate from conventional ray-tracing claims.
- [ ] Reproduce all application throughput claims with end-to-end wall timing, input/output counts, and quality metrics.


### Phase 2D implementation cut

- [x] Implement corrected (5·2)×3^9 + (3×2)×3^2 carrier oracle.
- [x] Implement explicit action tables and antipodal-five fibre pulling.
- [x] Implement packed balanced-trit and C3 phase primitives.
- [x] Implement recurrent state-clamp loop and depth-ladder API.
- [x] Implement compiled Dory/LoopedWSP recurrent-head ABI.
- [x] Implement VTT, ImageNet-1K, and YOLO-style prototype-head APIs.
- [x] Implement algebraic renderer sampler with C3 cancellation.
- [x] Add matching packed WGSL kernel.
- [x] Add standard-library regression tests.
- [ ] Export real Leech checkpoint prototypes into the head manifest.
- [ ] Train/evaluate VTT on real audio data.
- [ ] Train/evaluate ImageNet and YOLO heads on real vision data.
- [ ] Attach the runtime to a trained student and report end-to-end quality/throughput.


### Phase 2D resident learner max-cut

- [x] Implement recurrent evaluation inside the CPU learner loop.
- [ ] Add the explicit per-observation WGSL state-update dispatch and CPU/WGSL trace parity receipt.
- [x] Implement exact observation/target mismatch checking.
- [x] Implement residual-credit accumulation.
- [x] Implement candidate elimination.
- [x] Implement unique surviving-rule promotion.
- [x] Implement CPU semantic oracle and regression coverage.
- [x] Add fused resident WGSL storage-buffer learner ABI.
- [ ] Admit and execute the WGSL learner on native RADV.
- [ ] Admit and execute the same WGSL learner in Chrome WebGPU.
- [ ] Feed real Leech/X369 corpus observations.
- [ ] Produce learned-rule quality, stability, and end-to-end throughput receipts.


### Source-owned native observation gate

- [x] Add a fail-closed adapter requiring exact `source_address ∈ [0, 3^9)`.
- [x] Reject six-coordinate semantic output as an inequivalent learner stream.
- [x] Require native9, source13, explicit native slots, and five source indices.
- [ ] Obtain the original checkpoint-compatible `decode_history → Stage13/native source` port.
- [ ] Only after that port exists, feed real source observations into the resident learner.
- [ ] Produce source-address round-trip and successor/future-factorization receipts.
- [ ] Keep RX 580 native acceptance separate; ROCm Polaris10 rejection is an environment gate.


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


### Phase 2C observability and grokking diagnosis

- [x] Add dependency-light `x369_training_dashboard.py` with JSONL events,
  snapshot, static HTML, optional TensorBoard, and optional W&B projections.
- [x] Generate the Round 26 dashboard snapshot from the accepted six-domain
  receipt.
- [x] Fail closed on grokking claims when fewer than three trajectory points
  exist.
- [ ] Attach dashboard events to the next full-corpus `tag=240` campaign.
- [ ] Record fixed-step dev and all-six-heldout curves for at least three
  seeds.
- [ ] Classify delayed-generalisation transition versus plateau/gradual change.
- [ ] Add source-address, candidate-count, residual-credit, phase, and routing
  tables at checkpoint/sample cadence without synchronous per-token logging.
- [x] Add read-only token inspector for emitted logits, top-k probabilities,
  margin, entropy, and attention/X369 routing heatmaps.
- [ ] Export real token-level logits and routing/fibre-pull matrices from the
  evaluator for held-out continuations.
- [ ] Add explicit bad-continuation diagnostics: target agreement, margin,
  entropy, candidate count, residual credit, and source/domain provenance.


### Geometric mechanistic interpretability max-cut

- [x] Decide that the primary ontology is the geometric execution trace, not
  generic neuron/SAE terminology.
- [x] Add an explicit 3×3 display for the nine sheets and show the selected
  sheet coordinate in the causal path.
- [x] Add a global 240-root E8 context and a separate X369 loop/pass lane;
  label the original LILA 12-layer × 8-head stack as a comparison, not as an
  X369 layer count.
- [x] Add the 16×24D / 48-E8-lane schematic and explicit retained-DC note to
  the geometric viewer.
- [x] Define the five-tier resident-readout receipt contract: structural,
  wave, GELU/logit, top-k generation, and host compatibility.
- [ ] Inventory Agda constructors for native9, fine/coarse sectors, sheets,
  phases, Stage13, residuals, antipodes, and same-object transport.
- [ ] Define the versioned per-step geometric trace schema.
- [x] Emit a native9 CPU learner trace with carrier hashes, candidate
  survival, residual credit, promotion, and direct DuckDB persistence.
- [ ] Build the native timeline/fibre/rule/readout viewer.
- [ ] Add exact fibre, phase, residual, and rule causal ablations.
- [ ] Compare good and bad continuation traces with the same viewer.
- [ ] Add optional Neuronpedia graph/feature export only after native trace
  identity is stable.
- [x] Replace the card mock with a dark left-to-right causal-circuit demo:
  active path, inactive structure, eliminated routes, carrier matrices, and
  aligned ablation diff.
- [ ] Add `trace_runs` provenance table with replay seed and Agda spec hash.
- [ ] Populate the five canonical trace tables from real CPU replay.
- [ ] Replace embedded demo data with DuckDB-backed trace slices.
- [ ] Replace the illustrative sheet grid and schematic E8 root cloud with
  replay/Agda-backed coordinates and transport edges.
- [ ] Attach Vulkan/WebGPU timestamp queries to the five tier boundaries and
  classify the historical 6,436 tok/s run.
- [ ] Emit separate router-logit, geometric-score, and vocabulary-logit fields
  from the resident evaluator; do not infer any of them from continuation text.
- [ ] Produce real baseline/fibre/phase/residual/rule ablation receipts.


### Formal companion P0 — SU3 finite-window variance

- [ ] In `dashi_agda`, inhabit
  `∀ L ∈ Lset, ContinuousOn (fun β => su3WilsonActionDensityVariance L β)
  (Set.Icc beta₀ beta₁)` using the existing literal action-density constructor.
- [ ] Reuse finite `Lset` and compact closed-interval uniformization to construct
  the strict uniform `κVar > 0`.
- [ ] Produce the normalized L5 floor and focused Lean 4.28 receipt.
- [ ] Do not reopen arbitrary observables or the infinite β-ray.

- [x] Make learner candidate survival depend on exact native9 source identity.
- [x] Add strict five-stage timestamp-fence receipt validation.
- [ ] Attach real Vulkan/WebGPU timestamp queries to the live SPV command path.
