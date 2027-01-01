# X369 Geometric Mechanistic-Interpretability Roadmap

## Position

The primary interpretability surface for X369 is not a TransformerLens or SAE
activation dashboard. X369 is a discrete geometric recurrent transducer whose
state is carried by indexed ternary fibres, phase/sheet actions, residual
coordinates, and acquired transition rules.

The faithful post-hoc object is therefore a geometric execution trace:

```text
native source address
  -> fine/coarse fibre selection
  -> antipodal and sheet action
  -> C3/zeta phase transport
  -> residual update
  -> candidate survival or elimination
  -> promoted/intertwiner rule
  -> next carrier state and readout
```

This is an interpretability programme, not a claim that the current learner
already exposes every field below. Fields must be emitted by the evaluator or
derived by an exact replay; missing evidence is recorded as missing.

## What is already available

- CPU resident learner state transitions and exact candidate tests;
- native X369 nine-trit address derivation and reversible rank/unrank;
- candidate count, active rules, promotion, observation count, and residual
  credit totals;
- packed carrier and WGSL learner layouts;
- continuation samples and training/held-out receipts;
- a dashboard with scalar trajectories, token-inspection contracts, optional
  top-k readout, and optional attention/routing heatmap support.

The Round 26 receipt does not contain token logits or attention/routing
matrices. It contains sample continuations only. The dashboard must not infer
mechanistic explanations from those strings.

The first real CPU replay slice is now available in
`phase2_validation/receipts/x369_geometric_trace.duckdb`. It contains four
deterministic recurrent steps, hash-checked carrier patches, phase transport,
candidate lifecycle events, and an explicit `not_emitted` readout status.

## Phase GI-0 â formal architecture inventory

Read the Agda owners before fixing field names or collapsing distinctions:

- native 9-trit source address versus the ranked `3^9` fine fibre;
- fine sector versus coarse `(3Ã2)Ã3^2` sector;
- C3-conjugate sheets and zeta phase action;
- Stage13 native slots and residual coordinates;
- antipodal-five action and fibre pulling;
- same-object/intertwiner transport and return/closure witnesses.

Deliverable: a versioned mapping table
`formal_constructor -> runtime_field -> trace_event -> proof/receipt`, with
explicit ânot yet emittedâ entries where the runtime has no corresponding
field.

Completed for the current CPU surface in `Docs/X369AgdaTraceInventory.md`.
It records the exact Agda constructor/field names and distinguishes runtime
observations from proof witnesses.

## Phase GI-1 â canonical geometric trace

Define a compact JSONL/Arrow-compatible trace record. Minimum fields:

```text
run_id, sequence_id, step, loop, depth_pass
source_address, native9, fine_fibre, coarse_coordinate
sheet, phase, antipode_source, antipode_destination
carrier_before_hash, carrier_after_hash, changed_coordinates
residual_before, residual_after
candidate_count, active_count, eliminated_rule_ids, promoted_rule_id
input_token, target_token, predicted_token, readout_status
```

The trace must preserve object identity and deterministic ordering. Full carrier
snapshots are optional; compact hashes plus changed-coordinate patches are the
default so trace generation does not destroy the resident throughput path.

## Phase GI-2 â native geometric viewer

Build a local post-hoc viewer with four linked panes:

1. **Trace timeline** â one node per recurrent step/pass, with edges to the
   next state and coloured phase/sheet transitions.
2. **Fibre detail** â native9, ranked address, fine/coarse coordinates,
   antipodal partner, carrier values, and changed coordinates.
3. **Rule lifecycle** â candidate creation, exact tests, residual-credit
   increments, elimination, survival curves, and promotion.
4. **Readout evidence** â token text, emitted top-k scores if available,
   target agreement, margin, entropy, and routing/fibre-pull matrix if emitted.

This is the primary UI. Neuronpedia is not required for it.

## Phase GI-3 â causal replay and comparison

For each selected trace, support exact replay with:

- one fibre clamped or zeroed;
- one phase/sheet action disabled;
- one candidate rule pinned or removed;
- residual transport disabled;
- promoted rule replaced with the next surviving rule.

Compare the resulting next-address path, carrier patch, rule lifecycle, and
readout. Every intervention must produce a receipt identifying the changed
object and the first downstream divergence.

Required comparison views:

- same source across successive steps;
- same native9 address across sequences;
- same fibre under C3/zeta phases;
- good versus bad continuation traces;
- baseline versus one geometric intervention.

## Phase GI-4 â optional external tooling

Only after GI-1 through GI-3 are working, export selected traces to external
tools. The export should map promoted rules and fibre/phase pairs to feature
IDs, and geometric transitions to graph nodes/edges. It must retain the native
trace as the source of truth.

Neuronpedia may be useful for browsing static examples and attribution graphs,
but it is an adapter target, not the model's ontology. TransformerLens,
SAELens, and conventional logit-lens views apply only to a separately exported
continuous readout or frozen Leech/Transformer teacher. They must not be used
to relabel ternary carrier values as neuron activations.

## Acceptance gates

- [x] Formal/runtime mapping table inventoried against the Agda owners.
- [x] Deterministic trace emitted for CPU replay with hash-checked carrier
  patches.
- [x] Trace viewer renders a complete geometric path without invented fields.
- [ ] At least one good and one bad continuation have comparable traces.
- [ ] One fibre, phase, residual, and rule ablation each produce a replay
  receipt.
- [ ] Token top-k is present only when a real readout emits scores.
- [ ] Routing/fibre-pull is labelled as such unless it is genuine attention.
- [ ] Optional Neuronpedia export preserves links to the native trace IDs.
