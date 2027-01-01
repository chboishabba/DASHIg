# X369 Agda constructor inventory for geometric traces

This inventory is a source-to-runtime mapping aid, not a claim that the CPU
runtime is kernel-certified. The source modules are the repository's Agda
owners under `DASHI/Cognition/PNF/`; the runtime fields are emitted only where
the Python oracle has an exact corresponding value.

| Agda owner / constructor or field | Runtime field | Trace table | Status |
|---|---|---|---|
| `X369NativeNineStageThirteenChartExact.StageFour.stageFour` | `source13` residual packet | `trace_steps.residual_*` | constructor inventory; Stage13 packet is not yet emitted by the CPU learner |
| `StageFour.stage9`, `stage10`, `stage11`, `centre12` | explicit residual slots | `trace_steps.residual_before_json`, `residual_after_json` | four signed learner-credit slots are emitted; exact Stage13 source slots remain not emitted |
| `nativeNineFromCentral`, `sourceCentralFromNinePlusFour` | `native9`, `source_address` | `trace_steps.native9_json`, `source_address` | chart identity is represented; no Agda proof receipt is attached to a runtime row |
| `nineBidi`, `fourBidi` | round-trip identity | `trace_runs.metadata_json` | not emitted as a proof object |
| `X369IndexedRecurrentResidualWeldExact.IndexedSource.chart` | carrier chart | `trace_steps.fine_fibre` and carrier hashes | runtime chart field is present; full indexed `State` is not emitted |
| `IndexedSource.residual` | residual retention | `trace_steps.residual_before_json`, `residual_after_json` | emitted as learner credit/residual observation; source residual bytes remain distinct |
| `IndexedSource.sourceIndex` | source sequence/index | `trace_runs.seed_json`, `controls_json` | controls are emitted; full `History × Time × Depth × Frobenius × Version` index is not emitted |
| `IndexedSource.reopen`, `reopenBidi` | state reassembly | carrier hashes and patches | runtime hash/patch evidence only; no proof witness emitted |
| `X369OriginalSourceResidualTransportExact.SourceBytes.sourceReceipt` | actual/canonical/defect split | `carrier_patches`, `trace_steps.carrier_*_hash` | actual patch is emitted; canonical expected and source defect are not emitted |
| `SourceBytes.twoStepReceipt` | recurrent source chaining | `trace_steps.step` ordering | sequence ordering is emitted; no Agda receipt constructor is serialized |
| `X369FullNativeE8LeechPriorWeldExact.ChosenWaveChart.NativeActionClosure` | E8/chart transport | `phase_transports` | action-table transport is emitted; Weyl closure is explicitly not inferred |
| `ChosenWaveChart.NativeActionClosure.action`, `closed` | phase/fibre route | `phase_transports.source_address`, `destination_address` | runtime route only; closure proof not emitted |
| `X369OriginalSignedSourceGridAutomorphismExact.SourceGenerator` | signed source control | `trace_runs.controls_json` | control sequence is emitted; constructor names are source inventory only |
| `X369OriginalSourceMinimalConsumerResidualExact.OriginalConsumerResidual` | semantic consumer residual | `trace_steps.residual_*` | no separate consumer residual producer exists; marked not emitted |

The trace deliberately does not label signed-trit observations as token logits,
attention, or a Leech/E8 theorem. Those fields remain `not_emitted` until a
real producer and a matching source receipt exist.
