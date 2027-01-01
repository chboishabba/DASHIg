"""DuckDB-backed causal traces for the CPU X369 resident learner.

The trace is emitted around the existing CPU oracle in ``x369_application_runtime``.
It records source-address derivation, carrier hashes/patches, phase transport,
candidate lifecycle, and the signed-trit observation.  Token logits and
attention are deliberately left un-emitted unless a real producer supplies
them; this module never promotes illustrative values into runtime evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import duckdb

from x369_application_runtime import (
    ActionTables,
    CandidateRule,
    CarrierState,
    Observation,
    Phase,
    ResidentLearner,
)
from x369_native_source_address import native9_from_source_seed, rank_native9


SCHEMA_VERSION = "x369.geometric-trace.v1"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trace_runs (
  run_id VARCHAR PRIMARY KEY,
  schema_version VARCHAR NOT NULL,
  source_kind VARCHAR NOT NULL,
  created_at TIMESTAMP NOT NULL,
  seed_json VARCHAR NOT NULL,
  controls_json VARCHAR NOT NULL,
  metadata_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS trace_steps (
  run_id VARCHAR NOT NULL,
  sequence_id VARCHAR NOT NULL,
  step INTEGER NOT NULL,
  loop INTEGER NOT NULL,
  depth_pass INTEGER NOT NULL,
  source_address INTEGER NOT NULL,
  native9_json VARCHAR NOT NULL,
  fine_fibre INTEGER NOT NULL,
  coarse_coordinate_json VARCHAR,
  sheet VARCHAR NOT NULL,
  phase VARCHAR NOT NULL,
  antipode_source INTEGER NOT NULL,
  antipode_destination INTEGER NOT NULL,
  carrier_before_hash VARCHAR NOT NULL,
  carrier_after_hash VARCHAR NOT NULL,
  changed_coordinates_json VARCHAR NOT NULL,
  residual_before_json VARCHAR NOT NULL,
  residual_after_json VARCHAR NOT NULL,
  candidate_count INTEGER NOT NULL,
  active_count INTEGER NOT NULL,
  eliminated_rule_ids_json VARCHAR NOT NULL,
  promoted_rule_id VARCHAR,
  input_token VARCHAR,
  target_token VARCHAR,
  predicted_token VARCHAR,
  readout_status VARCHAR NOT NULL,
  target_agreement BOOLEAN,
  PRIMARY KEY (run_id, sequence_id, step)
);
CREATE TABLE IF NOT EXISTS carrier_patches (
  run_id VARCHAR NOT NULL,
  sequence_id VARCHAR NOT NULL,
  step INTEGER NOT NULL,
  coordinate INTEGER NOT NULL,
  before_value INTEGER NOT NULL,
  after_value INTEGER NOT NULL,
  PRIMARY KEY (run_id, sequence_id, step, coordinate)
);
CREATE TABLE IF NOT EXISTS phase_transports (
  run_id VARCHAR NOT NULL,
  sequence_id VARCHAR NOT NULL,
  step INTEGER NOT NULL,
  source_address INTEGER NOT NULL,
  destination_address INTEGER NOT NULL,
  source_sector INTEGER NOT NULL,
  source_orientation INTEGER NOT NULL,
  destination_sector INTEGER NOT NULL,
  destination_orientation INTEGER NOT NULL,
  sheet VARCHAR NOT NULL,
  phase VARCHAR NOT NULL,
  PRIMARY KEY (run_id, sequence_id, step)
);
CREATE TABLE IF NOT EXISTS rule_events (
  run_id VARCHAR NOT NULL,
  sequence_id VARCHAR NOT NULL,
  step INTEGER NOT NULL,
  rule_id VARCHAR NOT NULL,
  event_type VARCHAR NOT NULL,
  source_address INTEGER NOT NULL,
  destination_address INTEGER NOT NULL,
  credit_before INTEGER NOT NULL,
  credit_after INTEGER NOT NULL,
  active_before BOOLEAN NOT NULL,
  active_after BOOLEAN NOT NULL
);
CREATE TABLE IF NOT EXISTS readouts (
  run_id VARCHAR NOT NULL,
  sequence_id VARCHAR NOT NULL,
  step INTEGER NOT NULL,
  token_position INTEGER,
  token VARCHAR,
  score DOUBLE,
  probability DOUBLE,
  status VARCHAR NOT NULL,
  PRIMARY KEY (run_id, sequence_id, step, token_position)
);
"""


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _carrier_hash(state: CarrierState) -> str:
    packed = b"".join(struct.pack("<I", word) for word in state.packed())
    return hashlib.sha256(packed).hexdigest()


def _rule_id(index: int) -> str:
    return f"r{index:04d}"


def _phase_name(phase: Phase) -> str:
    return {
        Phase.ZERO: "zero",
        Phase.ONE: "one",
        Phase.ZETA: "zeta",
        Phase.ZETA2: "zeta2",
    }[phase]


@dataclass(frozen=True)
class ReplayResult:
    run_id: str
    sequence_id: str
    steps: int
    db_path: Path
    view_path: Path


class TraceStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = duckdb.connect(str(self.path))
        self.connection.execute(SCHEMA_SQL)

    def close(self) -> None:
        self.connection.close()

    def write_replay(
        self,
        *,
        run_id: str,
        sequence_id: str,
        seed9: Sequence[int],
        controls: Sequence[int],
        targets: Sequence[int],
        phases: Sequence[Phase],
        learner: ResidentLearner,
        state: CarrierState,
        rows: list[dict[str, Any]],
    ) -> None:
        metadata = {
            "learner": "ResidentLearner",
            "runtime": "phase2_validation.x369_application_runtime",
            "readout": "signed_trit_observation_only",
            "token_logits": "not_emitted",
            "attention": "not_emitted",
        }
        self.connection.execute("BEGIN TRANSACTION")
        self.connection.execute(
            "INSERT INTO trace_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
            [run_id, SCHEMA_VERSION, "cpu_resident_learner_replay",
             datetime.now(timezone.utc).replace(tzinfo=None), _json(list(seed9)),
             _json(list(controls)), _json(metadata)],
        )
        for row in rows:
            self.connection.execute(
                "INSERT INTO trace_steps VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [run_id, sequence_id, row["step"], row["step"], 0,
                 row["source_address"], _json(row["native9"]), row["source_address"],
                 None, row["sheet"], row["phase"], row["antipode_source"],
                 row["antipode_destination"], row["carrier_before_hash"],
                 row["carrier_after_hash"], _json(row["changed_coordinates"]),
                 _json(row["residual_before"]), _json(row["residual_after"]),
                 row["candidate_count"], row["active_count"],
                 _json(row["eliminated_rule_ids"]), row["promoted_rule_id"],
                 None, str(row["target"]), None, "signed_trit_oracle",
                 row["target_agreement"]],
            )
            if row["patches"]:
                self.connection.executemany(
                    "INSERT INTO carrier_patches VALUES (?, ?, ?, ?, ?, ?)",
                    [[run_id, sequence_id, row["step"], *patch] for patch in row["patches"]],
                )
            self.connection.execute(
                "INSERT INTO phase_transports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [run_id, sequence_id, row["step"], row["source_address"],
                 row["destination_address"], row["source_sector"],
                 row["source_orientation"], row["destination_sector"],
                 row["destination_orientation"], row["sheet"], row["phase"]],
            )
            for event in row["rule_events"]:
                self.connection.execute(
                    "INSERT INTO rule_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [run_id, sequence_id, row["step"], *event],
                )
            self.connection.execute(
                "INSERT INTO readouts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [run_id, sequence_id, row["step"], -1, None, None, None,
                 "not_emitted"],
            )
        self.connection.execute("COMMIT")

    def view(self, run_id: str) -> dict[str, Any]:
        run = self.connection.execute(
            "SELECT run_id, schema_version, source_kind, created_at, seed_json, controls_json, metadata_json FROM trace_runs WHERE run_id = ?",
            [run_id],
        ).fetchone()
        if run is None:
            raise KeyError(run_id)
        steps = self.connection.execute(
            "SELECT step, source_address, native9_json, fine_fibre, sheet, phase, antipode_source, antipode_destination, carrier_before_hash, carrier_after_hash, changed_coordinates_json, residual_before_json, residual_after_json, candidate_count, active_count, eliminated_rule_ids_json, promoted_rule_id, target_token, readout_status, target_agreement FROM trace_steps WHERE run_id = ? ORDER BY step",
            [run_id],
        ).fetchall()
        rules = self.connection.execute(
            "SELECT step, rule_id, event_type, source_address, destination_address, credit_before, credit_after, active_before, active_after FROM rule_events WHERE run_id = ? ORDER BY step, rule_id",
            [run_id],
        ).fetchall()
        return {
            "schema": SCHEMA_VERSION,
            "run": {"run_id": run[0], "schema_version": run[1], "source_kind": run[2],
                    "created_at": str(run[3]), "seed9": json.loads(run[4]),
                    "controls": json.loads(run[5]), "metadata": json.loads(run[6])},
            "trace": [
                {"step": r[0], "address": r[1], "native9": json.loads(r[2]),
                 "fibre": r[3], "sheet": r[4], "phase": r[5],
                 "anti": r[6], "dest": r[7], "carrier_before_hash": r[8],
                 "carrier_after_hash": r[9], "changed": json.loads(r[10]),
                 "residual_before": json.loads(r[11]), "residual_after": json.loads(r[12]),
                 "candidate_count": r[13], "active_count": r[14],
                 "eliminated": json.loads(r[15]), "promoted": r[16],
                 "target": r[17], "readout_status": r[18], "target_agreement": r[19]}
                for r in steps
            ],
            "rule_events": [
                {"step": r[0], "rule_id": r[1], "event_type": r[2],
                 "source": r[3], "destination": r[4], "credit_before": r[5],
                 "credit_after": r[6], "active_before": r[7], "active_after": r[8]}
                for r in rules
            ],
        }


def replay_cpu(
    store: TraceStore,
    *,
    seed9: Sequence[int] = (1, 0, 0, 0, 1, -1, 0, 0, 0),
    controls: Sequence[int] = (0, 4, 1, 2),
    targets: Sequence[int] | None = None,
    phases: Sequence[Phase] = (Phase.ONE, Phase.ZETA, Phase.ZETA2, Phase.ONE),
    run_id: str | None = None,
) -> ReplayResult:
    if len(controls) != len(phases):
        raise ValueError("controls and phases must have equal length")
    if targets is None:
        targets = [-1] + [0] * (len(controls) - 1)
    if len(targets) != len(controls):
        raise ValueError("targets and controls must have equal length")
    current_native = tuple(seed9)
    first_native = native9_from_source_seed(current_native, (controls[0],))
    first_address = rank_native9(first_native)
    probe = ResidentLearner([CandidateRule(first_address, 0, 1)])
    pulled = CarrierState.seeded().pull(probe.actions)
    target0 = probe._candidate_output(pulled, probe.candidates[0], phases[0])
    candidates = [CandidateRule(first_address, 0, 1)]
    for destination in range(1, 27):
        alternative = CandidateRule(first_address, destination, -1)
        if probe._candidate_output(pulled, alternative, phases[0]) != target0:
            candidates.append(alternative)
            break
    targets = list(targets)
    targets[0] = target0
    learner = ResidentLearner(candidates)
    state = CarrierState.seeded()
    rows: list[dict[str, Any]] = []
    sequence_id = str(uuid.uuid4())
    for step, (control, target, phase) in enumerate(zip(controls, targets, phases)):
        current_native = native9_from_source_seed(current_native, (control,))
        address = rank_native9(current_native)
        before = state
        live_before = list(learner.live)
        credits_before = list(learner.residual_credit)
        matched = any(live and rule.source_address == address for live, rule in zip(live_before, learner.candidates))
        state = learner.step(state, Observation(address, target, phase))
        patches = [(i, before.values[i], after) for i, (old, after) in enumerate(zip(before.values, state.values)) if old != after]
        eliminated = [_rule_id(i) for i, (old, new) in enumerate(zip(live_before, learner.live)) if old and not new]
        events = []
        for i, rule in enumerate(learner.candidates):
            if credits_before[i] != learner.residual_credit[i] or live_before[i] != learner.live[i]:
                events.append((_rule_id(i), "eliminated" if not learner.live[i] else "credit", rule.source_address,
                               rule.destination_address, credits_before[i], learner.residual_credit[i],
                               live_before[i], learner.live[i]))
        mapped = learner.actions.map_fine(0, 0, address)
        destination_address = 3**9 - 1 - mapped[2] if mapped[1] else mapped[2]
        rows.append({
            "step": step, "source_address": address, "native9": list(current_native),
            "sheet": "fine-sector-0", "phase": _phase_name(phase),
            "antipode_source": 3**9 - 1 - address, "antipode_destination": destination_address,
            "destination_address": destination_address, "source_sector": 0,
            "source_orientation": 0, "destination_sector": mapped[0],
            "destination_orientation": mapped[1], "carrier_before_hash": _carrier_hash(before),
            "carrier_after_hash": _carrier_hash(state), "patches": patches,
            "changed_coordinates": [[p[0], p[1], p[2]] for p in patches],
            "residual_before": credits_before, "residual_after": list(learner.residual_credit),
            "candidate_count": len(learner.candidates), "active_count": sum(learner.live),
            "eliminated_rule_ids": eliminated,
            "promoted_rule_id": _rule_id(learner.candidates.index(learner.promoted[0])) if learner.promoted else None,
            "target": target,
            "target_agreement": (bool(sum(learner.live)) if matched else None),
            "rule_events": events,
        })
    run_id = run_id or f"cpu-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    store.write_replay(run_id=run_id, sequence_id=sequence_id, seed9=seed9,
                       controls=controls, targets=targets, phases=phases,
                       learner=learner, state=state, rows=rows)
    return ReplayResult(run_id, sequence_id, len(rows), store.path, store.path.with_suffix(".json"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--view-json", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    store = TraceStore(args.db)
    try:
        result = replay_cpu(store, run_id=args.run_id)
        view = store.view(result.run_id)
        output = args.view_json or result.view_path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(view, indent=2) + "\n")
        print(json.dumps({"run_id": result.run_id, "steps": result.steps,
                          "db": str(result.db_path), "view": str(output)}))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
