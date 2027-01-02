"""Native9 learner trace emission and DuckDB persistence.

This wrapper is intentionally source-owned: addresses come only from
x369_native_source_address.iter_native_x369_addresses. It never quantizes the
six-float semantic decoder into a source address.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from x369_application_runtime import (
    CarrierState,
    CandidateRule,
    Observation,
    Phase,
    ResidentLearner,
)


@dataclass(frozen=True)
class NativeLearnerTraceRow:
    run_id: str
    sequence_id: str
    step: int
    native9: tuple[int, ...]
    source_address: int
    target: int
    phase: int
    carrier_before_hash: str
    carrier_after_hash: str
    candidate_count_before: int
    candidate_count_after: int
    residual_credit_total: int
    promoted: bool

    def as_record(self) -> dict[str, object]:
        row = asdict(self)
        row["native9"] = json.dumps(self.native9, separators=(",", ":"))
        return row


def _carrier_hash(state: CarrierState) -> str:
    payload = b"".join(word.to_bytes(4, "little", signed=False) for word in state.packed())
    return hashlib.sha256(payload).hexdigest()


def run_native9_trace(
    *,
    run_id: str,
    sequence_id: str,
    learner: ResidentLearner,
    state: CarrierState,
    seed9: Sequence[int],
    controls: Sequence[int],
    targets: Sequence[int],
    phases: Sequence[Phase] | None = None,
) -> list[NativeLearnerTraceRow]:
    """Replay the exact native9 source walk through ResidentLearner.step()."""
    from x369_native_source_address import iter_native_x369_addresses

    if len(controls) != len(targets):
        raise ValueError("native control/target lengths differ")
    if phases is not None and len(phases) != len(controls):
        raise ValueError("native control/phase lengths differ")

    rows: list[NativeLearnerTraceRow] = []
    addresses = iter_native_x369_addresses(seed9, controls)
    for step, (address, target) in enumerate(zip(addresses, targets)):
        phase = Phase.ONE if phases is None else phases[step]
        observation = Observation(address.source_address, target, phase)
        before_hash = _carrier_hash(state)
        before_count = len(learner.active_rules())
        state = learner.step(state, observation)
        rows.append(
            NativeLearnerTraceRow(
                run_id=run_id,
                sequence_id=sequence_id,
                step=step,
                native9=address.native9,
                source_address=address.source_address,
                target=target,
                phase=int(phase),
                carrier_before_hash=before_hash,
                carrier_after_hash=_carrier_hash(state),
                candidate_count_before=before_count,
                candidate_count_after=len(learner.active_rules()),
                residual_credit_total=sum(learner.residual_credit),
                promoted=bool(learner.promoted),
            )
        )
    return rows


def write_duckdb(path: str | Path, rows: Sequence[NativeLearnerTraceRow]) -> None:
    """Persist the native9 trace into the existing DuckDB trace surface."""
    import duckdb

    connection = duckdb.connect(str(path))
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS trace_steps (
              run_id VARCHAR, sequence_id VARCHAR, step BIGINT,
              native9 VARCHAR, source_address BIGINT, target INTEGER,
              phase INTEGER, carrier_before_hash VARCHAR,
              carrier_after_hash VARCHAR, candidate_count_before BIGINT,
              candidate_count_after BIGINT, residual_credit_total BIGINT,
              promoted BOOLEAN
            )
            """
        )
        connection.executemany(
            """
            INSERT INTO trace_steps VALUES
            (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.run_id, r.sequence_id, r.step, json.dumps(r.native9, separators=(",", ":")),
                    r.source_address, r.target, r.phase, r.carrier_before_hash,
                    r.carrier_after_hash, r.candidate_count_before,
                    r.candidate_count_after, r.residual_credit_total, r.promoted,
                )
                for r in rows
            ],
        )
    finally:
        connection.close()
