"""Fail-closed source port for the X369 resident learner.

The resident learner consumes an exact native source address in [0, 3**9).
This module is deliberately not a decoder from semantic floats: six semantic
coordinates, an embedding, or a cardinality identity cannot manufacture that
address.  A source-owned interpreter must provide the complete retained packet
and the source-owned address explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from x369_application_runtime import FIBRE, TRITS, Observation, Phase
from x369_native_source_address import rank_native9


REQUIRED_PACKET_FIELDS = frozenset(
    {"native9", "source13", "native_slots", "indices", "source_address"}
)
REQUIRED_INDEX_FIELDS = frozenset(
    {"history", "physical_time", "refinement", "frobenius", "version"}
)


class SourcePortError(ValueError):
    """The source-owned interpreter did not provide an admissible packet."""


class MissingSourceAddress(SourcePortError):
    """A semantic observation was supplied without the native 9-trit address."""


class MissingSourceInterpreter(SourcePortError):
    """No callable source-owned interpreter was supplied."""


class SourceInterpreter(Protocol):
    def decode_history(self, history: bytes) -> Mapping[str, Any]:
        """Return an original-source packet, including source_address."""


def _validate_trits(values: Any, width: int, label: str) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise SourcePortError(f"{label} must be a sequence of signed trits")
    try:
        result = tuple(values)
    except TypeError as exc:
        raise SourcePortError(f"{label} must be a sequence of signed trits") from exc
    if len(result) != width or any(type(value) is not int or value not in TRITS for value in result):
        raise SourcePortError(f"{label} requires exactly {width} signed ternary values")
    return result


def _validate_packet(record: Mapping[str, Any]) -> None:
    missing = REQUIRED_PACKET_FIELDS.difference(record)
    if missing:
        if "source_address" in missing:
            raise MissingSourceAddress(
                "source-owned packet has no exact native source_address; "
                "semantic coordinates cannot be adapted"
            )
        raise SourcePortError(f"source-owned packet missing fields: {sorted(missing)}")

    address = record["source_address"]
    if type(address) is not int or not 0 <= address < FIBRE:
        raise SourcePortError(f"source_address must lie in [0, {FIBRE})")

    native9 = _validate_trits(record["native9"], 9, "native9")
    source13 = _validate_trits(record["source13"], 13, "source13")
    if address != rank_native9(native9):
        raise SourcePortError("source_address does not match native9 rank")
    if tuple(source13[:9]) != native9:
        raise SourcePortError("source13 native prefix does not match native9")

    slots = tuple(record["native_slots"])
    if (
        len(slots) != 9
        or any(type(slot) is not int or not 0 <= slot < 13 for slot in slots)
        or len(set(slots)) != 9
    ):
        raise SourcePortError("native_slots must be nine distinct Stage13 slots in [0, 13)")

    indices = record["indices"]
    if not isinstance(indices, Mapping) or set(indices) != REQUIRED_INDEX_FIELDS:
        raise SourcePortError("all five independently governed source indices are required")
    if any(indices[name] is None for name in REQUIRED_INDEX_FIELDS):
        raise SourcePortError("source indices may not be absent")


@dataclass(frozen=True)
class SourceObservationAdapter:
    """Convert only an authenticated source packet into a learner observation."""

    @staticmethod
    def from_record(record: Mapping[str, Any], target: int, phase: Phase = Phase.ONE) -> Observation:
        if not isinstance(record, Mapping):
            raise SourcePortError("source interpreter must return a mapping")
        _validate_packet(record)
        if type(target) is not int or target not in TRITS:
            raise SourcePortError("target must be a signed ternary value")
        if not isinstance(phase, Phase):
            raise SourcePortError("phase must be a Phase value")
        return Observation(int(record["source_address"]), target, phase)

    @staticmethod
    def from_interpreter(
        interpreter: SourceInterpreter | None,
        history: bytes,
        target: int,
        phase: Phase = Phase.ONE,
    ) -> Observation:
        if interpreter is None or not callable(getattr(interpreter, "decode_history", None)):
            raise MissingSourceInterpreter(
                "no source-owned decode_history(history) port is available"
            )
        record = interpreter.decode_history(history)
        return SourceObservationAdapter.from_record(record, target, phase)

    @staticmethod
    def admission_report(interpreter: object | None) -> dict[str, object]:
        available = callable(getattr(interpreter, "decode_history", None))
        return {
            "admitted": False,
            "source_port_available": available,
            "status": "ready_for_source_port" if available else "missing_original_source_interpreter",
            "no_guessed_stage13_coordinates": True,
            "no_semantic_six_to_address_adapter": True,
        }
