"""Source-owned X369 semantic-to-native bridge.

The Leech source already fixes the admitted seed layout:

    native9 = (M3, D3, 0_3)

where M and D are the two three-coordinate outputs of
scripts.x369_constructive_finite_source.decode_history.

This module performs only the exact inverse on that admitted chart. It never
rounds arbitrary real coordinates. The native address is the reversible
balanced-ternary rank of the ordered nine fields. Stage13's additional four
coordinates remain explicit source residual input; they are not guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

TRITS = (-1, 0, 1)
FIBRE = 3**9
NATIVE_SLOTS = tuple(range(9))
STAGE13_SLOTS = tuple(range(13))
REQUIRED_INDEX_ROLES = frozenset(
    {"history", "physical_time", "refinement", "frobenius", "version"}
)


class SourcePortRefused(ValueError):
    """The source state is outside the exact admitted native chart."""


def _tuple3(value: Any, label: str) -> tuple[int, int, int]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    try:
        out = tuple(value)
    except TypeError as exc:
        raise SourcePortRefused(f"{label} must have three coordinates") from exc
    if len(out) != 3 or any(type(x) is not int or x not in TRITS for x in out):
        raise SourcePortRefused(
            f"{label} is not an exact signed ternary triple; refusing rounding"
        )
    return out  # type: ignore[return-value]


def _rows(value: Any) -> tuple[Any, ...]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if getattr(value, "ndim", None) == 1:
            value = value[None, :]
        return tuple(value[i] for i in range(value.shape[0]))
    if isinstance(value, (tuple, list)) and value and not isinstance(value[0], (tuple, list)):
        return (value,)
    return tuple(value)


def native9_from_semantic(mean: Any, residual: Any) -> tuple[int, ...]:
    """Exact inverse of the source marked seed chart (M3,D3,0_3)."""
    return _tuple3(mean, "semantic mean") + _tuple3(residual, "semantic residual") + (0, 0, 0)


def rank_native9(native9: Sequence[int]) -> int:
    """Canonical reversible address for the ordered nine source fields."""
    digits = tuple(native9)
    if len(digits) != 9 or any(type(x) is not int or x not in TRITS for x in digits):
        raise SourcePortRefused("native9 requires exactly nine signed trits")
    return sum((digit + 1) * (3**axis) for axis, digit in enumerate(digits))


def unrank_native9(address: int) -> tuple[int, ...]:
    if type(address) is not int or not 0 <= address < FIBRE:
        raise SourcePortRefused(f"native address must lie in [0, {FIBRE})")
    digits = []
    value = address
    for _ in range(9):
        value, digit = divmod(value, 3)
        digits.append(digit - 1)
    return tuple(digits)


def stage13_from_native9(native9: Sequence[int], residual4: Sequence[int]) -> tuple[int, ...]:
    native = tuple(native9)
    extra = tuple(residual4)
    if len(native) != 9 or len(extra) != 4:
        raise SourcePortRefused("Stage13 requires native9 plus explicit residual4")
    if any(type(x) is not int or x not in TRITS for x in native + extra):
        raise SourcePortRefused("Stage13 coordinates must be signed trits")
    return native + extra


def _validate_indices(indices: Mapping[str, Any]) -> dict[str, Any]:
    if set(indices) != REQUIRED_INDEX_ROLES:
        raise SourcePortRefused("all five source index roles are required")
    if any(indices[key] is None for key in REQUIRED_INDEX_ROLES):
        raise SourcePortRefused("source index values may not be absent")
    return dict(indices)


@dataclass(frozen=True)
class NativeSourceObservation:
    native9: tuple[int, ...]
    source_address: int
    source13: tuple[int, ...] | None
    native_slots: tuple[int, ...]
    indices: dict[str, Any]

    def learner_observation(self, target: int, phase: Any = 1) -> dict[str, Any]:
        if type(target) is not int or target not in TRITS:
            raise SourcePortRefused("learner target must be a signed trit")
        return {
            "source_address": self.source_address,
            "target": target,
            "phase": phase,
            "native9": self.native9,
            "source13": self.source13,
            "native_slots": self.native_slots,
            "indices": dict(self.indices),
        }


def source_observation_from_semantic(
    mean: Any,
    residual: Any,
    *,
    indices: Mapping[str, Any],
    stage_residual4: Sequence[int] | None = None,
) -> NativeSourceObservation:
    native9 = native9_from_semantic(mean, residual)
    source13 = (
        None
        if stage_residual4 is None
        else stage13_from_native9(native9, stage_residual4)
    )
    return NativeSourceObservation(
        native9=native9,
        source_address=rank_native9(native9),
        source13=source13,
        native_slots=NATIVE_SLOTS,
        indices=_validate_indices(indices),
    )


def decode_history_to_source_observations(
    history: Any,
    decoder: Callable[[Any], tuple[Any, Any]],
    *,
    indices_for: Callable[[int, tuple[int, ...], tuple[int, ...]], Mapping[str, Any]],
    stage_residual4_for: Callable[[int, tuple[int, ...]], Sequence[int] | None] | None = None,
) -> tuple[NativeSourceObservation, ...]:
    """Run the actual source decoder and expose native observations.

    decoder is the existing source-owned decode_history. indices_for and
    stage_residual4_for are explicit source/index owners; no values are
    manufactured from the semantic floats.
    """
    means, residuals = decoder(history)
    mean_rows, residual_rows = _rows(means), _rows(residuals)
    if len(mean_rows) != len(residual_rows):
        raise SourcePortRefused("decoder mean/residual batch mismatch")
    result = []
    for row, (mean, residual) in enumerate(zip(mean_rows, residual_rows)):
        native9 = native9_from_semantic(mean, residual)
        extra = None if stage_residual4_for is None else stage_residual4_for(row, native9)
        source13 = None if extra is None else stage13_from_native9(native9, extra)
        indices = indices_for(row, native9, source13)
        result.append(
            NativeSourceObservation(
                native9=native9,
                source_address=rank_native9(native9),
                source13=source13,
                native_slots=NATIVE_SLOTS,
                indices=_validate_indices(indices),
            )
        )
    return tuple(result)


def source_port_status() -> dict[str, Any]:
    return {
        "status": "source_semantic_inverse_available",
        "native9_layout": "(M3,D3,0_3)",
        "native_address_range": [0, FIBRE],
        "rank_roundtrip_exact": True,
        "arbitrary_real_rounding": False,
        "stage13_residual_required": True,
    }



def load_constructive_decode_history(source_root: str | None = None) -> Callable[[Any], tuple[Any, Any]]:
    """Load the exact decoder from the vendored LeechTransformer source tree."""
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(source_root or "LeechTransformer").resolve()
    if not (root / "scripts" / "x369_constructive_finite_source.py").is_file():
        raise SourcePortRefused("vendored LeechTransformer source decoder is unavailable")
    module_name = f"x369_constructive_finite_source_{abs(hash(str(root)))}"
    spec = importlib.util.spec_from_file_location(
        module_name, root / "scripts" / "x369_constructive_finite_source.py"
    )
    if spec is None or spec.loader is None:
        raise SourcePortRefused("cannot load constructive source module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    decoder = getattr(module, "decode_history", None)
    if not callable(decoder):
        raise SourcePortRefused("constructive source module has no callable decode_history")
    return decoder
