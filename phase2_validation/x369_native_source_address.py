"""Native X369 address derivation from the source action carrier.

This is the source path for learner addresses. It uses the existing signed
S3 action register, not the six-float semantic consumer projection:

    source seed (M3,D3,0_3)
      -> existing X369 group controls
      -> native nine-trit state
      -> reversible base-3 address

The recurrent semantic decoder may be compared against this state, but it is
never used to manufacture the address.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

TRITS = (-1, 0, 1)
FIBRE = 3**9
GROUP = tuple((k, b, a) for k in range(3) for b in range(2) for a in range(2))


class NativeAddressRefused(ValueError):
    pass


def _trits(values: Sequence[int], width: int, label: str) -> tuple[int, ...]:
    out = tuple(values)
    if len(out) != width or any(type(x) is not int or x not in TRITS for x in out):
        raise NativeAddressRefused(f"{label} requires {width} exact signed trits")
    return out


def _act(group: tuple[int, int, int], values: Sequence[int]) -> tuple[int, ...]:
    k, b, a = group
    result = []
    for offset in range(0, len(values), 3):
        triad = tuple(values[offset:offset + 3])
        if b:
            triad = triad[::-1]
        triad = triad[k:] + triad[:k]
        result.extend((-1) ** a * value for value in triad)
    return tuple(result)


def native9_from_source_seed(seed9: Sequence[int], controls: Sequence[int] = ()) -> tuple[int, ...]:
    """Apply the existing X369 source action to (M3,D3,0_3)."""
    seed = _trits(seed9, 9, "source seed")
    if seed[6:] != (0, 0, 0):
        raise NativeAddressRefused("source seed must have the declared zero third triad")
    mean, residual = seed[:3], seed[3:6]
    for control in controls:
        mean, residual = _advance_mean_residual(mean, residual, control)
    return mean + residual + (0, 0, 0)


def _advance_mean_residual(
    mean: Sequence[int], residual: Sequence[int], control: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Apply one source-owned signed-S3 control to the two active triads."""
    if type(control) is not int or not 0 <= control < len(GROUP):
        raise NativeAddressRefused("X369 control is outside the signed S3 action table")
    group = GROUP[control]
    return _act(group, mean), tuple(
        (-1) ** group[1] * value for value in _act(group, residual)
    )


def advance_native9(native9: Sequence[int], control: int) -> tuple[int, ...]:
    """Apply one cumulative source action to an already admitted native state."""
    state = _trits(native9, 9, "native9")
    if state[6:] != (0, 0, 0):
        raise NativeAddressRefused("native state must retain the zero third triad")
    mean, residual = _advance_mean_residual(state[:3], state[3:6], control)
    return mean + residual + (0, 0, 0)


def iter_native_x369_addresses(
    seed9: Sequence[int], controls: Sequence[int]
) -> tuple[NativeX369Address, ...]:
    """Emit every prefix address using one cumulative source-state walk."""
    state = _trits(seed9, 9, "source seed")
    if state[6:] != (0, 0, 0):
        raise NativeAddressRefused("source seed must have the declared zero third triad")
    result = []
    prefix = []
    for control in controls:
        prefix.append(control)
        state = advance_native9(state, control)
        result.append(NativeX369Address(state, rank_native9(state), tuple(prefix)))
    return tuple(result)


def rank_native9(native9: Sequence[int]) -> int:
    digits = _trits(native9, 9, "native9")
    return sum((digit + 1) * 3**axis for axis, digit in enumerate(digits))


def unrank_native9(address: int) -> tuple[int, ...]:
    if type(address) is not int or not 0 <= address < FIBRE:
        raise NativeAddressRefused(f"native address must lie in [0, {FIBRE})")
    result = []
    value = address
    for _ in range(9):
        value, digit = divmod(value, 3)
        result.append(digit - 1)
    return tuple(result)


@dataclass(frozen=True)
class NativeX369Address:
    native9: tuple[int, ...]
    source_address: int
    controls: tuple[int, ...]

    @classmethod
    def from_seed(cls, seed9: Sequence[int], controls: Sequence[int] = ()) -> "NativeX369Address":
        word = tuple(controls)
        native9 = native9_from_source_seed(seed9, word)
        return cls(native9, rank_native9(native9), word)


def source_address_from_seed(seed9: Sequence[int], controls: Sequence[int] = ()) -> int:
    native9 = native9_from_source_seed(seed9, controls)
    return rank_native9(native9)
