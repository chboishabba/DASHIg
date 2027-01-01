"""Reference runtime for the X369 fine/coarse application surface.

This module is deliberately dependency-free.  It is the CPU semantic oracle for
the packed WebGPU/WASM implementation and for the Dory, VTT, ImageNet, YOLO,
and algebraic-renderer consumers.

The carrier is the arithmetic decomposition

    (5 * 2) * 3**9 + (3 * 2) * 3**2 = 196884

not ten literal antipodal banks.  The action tables are explicit inputs so a
runtime cannot silently promote a cardinality identity into a Monster action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from math import ceil
from typing import Iterable, Mapping, Protocol, Sequence

TRITS = (-1, 0, 1)
FIBRE = 3**9
FINE_DIM = (5 * 2) * FIBRE
COARSE_DIM = (3 * 2) * (3 * 3)
TOTAL_DIM = FINE_DIM + COARSE_DIM
PACKED_WORDS = ceil(TOTAL_DIM / 16)


class Phase(IntEnum):
    ZERO = 0
    ONE = 1
    ZETA = 2
    ZETA2 = 3


def c3_mul(a: Phase, b: Phase) -> Phase:
    if a == Phase.ZERO or b == Phase.ZERO:
        return Phase.ZERO
    return Phase(1 + ((int(a) - 1 + int(b) - 1) % 3))


def c3_cancel(phases: Iterable[Phase]) -> Phase:
    seen = set(phases)
    if {Phase.ONE, Phase.ZETA, Phase.ZETA2}.issubset(seen):
        return Phase.ZERO
    for phase in reversed(tuple(seen)):
        if phase != Phase.ZERO:
            return phase
    return Phase.ZERO


def antipode27(index: int) -> int:
    if not 0 <= index < 27:
        raise IndexError(index)
    return 26 - index


def antipode_fibre(address: int) -> int:
    if not 0 <= address < FIBRE:
        raise IndexError(address)
    return FIBRE - 1 - address


@dataclass(frozen=True)
class CarrierLayout:
    """Typed coordinates for the fine and coarse sectors."""

    fine_sector_count: int = 5 * 2
    fibre_size: int = FIBRE
    coarse_phase_count: int = 3 * 2
    coarse_address_size: int = 3 * 3

    @property
    def fine_dim(self) -> int:
        return self.fine_sector_count * self.fibre_size

    @property
    def coarse_dim(self) -> int:
        return self.coarse_phase_count * self.coarse_address_size

    @property
    def total_dim(self) -> int:
        return self.fine_dim + self.coarse_dim

    def fine_index(self, five_sector: int, orientation: int, address: int) -> int:
        if not 0 <= five_sector < 5 or orientation not in (0, 1):
            raise IndexError("fine 5·2 coordinate")
        if not 0 <= address < self.fibre_size:
            raise IndexError("fine fibre address")
        return ((five_sector * 2 + orientation) * self.fibre_size) + address

    def coarse_index(self, phase_sector: int, dual: int, address: int) -> int:
        if not 0 <= phase_sector < 3 or dual not in (0, 1):
            raise IndexError("coarse (3×2) coordinate")
        if not 0 <= address < self.coarse_address_size:
            raise IndexError("coarse address")
        return self.fine_dim + ((phase_sector * 2 + dual) * self.coarse_address_size) + address

    def validate(self) -> None:
        if (self.fine_dim, self.coarse_dim, self.total_dim) != (196830, 54, 196884):
            raise ValueError("carrier arithmetic mismatch")


def encode_trit(value: int) -> int:
    if value > 0:
        return 1
    if value < 0:
        return 3
    return 0


def decode_trit(value: int) -> int:
    return {0: 0, 1: 1, 3: -1}.get(value & 3, 0)


def pack_trits(values: Sequence[int]) -> list[int]:
    words: list[int] = []
    for start in range(0, len(values), 16):
        word = 0
        for lane, value in enumerate(values[start : start + 16]):
            word |= encode_trit(value) << (2 * lane)
        words.append(word)
    return words


def unpack_trits(words: Sequence[int], count: int) -> list[int]:
    return [decode_trit(words[i // 16] >> (2 * (i % 16))) for i in range(count)]


@dataclass(frozen=True)
class ActionTables:
    """Explicit finite action tables; no action is inferred from dimensions."""

    five_permutation: tuple[int, ...] = (1, 2, 3, 4, 0)
    orientation_flip: bool = True
    coarse_phase_permutation: tuple[int, ...] = (1, 2, 0)

    def validate(self) -> None:
        if sorted(self.five_permutation) != list(range(5)):
            raise ValueError("five-sector action is not a permutation")
        if sorted(self.coarse_phase_permutation) != list(range(3)):
            raise ValueError("coarse C3 action is not a permutation")

    def map_fine(self, sector: int, orientation: int, address: int) -> tuple[int, int, int]:
        self.validate()
        return (self.five_permutation[sector], orientation ^ int(self.orientation_flip), address)

    def map_coarse(self, phase_sector: int, dual: int, address: int) -> tuple[int, int, int]:
        self.validate()
        return (self.coarse_phase_permutation[phase_sector], dual, address)


@dataclass
class CarrierState:
    values: list[int] = field(default_factory=lambda: [0] * TOTAL_DIM)
    layout: CarrierLayout = field(default_factory=CarrierLayout)

    def __post_init__(self) -> None:
        self.layout.validate()
        if len(self.values) != self.layout.total_dim or any(v not in TRITS for v in self.values):
            raise ValueError("invalid carrier state")

    @classmethod
    def seeded(cls) -> "CarrierState":
        return cls([TRITS[i % 3] for i in range(TOTAL_DIM)])

    def packed(self) -> list[int]:
        return pack_trits(self.values)

    @classmethod
    def from_packed(cls, words: Sequence[int]) -> "CarrierState":
        return cls(unpack_trits(words, TOTAL_DIM))

    def clamp(self) -> None:
        self.values[:] = [max(-1, min(1, int(v))) for v in self.values]

    def pull(self, actions: ActionTables) -> "CarrierState":
        out = [0] * self.layout.total_dim
        for sector in range(5):
            for orientation in range(2):
                for address in range(FIBRE):
                    src = self.layout.fine_index(sector, orientation, address)
                    dst_sector, dst_orientation, dst_address = actions.map_fine(sector, orientation, address)
                    dst = self.layout.fine_index(dst_sector, dst_orientation, antipode_fibre(dst_address) if dst_orientation else dst_address)
                    out[dst] = self.values[src]
        for phase in range(3):
            for dual in range(2):
                for address in range(9):
                    src = self.layout.coarse_index(phase, dual, address)
                    p, d, a = actions.map_coarse(phase, dual, address)
                    out[self.layout.coarse_index(p, d, a)] = self.values[src]
        return CarrierState(out, self.layout)


class RecurrentHead(Protocol):
    name: str

    def apply(self, state: CarrierState, loop: int) -> None: ...


@dataclass
class StateClampHead:
    name: str = "e8-state-clamp"

    def apply(self, state: CarrierState, loop: int) -> None:
        state.clamp()


@dataclass
class AlgorithmicHead:
    """Compiled-head ABI for counters, BFS, constraints, syntax, or types."""

    name: str
    program: tuple[int, ...]

    def apply(self, state: CarrierState, loop: int) -> None:
        for offset, instruction in enumerate(self.program):
            index = state.layout.coarse_index(offset % 3, (offset // 3) % 2, offset % 9)
            state.values[index] = max(-1, min(1, state.values[index] + instruction + (loop & 1) - 1))


@dataclass
class LoopedDecoder:
    heads: list[RecurrentHead]
    actions: ActionTables = field(default_factory=ActionTables)

    def run(self, state: CarrierState, loops: int) -> CarrierState:
        self.actions.validate()
        for loop in range(loops):
            state = state.pull(self.actions)
            for head in self.heads:
                head.apply(state, loop)
            state.clamp()
        return state

    def depth_ladder(self, state: CarrierState, depths: Sequence[int] = (16, 4, 2, 1)) -> dict[int, CarrierState]:
        return {depth: self.run(CarrierState(state.values.copy()), depth) for depth in depths}


@dataclass(frozen=True)
class PrototypeHead:
    prototypes: tuple[tuple[int, ...], ...]

    def score(self, state: CarrierState, prototype: Sequence[int]) -> int:
        if len(prototype) != state.layout.total_dim:
            raise ValueError("prototype must match carrier")
        return sum(a * b for a, b in zip(state.values, prototype))

    def logits(self, state: CarrierState) -> list[int]:
        return [self.score(state, prototype) for prototype in self.prototypes]


@dataclass(frozen=True)
class VTTHead:
    prototypes: tuple[tuple[int, ...], ...]

    def readout(self, state: CarrierState) -> list[int]:
        return PrototypeHead(self.prototypes).logits(state)


@dataclass(frozen=True)
class ImageNetHead:
    prototypes: tuple[tuple[int, ...], ...]

    def readout(self, state: CarrierState) -> list[int]:
        if len(self.prototypes) != 1000:
            raise ValueError("ImageNet head requires 1000 prototypes")
        return PrototypeHead(self.prototypes).logits(state)


@dataclass(frozen=True)
class Detection:
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    class_id: int
    score: int


@dataclass(frozen=True)
class YoloHead:
    prototypes: tuple[tuple[int, ...], ...]
    threshold: int = 14

    def decode(self, state: CarrierState) -> list[Detection]:
        if len(self.prototypes) != 80:
            raise ValueError("YOLO head requires 80 class prototypes")
        logits = PrototypeHead(self.prototypes).logits(state)
        class_id, score = max(enumerate(logits), key=lambda item: item[1])
        if score < self.threshold:
            return []
        width = min(1.0, max(0.02, 1.5 / 27.0))
        height = width
        return [Detection(0.5 - width / 2, 0.5 - height / 2, 0.5 + width / 2, 0.5 + height / 2, class_id, score)]


@dataclass(frozen=True)
class Renderer:
    layout: CarrierLayout = field(default_factory=CarrierLayout)

    def sample(self, state: CarrierState, u: int, v: int) -> tuple[int, Phase]:
        address = ((u % 27) * 729 + (v % 27) * 27 + ((u + v) % 27)) % FIBRE
        antipodal = antipode_fibre(address)
        a = state.values[self.layout.fine_index(0, 0, address)]
        b = state.values[self.layout.fine_index(0, 1, antipodal)]
        c = state.values[self.layout.coarse_index((u + v) % 3, 0, (u + v) % 9)]
        phases = [Phase.ONE if a > 0 else Phase.ZETA if a < 0 else Phase.ZERO,
                  Phase.ZETA if b > 0 else Phase.ZETA2 if b < 0 else Phase.ZERO,
                  Phase.ZETA2 if c > 0 else Phase.ONE if c < 0 else Phase.ZERO]
        return max(-1, min(1, a + b + c)), c3_cancel(phases)


@dataclass(frozen=True)
class CheckpointAdapterManifest:
    source_checkpoint_sha256: str
    source_model: str
    target_layout: str = "(5·2)×3^9 + (3×2)×3^2"
    chart_id: str = "candidate-24d-to-3x8d"
    same_object_phase_weld: bool = True
    learned_weight_intertwiner: bool = False

    def fail_closed(self) -> None:
        if not self.source_checkpoint_sha256 or not self.source_model:
            raise ValueError("checkpoint provenance is required")
        if self.learned_weight_intertwiner and not self.same_object_phase_weld:
            raise ValueError("learned intertwiner cannot bypass phase weld")


@dataclass(frozen=True)
class Observation:
    """One exact resident training observation.

    Addresses are carrier coordinates, not dense-token IDs.  The learner
    acquires a finite transition rule from these observations.
    """

    source_address: int
    target: int
    phase: Phase = Phase.ONE

    def validate(self, layout: CarrierLayout) -> None:
        if not 0 <= self.source_address < layout.fibre_size:
            raise ValueError("observation source address")
        if self.target not in TRITS:
            raise ValueError("observation target trit")


@dataclass(frozen=True)
class CandidateRule:
    """Compact candidate transition: source fibre, destination fibre, sign."""

    source_address: int
    destination_address: int
    sign: int

    def validate(self, layout: CarrierLayout) -> None:
        if not 0 <= self.source_address < layout.fibre_size:
            raise ValueError("candidate source address")
        if not 0 <= self.destination_address < layout.fibre_size:
            raise ValueError("candidate destination address")
        if self.sign not in TRITS:
            raise ValueError("candidate sign")


@dataclass
class ResidentLearner:
    """Finite-state quotient/intertwiner acquisition over one resident carrier.

    This is not Adam/STE training.  Each observation runs the recurrent pull,
    checks every live candidate exactly, clears failing credit bits, retains the
    residual observation, and promotes a uniquely surviving rule.  The same
    rule table is then used by subsequent recurrent steps.
    """

    candidates: list[CandidateRule]
    actions: ActionTables = field(default_factory=ActionTables)
    layout: CarrierLayout = field(default_factory=CarrierLayout)
    live: list[bool] = field(init=False)
    residual_credit: list[int] = field(init=False)
    promoted: list[CandidateRule] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.layout.validate()
        self.actions.validate()
        if not self.candidates:
            raise ValueError("resident learner requires candidates")
        for candidate in self.candidates:
            candidate.validate(self.layout)
        self.live = [True] * len(self.candidates)
        self.residual_credit = [0] * len(self.candidates)

    def _candidate_output(self, state: CarrierState, rule: CandidateRule, phase: Phase) -> int:
        source = state.values[self.layout.fine_index(0, 0, rule.source_address)]
        destination = state.values[self.layout.fine_index(0, 1, antipode_fibre(rule.destination_address))]
        phase_sign = 1 if phase in (Phase.ONE, Phase.ZETA) else -1
        return max(-1, min(1, source * rule.sign + destination * phase_sign))

    def _apply_promoted_rule(self, state: CarrierState, rule: CandidateRule) -> CarrierState:
        """Apply the promoted transition to the next recurrent carrier."""
        out = CarrierState(state.values.copy(), self.layout)
        source = out.values[self.layout.fine_index(0, 0, rule.source_address)]
        destination = self.layout.fine_index(0, 1, antipode_fibre(rule.destination_address))
        out.values[destination] = max(-1, min(1, source * rule.sign))
        return out

    def step(self, state: CarrierState, observation: Observation) -> CarrierState:
        observation.validate(self.layout)
        state = state.pull(self.actions)
        if self.promoted:
            state = self._apply_promoted_rule(state, self.promoted[0])
        matched = 0
        for index, rule in enumerate(self.candidates):
            if not self.live[index]:
                continue
            if rule.source_address != observation.source_address:
                continue
            matched += 1
            predicted = self._candidate_output(state, rule, observation.phase)
            if predicted != observation.target:
                self.live[index] = False
                self.residual_credit[index] += 1
        if matched == 0:
            self.observations.append(observation)
            return state
        survivors = sum(
            live and rule.source_address == observation.source_address
            for live, rule in zip(self.live, self.candidates)
        )
        self.observations.append(observation)
        if survivors == 0:
            self.promoted.clear()
            raise ValueError("resident learner eliminated every candidate")
        if survivors == 1 and sum(self.live) == 1:
            self.promoted = [rule for index, rule in enumerate(self.candidates) if self.live[index]]
        return state

    def acquire(self, state: CarrierState, observations: Sequence[Observation]) -> CarrierState:
        for observation in observations:
            state = self.step(state, observation)
        return state

    def acquire_native_x369(
        self,
        state: CarrierState,
        seed9: Sequence[int],
        controls: Sequence[int],
        targets: Sequence[int],
        phases: Sequence[Phase] | None = None,
    ) -> CarrierState:
        """Acquire observations addressed by the native X369 source carrier.

        The address comes from the exact source seed/action path. The semantic
        six-coordinate decoder is not consulted for address assignment.
        """
        from x369_native_source_address import native9_from_source_seed, rank_native9

        if len(controls) != len(targets):
            raise ValueError("native control/target lengths differ")
        if phases is not None and len(phases) != len(controls):
            raise ValueError("native control/phase lengths differ")
        observations = []
        current_native9 = tuple(seed9)
        for index, (control, target) in enumerate(zip(controls, targets)):
            if type(target) is not int or target not in TRITS:
                raise ValueError("native targets must be signed trits")
            if phases is not None and not isinstance(phases[index], Phase):
                raise ValueError("native phases must be Phase values")
            current_native9 = native9_from_source_seed(current_native9, (control,))
            native9 = current_native9
            phase = Phase.ONE if phases is None else phases[index]
            observations.append(Observation(rank_native9(native9), target, phase))
        return self.acquire(state, observations)

    def active_rules(self) -> list[CandidateRule]:
        return [rule for live, rule in zip(self.live, self.candidates) if live]

    def status(self) -> Mapping[str, int | bool]:
        return {
            "candidate_count": len(self.candidates),
            "active_count": len(self.active_rules()),
            "promoted": bool(self.promoted),
            "observation_count": len(self.observations),
            "residual_credit_total": sum(self.residual_credit),
        }

