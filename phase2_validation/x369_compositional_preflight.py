"""Fail-closed admission for the six-domain X369 resident evaluation.

This is an artifact contract, not an evaluator substitute.  It admits only the
compositional run when the exact corpus family, held-outs, dashiCORE executable
and state directory are present.  The older 423-class campaign is deliberately
not accepted as a baseline for this lane.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path
from typing import Iterable


DOMAINS = (
    "heldout_agda",
    "heldout_lean",
    "heldout_openmath",
    "heldout_tinystories",
    "heldout_qa_denoise",
    "heldout_trade",
)
REQUIRED_STATE = ("fibre_table.bin",)
EXPECTED_TRANSITIONS = 49_212_344


class PreflightError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def history_header(path: Path) -> tuple[int, int, int]:
    try:
        with path.open("rb") as stream:
            fields = stream.readline().decode("ascii").strip().split()
    except (OSError, UnicodeDecodeError) as exc:
        raise PreflightError(f"cannot read history header: {path}") from exc
    if len(fields) != 4 or fields[0] != "X369HISTORY1":
        raise PreflightError(f"not an X369HISTORY1 stream: {path}")
    try:
        vocab, windows, width = map(int, fields[1:])
    except ValueError as exc:
        raise PreflightError(f"invalid history header: {path}") from exc
    if not (2 <= vocab <= 65536 and windows > 0 and 2 <= width <= 65):
        raise PreflightError(f"invalid history dimensions: {path}")
    return vocab, windows, width


def history_transitions(path: Path, header: tuple[int, int, int] | None = None) -> int:
    """Count the same non-zero target transitions as compositional-pipe.

    This is deliberately not ``n_win * (width - 1)``: the QA shard contains
    zero-padded prompt targets and therefore has fewer admitted transitions.
    """
    vocab, windows, width = header or history_header(path)
    raw = path.read_bytes()
    newline = raw.index(b"\n")
    row_size = 4 + 2 * width
    body = raw[newline + 1:]
    if len(body) != windows * row_size:
        raise PreflightError(f"history body size mismatch: {path}")
    total = 0
    for row in range(windows):
        start = row * row_size + 4 + 2
        tokens = struct.unpack_from(f"<{width - 1}H", body, start)
        total += sum(token != 0 for token in tokens)
    return total


def manifest_entry(path: Path, domain_id: int | None = None) -> dict:
    header = history_header(path)
    vocab, windows, width = header
    raw = path.read_bytes()
    newline = raw.index(b"\n")
    row_size = 4 + 2 * width
    body = raw[newline + 1:]
    if len(body) != windows * row_size:
        raise PreflightError(f"history body size mismatch: {path}")
    groups = {
        struct.unpack_from("<I", body, row * row_size)[0] >> 24
        for row in range(windows)
    }
    if domain_id is None:
        domain_id = next(iter(groups)) if len(groups) == 1 else -1
    return {
        "path": str(path),
        "domain_id": int(domain_id),
        "n_win": windows,
        "win_len": width,
        "transitions": history_transitions(path, header),
        "sha256": sha256(path),
    }


def _require_file(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise PreflightError(f"missing {label}: {path}")
    return path


def _require_dir(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_dir():
        raise PreflightError(f"missing {label}: {path}")
    return path


def probe_binary(binary: Path, required_substrings: Iterable[str] = ("parallel-pbin",)) -> dict:
    binary = _require_file(binary, "compositional binary")
    if not os.access(binary, os.X_OK):
        raise PreflightError(f"compositional binary is not executable: {binary}")
    commands = ("parallel-pbin-verify-range", "parallel-pbin-commit", "parallel-pbin-eval")
    probes = tuple((str(binary), command, "--help") for command in commands)
    successful = []
    for argv in probes:
        try:
            result = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=10)
        except (OSError, UnicodeDecodeError, subprocess.TimeoutExpired) as exc:
            raise PreflightError(f"cannot probe compositional binary: {binary}") from exc
        help_text = result.stdout + "\n" + result.stderr
        if result.returncode == 0 and all(needle in help_text for needle in required_substrings):
            successful.append(argv[1])
    if tuple(successful) != commands:
        raise PreflightError(f"binary does not expose required compositional commands {commands}: {binary}")
    return {"path": str(binary), "sha256": sha256(binary), "probes": successful}


def admit(
    *,
    core: Path,
    binary: Path,
    state_dir: Path,
    shards: Iterable[Path],
    base_tokens: Path | None,
    dev_tokens: Path,
    qa_tokens: Path,
    heldouts_dir: Path,
    expected_transitions: int | None = EXPECTED_TRANSITIONS,
) -> dict:
    """Validate the exact six-domain run inputs and return an immutable manifest."""
    core = _require_dir(core, "dashiCORE source")
    state_dir = _require_dir(state_dir, "resident state directory")
    heldouts_dir = _require_dir(heldouts_dir, "domain held-out directory")
    binary_info = probe_binary(binary)

    streams = {
        "dev": _require_file(dev_tokens, "development stream"),
        "qa": _require_file(qa_tokens, "QA denoise stream"),
    }
    streams.update({
        name: _require_file(heldouts_dir / f"{name}.tokens", name)
        for name in DOMAINS
    })
    headers = {name: history_header(path) for name, path in streams.items()}
    vocabularies = {header[0] for header in headers.values()}
    widths = {header[2] for header in headers.values()}
    if len(vocabularies) != 1 or len(widths) != 1:
        raise PreflightError("development, QA and held-out streams disagree on vocabulary/window width")

    shard_paths: list[Path] = []
    if base_tokens is not None:
        shard_paths.append(_require_file(base_tokens, "base training stream"))
    for shard_dir in shards:
        directory = _require_dir(shard_dir, "training shard directory")
        shard_paths.extend(sorted(directory.glob("*.tokens")))
    resolved_shards = [path.resolve() for path in shard_paths]
    if len(set(resolved_shards)) != len(resolved_shards):
        raise PreflightError("duplicate training shard path")
    if not shard_paths:
        raise PreflightError("no compositional training shards found")
    shard_headers = [history_header(path) for path in shard_paths]
    if any(header[0] != next(iter(vocabularies)) or header[2] != next(iter(widths)) for header in shard_headers):
        raise PreflightError("training shard ABI differs from evaluation streams")
    transitions = sum(history_transitions(path, header) for path, header in zip(shard_paths, shard_headers))
    if expected_transitions is not None and transitions != expected_transitions:
        raise PreflightError(
            f"six-domain transition count mismatch: got {transitions}, expected {expected_transitions}"
        )

    state = {name: _require_file(state_dir / name, f"resident state {name}") for name in REQUIRED_STATE}
    return {
        "schema": "x369.compositional-preflight.v1",
        "admitted": True,
        "lane": "six-domain-resident-token-stream",
        "architecture": "(5*2)*3^9 + (3*2)*3^2",
        "core": str(core),
        "binary": binary_info,
        "streams": {name: {"path": str(path), "sha256": sha256(path), "header": headers[name]} for name, path in streams.items()},
        "manifest": [manifest_entry(path) for path in shard_paths],
        "heldout_manifest": [manifest_entry(path, DOMAINS.index(name) + 1) for name in DOMAINS for path in [heldouts_dir / f"{name}.tokens"]],
        "training_transitions": transitions,
        "resident_state": {name: {"path": str(path), "sha256": sha256(path)} for name, path in state.items()},
        "substitute_423_class_stream": False,
        "binary_interface_required": ["parallel-pbin"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--base-tokens", type=Path)
    parser.add_argument("--shards-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--dev-tokens", type=Path, required=True)
    parser.add_argument("--qa-tokens", type=Path, required=True)
    parser.add_argument("--heldouts-dir", type=Path, required=True)
    parser.add_argument("--expected-transitions", type=int, default=49_212_344)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = admit(
            core=args.core,
            binary=args.binary,
            state_dir=args.state_dir,
            shards=args.shards_dir,
            base_tokens=args.base_tokens,
            dev_tokens=args.dev_tokens,
            qa_tokens=args.qa_tokens,
            heldouts_dir=args.heldouts_dir,
            expected_transitions=args.expected_transitions,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    except (PreflightError, OSError, UnicodeError, ValueError) as exc:
        print(json.dumps({"schema": "x369.compositional-preflight.v1", "admitted": False, "error": str(exc)}))
        return 2
    print(json.dumps({"admitted": True, "training_transitions": receipt["training_transitions"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
