import os
import stat
import struct
import unittest
from pathlib import Path

from phase2_validation.x369_compositional_preflight import PreflightError, admit


def _history(path: Path, windows: int, width: int = 2, vocab: int = 2048) -> None:
    rows = []
    for row in range(windows):
        rows.append(struct.pack("<I", 2 << 24) + struct.pack(f"<{width}H", *range(1, width + 1)))
    path.write_bytes(f"X369HISTORY1 {vocab} {windows} {width}\n".encode() + b"".join(rows))


def _fixture(tmp_path: Path, transitions: int = 49_210_000):
    core = tmp_path / "core"; core.mkdir()
    state = tmp_path / "state"; state.mkdir()
    heldouts = tmp_path / "heldouts"; heldouts.mkdir()
    shards = tmp_path / "shards"; shards.mkdir()
    binary = tmp_path / "parallel-pbin-test"
    binary.write_text("#!/bin/sh\ncase \"$1\" in parallel-pbin-verify-range|parallel-pbin-commit|parallel-pbin-eval) printf '%s\\n' \"$1\" ;; *) exit 1 ;; esac\n")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    (state / "fibre_table.bin").write_bytes(b"state")
    _history(tmp_path / "dev.tokens", 1)
    _history(tmp_path / "qa.tokens", 1)
    for domain in ("heldout_agda", "heldout_lean", "heldout_openmath", "heldout_tinystories", "heldout_qa_denoise", "heldout_trade"):
        _history(heldouts / f"{domain}.tokens", 1)
    windows = transitions
    _history(shards / "shard_01.tokens", windows)
    return core, binary, state, [shards], tmp_path / "dev.tokens", tmp_path / "qa.tokens", heldouts


class CompositionalPreflightTests(unittest.TestCase):
    def test_admits_exact_six_domain_artifacts(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            args = _fixture(Path(directory), transitions=1)
            receipt = admit(core=args[0], binary=args[1], state_dir=args[2], shards=args[3], base_tokens=None, dev_tokens=args[4], qa_tokens=args[5], heldouts_dir=args[6], expected_transitions=1)
            self.assertTrue(receipt["admitted"])
            self.assertEqual(receipt["training_transitions"], 1)
            self.assertFalse(receipt["substitute_423_class_stream"])

    def test_rejects_binary_without_parallel_pbin(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            args = _fixture(Path(directory), transitions=1)
            args[1].write_text("#!/bin/sh\nprintf '%s\\n' parallel-pbin-marker; exit 1\n")
            with self.assertRaisesRegex(PreflightError, "parallel-pbin"):
                admit(core=args[0], binary=args[1], state_dir=args[2], shards=args[3], base_tokens=None, dev_tokens=args[4], qa_tokens=args[5], heldouts_dir=args[6], expected_transitions=1)

    def test_rejects_wrong_transition_count(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            args = _fixture(Path(directory), transitions=100)
            with self.assertRaisesRegex(PreflightError, "transition count"):
                admit(core=args[0], binary=args[1], state_dir=args[2], shards=args[3], base_tokens=None, dev_tokens=args[4], qa_tokens=args[5], heldouts_dir=args[6])
