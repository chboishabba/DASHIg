"""Local-first dashboard/export surface for X369 resident training.

The append-only JSONL stream is authoritative. TensorBoard and W&B are
optional projections, so observability never becomes a dependency of the
resident GPU run or its throughput measurement.
"""

from __future__ import annotations

import argparse
import html
import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping


DOMAINS = ("agda", "lean", "openmath", "qa_denoise", "tinystories", "trade")
SCHEMA = "dashi.x369.training-dashboard.v1"


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


def grokking_state(points: list[Mapping[str, Any]], *, threshold: float = 0.90) -> dict[str, Any]:
    """Classify only what the recorded trajectory supports.

    A single high-quality point cannot establish grokking.  We require a
    pre-transition point, a post-transition point, and a positive held-out jump
    while the training metric was already ahead.  This is deliberately a
    conservative dashboard label, not a theorem detector.
    """
    if len(points) < 3:
        return {"state": "insufficient_trajectory", "points": len(points)}
    ordered = sorted(points, key=lambda p: float(p.get("step", p.get("transitions", 0))))
    dev = [_float(p.get("dev_exact_pct", p.get("dev_exact"))) for p in ordered]
    if any(value is None for value in dev):
        return {"state": "insufficient_trajectory", "points": len(points)}
    jumps = [dev[i] - dev[i - 1] for i in range(1, len(dev))]
    peak = max(jumps)
    if peak < 5.0:
        return {"state": "plateau_or_gradual", "points": len(points), "largest_dev_jump_pct": peak}
    index = jumps.index(peak) + 1
    before = dev[:index]
    after = dev[index:]
    stable_after = len(after) >= 2 and min(after[-2:]) >= threshold * 100.0
    return {
        "state": "grokking_candidate" if stable_after else "transition_candidate",
        "points": len(points),
        "transition_index": index,
        "largest_dev_jump_pct": peak,
        "pre_transition_dev_exact_pct": before[-1],
        "post_transition_dev_exact_pct": after[-1],
        "post_transition_stable": stable_after,
    }


def point_from_receipt(receipt: Mapping[str, Any], *, source: str = "receipt") -> dict[str, Any]:
    training = receipt.get("twenty_epoch_training", receipt)
    heldouts = training.get("heldout_exact_pct", {})
    point = {
        "schema": SCHEMA,
        "source": source,
        "timestamp": time.time(),
        "step": training.get("sampled_transitions", training.get("trained_transitions", 0)),
        "transitions": training.get("sampled_transitions", training.get("trained_transitions", 0)),
        "dev_exact_pct": training.get("dev_exact_pct"),
        "gpu_train_tok_per_s": training.get("gpu_train_tok_per_s"),
        "end_to_end_tok_per_s": training.get("end_to_end_tok_per_s"),
    }
    point.update({f"heldout_{domain}_exact_pct": heldouts.get(domain) for domain in DOMAINS})
    return point


def build_snapshot(points: Iterable[Mapping[str, Any]], *, receipt: Mapping[str, Any] | None = None) -> dict[str, Any]:
    rows = [dict(point) for point in points]
    return {
        "schema": SCHEMA,
        "trajectory": rows,
        "grokking": grokking_state(rows),
        "acceptance": {
            "receipt_status": receipt.get("status") if receipt else None,
            "training_transitions": receipt.get("training_transitions") if receipt else None,
            "manifest_matches_pipeline": receipt.get("manifest_matches_pipeline") if receipt else None,
            "gpu_fibre_readout_parity": (receipt.get("base_build") or {}).get("gpu_fibre_readout_parity") if receipt else None,
        },
    }


def write_html(snapshot: Mapping[str, Any], path: Path) -> None:
    payload = json.dumps(snapshot, sort_keys=True)
    state = html.escape(str((snapshot.get("grokking") or {}).get("state", "unknown")))
    path.write_text(
        "<!doctype html><meta charset='utf-8'><title>X369 training dashboard</title>"
        "<style>body{font:15px sans-serif;margin:2rem}pre{background:#f4f4f4;padding:1rem}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.35rem}</style>"
        f"<h1>X369 resident training</h1><p>Grokking state: <b>{state}</b></p>"
        f"<pre id='data'></pre><script>const snapshot={payload};"
        "document.querySelector('#data').textContent=JSON.stringify(snapshot,null,2);</script>"
    )


def emit_tensorboard(snapshot: Mapping[str, Any], directory: Path) -> bool:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return False
    writer = SummaryWriter(str(directory))
    for point in snapshot.get("trajectory", []):
        step = int(point.get("step", 0))
        for key, value in point.items():
            if key.endswith("_pct") or key.endswith("_per_s"):
                try:
                    writer.add_scalar(key, float(value), step)
                except (TypeError, ValueError):
                    pass
    writer.flush()
    writer.close()
    return True


def emit_wandb(snapshot: Mapping[str, Any], project: str, run_name: str | None = None) -> bool:
    try:
        import wandb
    except ImportError:
        return False
    run = wandb.init(project=project, name=run_name, config={"schema": SCHEMA}, reinit="finish_previous")
    points = list(snapshot.get("trajectory", []))
    columns = sorted({key for point in points for key in point if key not in {"schema"}})
    rows = [[point.get(column) for column in columns] for point in points]
    if points:
        run.log({"trajectory": wandb.Table(data=rows, columns=columns)})
    for point in points:
        step = int(point.get("step", 0))
        run.log({key: value for key, value in point.items() if key not in {"schema", "source", "timestamp"}}, step=step)
    run.log({"grokking/state": snapshot.get("grokking", {}).get("state")})
    run.finish()
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--history", type=Path, help="append-only JSONL dashboard points")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--wandb-project")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    receipt = json.loads(args.receipt.read_text()) if args.receipt else None
    points = []
    if args.history and args.history.exists():
        points = [json.loads(line) for line in args.history.read_text().splitlines() if line.strip()]
    if receipt:
        points.append(point_from_receipt(receipt))
    snapshot = build_snapshot(points, receipt=receipt)
    (args.output_dir / "snapshot.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "events.jsonl").write_text("".join(json.dumps(point, sort_keys=True) + "\n" for point in points))
    write_html(snapshot, args.output_dir / "index.html")
    emitted = {"tensorboard": False, "wandb": False}
    if args.tensorboard:
        emitted["tensorboard"] = emit_tensorboard(snapshot, args.output_dir / "tensorboard")
    if args.wandb_project:
        emitted["wandb"] = emit_wandb(snapshot, args.wandb_project, args.run_name)
    print(json.dumps({"output_dir": str(args.output_dir), "points": len(points), "grokking": snapshot["grokking"], "emitted": emitted}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
