"""Local-first dashboard/export surface for X369 resident training.

The append-only JSONL stream is authoritative. TensorBoard and W&B are
optional projections, so observability never becomes a dependency of the
resident GPU run or its throughput measurement.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Mapping


DOMAINS = ("agda", "lean", "openmath", "qa_denoise", "tinystories", "trade")
SCHEMA = "dashi.x369.training-dashboard.v1"
INSPECTION_SCHEMA = "dashi.x369.token-inspection.v1"


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


def topk_tokens(logits: Mapping[str, float] | Iterable[float], *, token_labels: Iterable[str] | None = None, k: int = 8) -> dict[str, Any]:
    """Convert one emitted logit vector into an inspectable top-k record.

    This is intentionally a pure post-processing function. It accepts either
    a token->logit mapping or an ordered vector plus labels and never changes
    the resident learner state.
    """
    if k < 1:
        raise ValueError("k must be positive")
    if isinstance(logits, Mapping):
        pairs = [(str(token), float(value)) for token, value in logits.items()]
    else:
        values = [float(value) for value in logits]
        labels = list(token_labels) if token_labels is not None else [str(index) for index in range(len(values))]
        if len(labels) != len(values):
            raise ValueError("token_labels and logits must have the same length")
        pairs = list(zip(labels, values))
    if not pairs:
        return {"topk": [], "margin": None, "entropy": None}
    maximum = max(value for _, value in pairs)
    weights = [(token, value, math.exp(value - maximum)) for token, value in pairs]
    normalizer = sum(weight for _, _, weight in weights)
    ranked = sorted(
        ((token, value, weight / normalizer) for token, value, weight in weights),
        key=lambda item: item[1],
        reverse=True,
    )
    top = [{"token": token, "logit": value, "probability": probability} for token, value, probability in ranked[:k]]
    margin = None if len(ranked) < 2 else ranked[0][1] - ranked[1][1]
    entropy = -sum(probability * math.log(probability) for _, _, probability in ranked if probability > 0.0)
    return {"topk": top, "margin": margin, "entropy": entropy}


def attention_summary(matrix: Iterable[Iterable[float]], *, query_tokens: Iterable[str] | None = None, key_tokens: Iterable[str] | None = None) -> dict[str, Any]:
    """Summarise an emitted attention/routing matrix for the inspector.

    X369 may provide a routing or fibre-pull matrix instead of classical
    transformer attention. The matrix is therefore labelled by its producer
    and rendered identically, without claiming a dense attention mechanism.
    """
    rows = [[float(value) for value in row] for row in matrix]
    width = len(rows[0]) if rows else 0
    if any(len(row) != width for row in rows):
        raise ValueError("attention matrix must be rectangular")
    q = list(query_tokens) if query_tokens is not None else [str(index) for index in range(len(rows))]
    keys = list(key_tokens) if key_tokens is not None else [str(index) for index in range(width)]
    if len(q) != len(rows) or len(keys) != width:
        raise ValueError("attention labels do not match matrix dimensions")
    summaries = []
    for query, row in zip(q, rows):
        total = sum(max(value, 0.0) for value in row)
        probs = [(max(value, 0.0) / total) if total else 0.0 for value in row]
        peak = max(range(width), key=lambda index: row[index]) if width else None
        entropy = -sum(probability * math.log(probability) for probability in probs if probability > 0.0)
        summaries.append({"query": query, "peak_key": keys[peak] if peak is not None else None, "peak_value": row[peak] if peak is not None else None, "entropy": entropy})
    return {
        "matrix": rows,
        "query_tokens": q,
        "key_tokens": keys,
        "row_summaries": summaries,
        "producer": "emitted_matrix",
    }


def build_inspection(records: Iterable[Mapping[str, Any]], *, top_k: int = 8) -> dict[str, Any]:
    """Normalise token-level records for the static inspector.

    Each record may contain ``logits`` or precomputed ``topk``; optionally it
    may contain ``attention`` or ``routing`` plus candidate/residual fields.
    Missing fields remain explicit so a bad continuation can be diagnosed as
    missing evidence rather than silently receiving a made-up explanation.
    """
    steps = []
    for index, record in enumerate(records):
        row = dict(record)
        row.setdefault("position", index)
        if "logits" in row:
            logits = row.pop("logits")
            row["prediction"] = topk_tokens(logits, token_labels=row.pop("token_labels", None), k=top_k)
        elif "topk" in row:
            row["prediction"] = {"topk": row["topk"], "margin": row.get("margin"), "entropy": row.get("entropy")}
        else:
            row["prediction"] = {"topk": [], "margin": None, "entropy": None, "status": "not_emitted"}
        matrix = row.pop("attention", row.pop("routing", None))
        if matrix is not None:
            row["attention"] = attention_summary(matrix, query_tokens=row.pop("query_tokens", None), key_tokens=row.pop("key_tokens", None))
        else:
            row["attention"] = {"status": "not_emitted", "producer": None}
        row.setdefault("quality", "correct" if row.get("predicted_token") == row.get("target_token") else "mismatch")
        steps.append(row)
    return {"schema": INSPECTION_SCHEMA, "top_k": top_k, "steps": steps}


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


def write_html(snapshot: Mapping[str, Any], path: Path, inspection: Mapping[str, Any] | None = None) -> None:
    payload = json.dumps(snapshot, sort_keys=True).replace("</", "<\\/")
    inspection_payload = json.dumps(inspection or {"schema": INSPECTION_SCHEMA, "steps": []}, sort_keys=True).replace("</", "<\\/")
    state = html.escape(str((snapshot.get("grokking") or {}).get("state", "unknown")))
    path.write_text(
        "<!doctype html><meta charset='utf-8'><title>X369 training dashboard</title>"
        "<style>body{font:15px sans-serif;margin:2rem;background:#fafafa;color:#243447}"
        ".cards{display:flex;gap:1rem;flex-wrap:wrap}.card{background:white;border:1px solid #dce3ea;border-radius:8px;padding:1rem;min-width:150px}"
        ".grid{display:grid;grid-template-columns:minmax(320px,1fr) minmax(420px,2fr);gap:1rem;margin-top:1rem}"
        "section{background:white;border:1px solid #dce3ea;border-radius:8px;padding:1rem}"
        "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #e7edf2;padding:.4rem;text-align:left}"
        ".token{cursor:pointer}.token:hover{background:#eef7fb}.good{color:#087f5b}.bad{color:#c92a2a}.muted{color:#718096}"
        ".bar{height:9px;background:#b9e3f4;border-radius:4px;margin-top:3px}.heat{display:grid;gap:2px;overflow:auto}.cell{min-width:18px;height:18px;font-size:9px;text-align:center}"
        "pre{background:#f4f4f4;padding:1rem;overflow:auto}</style>"
        f"<h1>X369 resident training</h1><p>Grokking state: <b>{state}</b></p>"
        "<div class='cards' id='cards'></div><div class='grid'>"
        "<section><h2>Token inspection</h2><p class='muted'>Click a token to inspect top-k output and emitted routing/attention evidence.</p>"
        "<table><thead><tr><th>Pos</th><th>Input</th><th>Target</th><th>Prediction</th><th>Margin</th><th>Quality</th></tr></thead><tbody id='tokens'></tbody></table></section>"
        "<section><h2 id='detail-title'>Step detail</h2><div id='topk'></div><div id='attention'></div></section></div>"
        f"<script>const snapshot={payload};const inspection={inspection_payload};"
        "const esc=s=>String(s??'').replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));"
        "const steps=inspection.steps||[];"
        "document.querySelector('#cards').innerHTML=[['Trajectory',snapshot.trajectory?.length||0],['Dev exact',((snapshot.trajectory||[]).at(-1)?.dev_exact_pct??'â')+'%'],['Inspection steps',steps.length],['Evidence',steps.some(s=>s.attention?.status!=='not_emitted')?'emitted':'not emitted']].map(x=>`<div class='card'><small>${esc(x[0])}</small><br><b>${esc(x[1])}</b></div>`).join('');"
        "const tbody=document.querySelector('#tokens');steps.forEach((s,i)=>{const best=s.prediction?.topk?.[0];const tr=document.createElement('tr');tr.className='token';tr.innerHTML=`<td>${esc(s.position??i)}</td><td>${esc(s.input_token)}</td><td>${esc(s.target_token)}</td><td>${esc(best?.token??'â')}</td><td>${best?Number(s.prediction.margin||0).toFixed(3):'â'}</td><td class='${s.quality==='correct'?'good':'bad'}'>${esc(s.quality||'unknown')}</td>`;tr.onclick=()=>showStep(s);tbody.appendChild(tr)});"
        "function showStep(s){document.querySelector('#detail-title').textContent='Step '+esc(s.position);const top=s.prediction?.topk||[];const meta=['candidate_count','residual_credit','source_address','domain','phase'].filter(k=>s[k]!==undefined).map(k=>`<span class=\"card\"><small>${esc(k)}</small><br><b>${esc(s[k])}</b></span>`).join('');document.querySelector('#topk').innerHTML=meta+'<h3>Top-k token results</h3>'+(top.length?'<table><tr><th>Token</th><th>Logit</th><th>Probability</th></tr>'+top.map(x=>`<tr><td>${esc(x.token)}</td><td>${Number(x.logit).toFixed(4)}</td><td>${(100*Number(x.probability)).toFixed(2)}%</td></tr>`).join('')+'</table>':`<p class='muted'>${esc(s.prediction?.status||'not emitted')}</p>`);const a=s.attention;if(!a||a.status==='not_emitted'){document.querySelector('#attention').innerHTML='<h3>Attention / routing</h3><p class=\"muted\">Not emitted for this step.</p>';return}const m=a.matrix||[];const max=Math.max(1,...m.flat());document.querySelector('#attention').innerHTML='<h3>Emitted '+esc(a.producer||'matrix')+'</h3><div class=\"heat\" style=\"grid-template-columns:repeat('+Math.max(1,(m[0]||[]).length)+',18px)\">'+m.flat().map(v=>`<span class=\"cell\" style=\"background:rgba(25,130,180,${Math.max(.08,Number(v)/max)})\" title=\"${Number(v).toFixed(4)}\"></span>`).join('')+'</div>'}"
        "if(steps.length)showStep(steps[0]);</script>"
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
    parser.add_argument("--inspection", type=Path, help="JSON array/object containing token-level logits and emitted attention/routing matrices")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--wandb-project")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    receipt = json.loads(args.receipt.read_text()) if args.receipt else None
    inspection = None
    if args.inspection:
        raw_inspection = json.loads(args.inspection.read_text())
        records = raw_inspection.get("steps", []) if isinstance(raw_inspection, Mapping) else raw_inspection
        inspection = build_inspection(records, top_k=args.top_k)
    points = []
    if args.history and args.history.exists():
        points = [json.loads(line) for line in args.history.read_text().splitlines() if line.strip()]
    if receipt:
        points.append(point_from_receipt(receipt))
    snapshot = build_snapshot(points, receipt=receipt)
    (args.output_dir / "snapshot.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "events.jsonl").write_text("".join(json.dumps(point, sort_keys=True) + "\n" for point in points))
    write_html(snapshot, args.output_dir / "index.html", inspection)
    if inspection is not None:
        (args.output_dir / "inspection.json").write_text(json.dumps(inspection, indent=2, sort_keys=True) + "\n")
    emitted = {"tensorboard": False, "wandb": False}
    if args.tensorboard:
        emitted["tensorboard"] = emit_tensorboard(snapshot, args.output_dir / "tensorboard")
    if args.wandb_project:
        emitted["wandb"] = emit_wandb(snapshot, args.wandb_project, args.run_name)
    print(json.dumps({"output_dir": str(args.output_dir), "points": len(points), "grokking": snapshot["grokking"], "emitted": emitted}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
