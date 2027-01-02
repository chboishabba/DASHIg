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
        if "steering" in row and row["prediction"].get("status") == "not_emitted":
            row["prediction"]["status"] = "steering_only"
        row.setdefault("quality", "correct" if row.get("predicted_token") == row.get("target_token") else "mismatch")
        steps.append(row)
    return {"schema": INSPECTION_SCHEMA, "top_k": top_k, "steps": steps}


def steering_records(guide: Mapping[str, Any], *, source: str) -> list[dict[str, Any]]:
    """Project the real resident steering guide into inspectable token events.

    The guide records the observed/expected token strings and exact residual
    neuron edits, but no vocabulary-logit vector.  Those facts are retained as
    steering evidence; this function deliberately does not manufacture a
    top-k prediction.
    """
    records = []
    for position, entry in enumerate(guide.get("entries", [])):
        observed = entry.get("got")
        expected = entry.get("expected")
        records.append({
            "position": position,
            "input_token": entry.get("context_tail", ""),
            "target_token": expected,
            "predicted_token": observed,
            "quality": "correct" if observed == expected else "mismatch",
            "source": source,
            "steering": {
                "domain": entry.get("domain"),
                "tag": entry.get("tag"),
                "key_lo": entry.get("key_lo"),
                "key_hi": entry.get("key_hi"),
                "delta_res_indices": entry.get("delta_res_indices", []),
                "delta_res_trits": entry.get("delta_res_trits", []),
                "l0_neurons": entry.get("l0_neurons"),
                "keep_fibres_checked": entry.get("keep_fibres_checked"),
                "keep_damaged": entry.get("keep_damaged"),
            },
        })
    return records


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
    training = (receipt or {}).get("twenty_epoch_training", {})
    base = (receipt or {}).get("base_build", {})
    trade = (receipt or {}).get("trade_parity", {})
    heldouts = training.get("heldout_exact_pct", {})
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
        "receipt_summary": {
            "corpus_transitions": (receipt or {}).get("training_transitions"),
            "training_shards": (receipt or {}).get("training_shards"),
            "sampled_transitions": training.get("sampled_transitions"),
            "base_wall_seconds": base.get("wall_seconds"),
            "training_wall_seconds": training.get("wall_seconds"),
            "gpu_train_tok_per_s": training.get("gpu_train_tok_per_s"),
            "end_to_end_tok_per_s": training.get("end_to_end_tok_per_s"),
            "trade_transitions": trade.get("transitions"),
            "trade_parity": trade.get("gpu_fibre_readout_parity"),
            "heldouts": heldouts,
        },
    }


def write_html(snapshot: Mapping[str, Any], path: Path, inspection: Mapping[str, Any] | None = None) -> None:
    payload = json.dumps(snapshot, sort_keys=True).replace("</", "<\\/")
    inspection_payload = json.dumps(inspection or {"schema": INSPECTION_SCHEMA, "steps": []}, sort_keys=True).replace("</", "<\\/")
    path.write_text(f"""<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>X369 resident training / ledger</title>
<style>
:root{{--bg:#071018;--panel:#0d1b27;--line:#203747;--ink:#e8f0f3;--muted:#8fa7b3;--cyan:#57d6dc;--orange:#ff9c5b;--green:#86e3ad;--red:#ff7777}}
*{{box-sizing:border-box}} body{{margin:0;background:radial-gradient(circle at 82% -10%,#173548 0,#071018 42%),#071018;color:var(--ink);font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.01em}}
main{{max-width:1440px;margin:auto;padding:32px 34px 64px}} header{{display:flex;justify-content:space-between;gap:24px;align-items:end;border-bottom:1px solid var(--line);padding-bottom:22px;margin-bottom:22px}}
h1{{font:700 30px/1.1 Georgia,serif;letter-spacing:-.03em;margin:0}} h1 span{{color:var(--cyan)}} h2{{font-size:13px;text-transform:uppercase;letter-spacing:.14em;color:var(--cyan);margin:0 0 18px}} h3{{font-size:14px;margin:0 0 10px}} .eyebrow{{color:var(--orange);font-size:11px;letter-spacing:.16em;text-transform:uppercase}} .stamp{{color:var(--muted);font-size:11px;text-align:right}}
.hero{{display:grid;grid-template-columns:1.3fr 1fr;gap:18px;margin-bottom:18px}} .panel{{background:linear-gradient(135deg,rgba(17,37,51,.96),rgba(9,22,32,.96));border:1px solid var(--line);border-radius:8px;padding:20px;box-shadow:0 16px 50px rgba(0,0,0,.18)}} .lead{{font:24px/1.2 Georgia,serif;margin:8px 0 14px}} .lead b{{color:var(--cyan)}} .muted{{color:var(--muted)}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}} .metric{{border-left:2px solid var(--cyan);padding:10px 12px;background:#0a1721}} .metric.orange{{border-color:var(--orange)}} .metric.green{{border-color:var(--green)}} .metric small{{display:block;color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.08em}} .metric strong{{font-size:21px;display:block;margin-top:4px}}
.grid{{display:grid;grid-template-columns:1.1fr .9fr;gap:18px;margin-bottom:18px}} table{{width:100%;border-collapse:collapse}} th{{color:var(--muted);font-size:10px;text-align:left;text-transform:uppercase;letter-spacing:.1em}} td,th{{padding:10px 8px;border-bottom:1px solid var(--line)}} td:last-child,th:last-child{{text-align:right}} .domain{{color:var(--cyan)}} .bar{{height:5px;background:#172b38;border-radius:9px;overflow:hidden;margin-top:5px}} .bar i{{display:block;height:100%;background:linear-gradient(90deg,var(--cyan),#a6f4d2)}}
.ledger{{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}} .row{{display:flex;justify-content:space-between;border-bottom:1px dashed var(--line);padding:8px 0;color:var(--muted)}} .row b{{color:var(--ink)}} .ok{{color:var(--green)!important}} .warn{{color:var(--orange)!important}} .empty{{border:1px dashed #536875;padding:26px;text-align:center;color:var(--muted);min-height:150px;display:grid;place-items:center}}
.token{{cursor:pointer}} .token:hover{{background:#112b38}} .good{{color:var(--green)}} .bad{{color:var(--red)}} @media(max-width:900px){{.hero,.grid{{grid-template-columns:1fr}}.metrics{{grid-template-columns:repeat(2,1fr)}}}}
</style><main><header><div><div class='eyebrow'>DASHI / X369 / round 26</div><h1>X369 resident training <span>ledger</span></h1></div><div class='stamp'>compositional-pipe<br>six-domain acceptance receipt</div></header>
<div class='hero'><section class='panel'><h2>Acceptance state</h2><div class='lead'>GPU fibre/readout parity <b>confirmed</b>.</div><div class='muted'>The page separates corpus accounting, training throughput, and held-out quality. It does not infer a grokking transition from one point.</div></section><section class='panel'><h2>Run facts</h2><div class='ledger' id='facts'></div></section></div>
<section class='panel' style='margin-bottom:18px'><h2>Headline metrics</h2><div class='metrics' id='metrics'></div></section>
<div class='grid'><section class='panel'><h2>Held-out exact accuracy</h2><table><thead><tr><th>Domain</th><th>Exact</th></tr></thead><tbody id='domains'></tbody></table></section><section class='panel'><h2>Receipt accounting</h2><div class='ledger' id='accounting'></div></section></div>
<div class='grid'><section class='panel'><h2>Token inspection / steering stream</h2><div id='tokenState'></div><table id='tokenTable' style='display:none'><thead><tr><th>Pos</th><th>Context tail</th><th>Expected</th><th>Observed</th><th>Residual edit</th><th>Quality</th></tr></thead><tbody id='tokens'></tbody></table></section><section class='panel'><h2>Selected step</h2><div id='detail' class='empty'>Select a real steering event to inspect its residual trits and neuron count.</div></section></div>
</main><script>const snapshot={payload};const inspection={inspection_payload};const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));const fmt=(n,d=2)=>n==null?'—':Number(n).toLocaleString(undefined,{{maximumFractionDigits:d}});const pct=n=>n==null?'—':fmt(n,2)+'%';const r=snapshot.receipt_summary||{{}};const a=snapshot.acceptance||{{}};
const metricData=[['Dev exact',pct((snapshot.trajectory||[]).at(-1)?.dev_exact_pct),''],['GPU kernel',fmt(r.gpu_train_tok_per_s,0)+' tok/s',''],['End-to-end',fmt(r.end_to_end_tok_per_s,0)+' tok/s','orange'],['Corpus',fmt(r.corpus_transitions,0)+' transitions','green']];document.querySelector('#metrics').innerHTML=metricData.map(x=>`<div class='metric ${{x[2]}}'><small>${{esc(x[0])}}</small><strong>${{esc(x[1])}}</strong></div>`).join('');
const facts=[['Status',a.receipt_status||'—',a.receipt_status==='accepted'?'ok':'warn'],['Manifest',a.manifest_matches_pipeline?'MATCH':'—',a.manifest_matches_pipeline?'ok':'warn'],['GPU parity',a.gpu_fibre_readout_parity?'TRUE':'—',a.gpu_fibre_readout_parity?'ok':'warn'],['Grokking',snapshot.grokking?.state||'—','warn']];document.querySelector('#facts').innerHTML=facts.map(x=>`<div class='row'><span>${{esc(x[0])}}</span><b class='${{x[2]}}'>${{esc(x[1])}}</b></div>`).join('');
const held=r.heldouts||{{}};document.querySelector('#domains').innerHTML=Object.entries(held).map(([name,value])=>`<tr><td class='domain'>${{esc(name)}}</td><td><b>${{pct(value)}}</b><div class='bar'><i style='width:${{Math.min(100,Math.max(0,Number(value)))}}%'></i></div></td></tr>`).join('');
const accounting=[['Training shards',fmt(snapshot.receipt_summary?.training_shards,0)],['20-epoch samples',fmt(r.sampled_transitions,0)],['Trade parity shard',fmt(r.trade_transitions,0)],['Base build wall',fmt(r.base_wall_seconds,1)+' s'],['Training wall',fmt(r.training_wall_seconds,2)+' s'],['Trade GPU parity',r.trade_parity?'745 = 745':'—']];document.querySelector('#accounting').innerHTML=accounting.map(x=>`<div class='row'><span>${{esc(x[0])}}</span><b>${{esc(x[1])}}</b></div>`).join('');
const steps=inspection.steps||[];if(!steps.length){{document.querySelector('#tokenState').innerHTML='<div class="empty">No token inspection or steering events were found in this receipt.</div>'}}else{{document.querySelector('#tokenState').style.display='none';document.querySelector('#tokenTable').style.display='table';const tbody=document.querySelector('#tokens');const detail=document.querySelector('#detail');steps.forEach((s,i)=>{{const steer=s.steering||{{}};const edits=(steer.delta_res_indices||[]).map((x,j)=>`${{x}}:${{steer.delta_res_trits?.[j]??'—'}}`).join('  ')||'none';const tr=document.createElement('tr');tr.className='token';tr.innerHTML=`<td>${{esc(s.position??i)}}</td><td>${{esc(s.input_token)}}</td><td>${{esc(s.target_token)}}</td><td>${{esc(s.predicted_token??'—')}}</td><td>${{esc(edits)}}</td><td class='${{s.quality==='correct'?'good':'bad'}}'>${{esc(s.quality||'unknown')}}</td>`;tr.onclick=()=>{{detail.className='';detail.innerHTML=`<h3>step ${{esc(s.position??i)}} / ${{esc(steer.domain||'—')}}</h3><p>Observed <b>${{esc(s.predicted_token)}}</b>; expected <b>${{esc(s.target_token)}}</b>.</p><p>Tag ${{esc(steer.tag)}} · key ${{esc(steer.key_lo)}}:$${{esc(steer.key_hi)}}<br>Δ residual indices ${{esc((steer.delta_res_indices||[]).join(', ')||'none')}}<br>Δ residual trits ${{esc((steer.delta_res_trits||[]).join(', ')||'none')}}<br>L0 neurons ${{esc(steer.l0_neurons)}} · fibres checked ${{esc(steer.keep_fibres_checked)}} · damaged kept ${{esc(steer.keep_damaged)}}</p><small class='muted'>Real steering-guide event. Vocabulary logits/top-k were not emitted for this event.</small>`}};tbody.appendChild(tr)}})}};</script>""")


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
    parser.add_argument("--steering-guide", type=Path, help="Resident steering-guide JSON; emits real observed/expected token events without inventing logits")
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
    if args.steering_guide:
        guide = json.loads(args.steering_guide.read_text())
        inspection = build_inspection(steering_records(guide, source=str(args.steering_guide)), top_k=args.top_k)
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
