#!/usr/bin/env python3
"""Generate a standalone HTML report for the three VerlTool baselines."""

from __future__ import annotations

import html
import json
import math
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "reports"
REPORT_HTML = OUT_DIR / "baseline_report_20260701.html"
REPORT_DATA = OUT_DIR / "baseline_report_20260701_data.json"


PAPER_TARGETS = {
    "search_vt_grpo_7b": {
        "NQ": 49.3,
        "TriviaQA": 66.2,
        "PopQA": 50.2,
        "HotpotQA": 44.8,
        "2Wiki": 45.3,
        "MuSiQue": 19.3,
        "Bamboogle": 46.4,
    },
    "search_r1_grpo_7b_avg": 35.0,
    "deep_snippets": {"GAIA": 32.0, "HLE": 7.8},
    "deep_qwq": {"GAIA": 34.0, "HLE": 8.4},
    "sql_vt_grpo": {
        "Spider Dev": 83.9,
        "Spider Test": 83.4,
        "Spider Realistic": 81.3,
        "Spider-DK": 71.6,
        "Spider-Syn": 73.4,
    },
}


REMOTE_COLLECTOR = r'''
import json, math, os, re, subprocess, time

BASE = "/gs/bs/tga-digitaltwin/sasya/selective-agentRL"
RUNS = {
    "search": {
        "job": "8027185",
        "name": "Search-R1 / VT-Search",
        "trainer_log": f"{BASE}/logs/search_r1_baseline/search-r1-7b-full1005-8h100-wandb-tsubame_8027185.trainer.log",
        "overrides": f"{BASE}/logs/search_r1_baseline/search-r1-7b-full1005-8h100-wandb-tsubame_8027185.overrides.txt",
        "checkpoint_root": f"{BASE}/checkpoints/search_r1_baseline/search-r1-7b-full1005-8h100-wandb-tsubame_8027185",
        "wandb_url": "https://wandb.ai/team-sasya/search_r1_baseline/runs/1huoj1tx",
    },
    "deep": {
        "job": "8033338",
        "name": "VT-DeepSearch",
        "metrics_jsonl": f"{BASE}/logs/deepsearch_repro/file_metrics/deepsearch/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338.jsonl",
        "trainer_log": f"{BASE}/logs/deepsearch_repro/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338.trainer.log",
        "overrides": f"{BASE}/logs/deepsearch_repro/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338.overrides.txt",
        "checkpoint_root": f"{BASE}/checkpoints/deepsearch_repro/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338",
        "wandb_url": "https://wandb.ai/team-sasya/deepsearch/runs/8nxnyiz3",
    },
    "sql": {
        "job": "8034476",
        "name": "VT-SQL",
        "metrics_jsonl": f"{BASE}/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.jsonl",
        "trainer_log": f"{BASE}/logs/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.trainer.log",
        "overrides": f"{BASE}/logs/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.overrides.txt",
        "checkpoint_root": f"{BASE}/checkpoints/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476",
        "wandb_url": "https://wandb.ai/team-sasya/sqlcoder/runs/iev90k7t",
    },
}

SEARCH_RESUME = {
    "job": "8045291",
    "name": "Search-R1 / VT-Search resume from global_step_60",
    "trainer_log": f"{BASE}/logs/search_r1_baseline/search-r1-7b-resume-from60-8h100-wandb-tsubame_8045291.trainer.log",
    "overrides": f"{BASE}/logs/search_r1_baseline/search-r1-7b-resume-from60-8h100-wandb-tsubame_8045291.overrides.txt",
    "checkpoint_root": f"{BASE}/checkpoints/search_r1_baseline/search-r1-7b-full1005-8h100-wandb-tsubame_8027185",
    "outer_log": f"{BASE}/logs/search_r1_resume_from60_nodef2_wandb.8045291.log",
    "wandb_url": None,
}

METRIC_RE = re.compile(r"([A-Za-z0-9_./@-]+):(-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?|nan|null)")
STEP_RE = re.compile(r"\bstep:(\d+)\b")

def run_cmd(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout

def parse_kv_text(text):
    out = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
        elif " " in line:
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            k, v = parts
        else:
            continue
        out[k.strip()] = v.strip()
    return out

def qstat_user_state(job_id):
    rc, out = run_cmd(["qstat", "-u", "ua04001"])
    if rc != 0:
        return None
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0] == job_id:
            return parts[4] if len(parts) > 4 else None
    return None

def job_status(job_id):
    q_rc, q_out = run_cmd(["qstat", "-j", job_id])
    qa_rc, qa_out = run_cmd(["qacct", "-j", job_id])
    q = parse_kv_text(q_out)
    qa = parse_kv_text(qa_out)
    qstate = qstat_user_state(job_id)
    if q_rc == 0 and "job_number:" in q_out:
        if qstate and qstate.startswith("r"):
            state = "running"
        elif qstate and "qw" in qstate:
            state = "queued"
        else:
            state = "queued_or_running"
        return {
            "state": state,
            "scheduler_state": qstate,
            "start_time": q.get("start_time            1"),
            "submission_time": q.get("submission_time"),
            "exec_host_list": q.get("exec_host_list        1"),
            "script_file": q.get("script_file"),
            "hard_resource_list": q.get("hard_resource_list"),
        }
    if qa_rc == 0 and qa:
        return {
            "state": "completed",
            "failed": qa.get("failed"),
            "exit_status": qa.get("exit_status"),
            "start_time": qa.get("start_time"),
            "end_time": qa.get("end_time"),
            "ru_wallclock": qa.get("ru_wallclock"),
            "maxvmem": qa.get("maxvmem"),
        }
    return {"state": "unknown", "qstat": q_out.strip()[:300], "qacct": qa_out.strip()[:300]}

def parse_log_records(path):
    records = []
    if not os.path.exists(path):
        return records
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "TaskRunner" not in line or "step:" not in line:
                continue
            m = STEP_RE.search(line)
            if not m:
                continue
            data = {}
            for k, raw in METRIC_RE.findall(line):
                if raw == "nan":
                    v = None
                elif raw == "null":
                    v = None
                else:
                    v = float(raw) if "." in raw or "e" in raw.lower() else int(raw)
                data[k] = v
            records.append({"step": int(m.group(1)), "data": data})
    return records

def parse_jsonl(path):
    records = []
    if not os.path.exists(path):
        return records
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                pass
    return records

def read_overrides(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out

def checkpoints(root):
    if not os.path.isdir(root):
        return []
    items = []
    for name in os.listdir(root):
        if name.startswith("global_step_"):
            items.append(name)
    return sorted(items, key=lambda s: int(s.rsplit("_", 1)[-1]) if s.rsplit("_", 1)[-1].isdigit() else -1)

def file_meta(path):
    if not os.path.exists(path):
        return {"exists": False}
    return {
        "exists": True,
        "mtime": time.strftime("%F %T %Z", time.localtime(os.path.getmtime(path))),
        "size": os.path.getsize(path),
    }

payload = {
    "remote_time": time.strftime("%F %T %Z"),
    "runs": {},
    "search_resume": {
        "job_id": SEARCH_RESUME["job"],
        "name": SEARCH_RESUME["name"],
        "status": job_status(SEARCH_RESUME["job"]),
        "records": parse_log_records(SEARCH_RESUME["trainer_log"]),
        "overrides": read_overrides(SEARCH_RESUME["overrides"]),
        "checkpoints": checkpoints(SEARCH_RESUME["checkpoint_root"]),
        "trainer_log": file_meta(SEARCH_RESUME["trainer_log"]),
        "outer_log": file_meta(SEARCH_RESUME["outer_log"]),
        "paths": SEARCH_RESUME,
    },
}

for key, cfg in RUNS.items():
    metric_path = cfg.get("metrics_jsonl") or cfg.get("trainer_log")
    records = parse_jsonl(metric_path) if metric_path.endswith(".jsonl") else parse_log_records(metric_path)
    payload["runs"][key] = {
        "job_id": cfg["job"],
        "name": cfg["name"],
        "status": job_status(cfg["job"]),
        "wandb_url": cfg["wandb_url"],
        "records": records,
        "overrides": read_overrides(cfg["overrides"]),
        "checkpoints": checkpoints(cfg["checkpoint_root"]),
        "trainer_log": file_meta(cfg.get("trainer_log", "")),
        "metric_file": file_meta(metric_path),
        "paths": cfg,
    }

print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
'''


def run_remote_collector() -> dict[str, Any]:
    proc = subprocess.run(
        ["ssh", "tsubame", "python3", "-"],
        input=REMOTE_COLLECTOR,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"remote collector failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout)


def val(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    if isinstance(value, (int, float)) and not math.isnan(value):
        return float(value)
    return None


def series(records: list[dict[str, Any]], key: str, scale: float = 1.0) -> list[tuple[float, float]]:
    out = []
    for rec in records:
        data = rec.get("data", {})
        value = val(data, key)
        if value is not None:
            out.append((float(rec["step"]), value * scale))
    return out


def latest(records: list[dict[str, Any]], key: str, scale: float = 1.0) -> tuple[int | None, float | None]:
    points = series(records, key, scale)
    if not points:
        return None, None
    step, value = points[-1]
    return int(step), value


def best(records: list[dict[str, Any]], key: str, scale: float = 1.0) -> tuple[int | None, float | None]:
    points = series(records, key, scale)
    if not points:
        return None, None
    step, value = max(points, key=lambda x: x[1])
    return int(step), value


def average(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}%"


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def model_label(model_path: str | None) -> str:
    if not model_path:
        return "n/a"
    text = str(model_path)
    if "models--" in text and "/snapshots/" in text:
        cache_name = text.split("models--", 1)[1].split("/snapshots/", 1)[0]
        return cache_name.replace("--", "/")
    if not text.startswith("/"):
        return text
    return Path(text).name or text


def display_status(run: dict[str, Any]) -> str:
    status = run.get("status", {})
    state = status.get("state", "unknown")
    scheduler_state = status.get("scheduler_state")
    if state == "queued":
        return f"queued ({scheduler_state})" if scheduler_state else "queued"
    if state == "running":
        return f"running ({scheduler_state})" if scheduler_state else "running"
    exit_status = status.get("exit_status")
    if state == "completed" and exit_status not in (None, "", "0"):
        return f"stopped (exit {exit_status})"
    return state


def merge_step_records(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for group in groups:
        for rec in group:
            step = rec.get("step")
            if not isinstance(step, int):
                continue
            if step not in by_step:
                ordered.append(rec)
            by_step[step] = rec
    return sorted((by_step[rec["step"]] for rec in ordered), key=lambda rec: rec["step"])


def polyline(points: list[tuple[float, float]], x_min: float, x_max: float, y_min: float, y_max: float, w: int, h: int, pad: int) -> str:
    if not points:
        return ""
    coords = []
    for x, y in points:
        sx = pad + (x - x_min) / max(x_max - x_min, 1e-9) * (w - 2 * pad)
        sy = h - pad - (y - y_min) / max(y_max - y_min, 1e-9) * (h - 2 * pad)
        coords.append(f"{sx:.1f},{sy:.1f}")
    return " ".join(coords)


def line_chart(
    title: str,
    ylabel: str,
    series_defs: list[dict[str, Any]],
    target_lines: list[dict[str, Any]] | None = None,
    width: int = 920,
    height: int = 330,
    y_min: float | None = None,
    y_max: float | None = None,
) -> str:
    target_lines = target_lines or []
    all_points = [p for s in series_defs for p in s["points"]]
    all_y = [p[1] for p in all_points] + [t["value"] for t in target_lines]
    all_x = [p[0] for p in all_points]
    if not all_x or not all_y:
        return f"<div class='empty-chart'>No data for {esc(title)}</div>"
    x_min, x_max = min(all_x), max(all_x)
    if x_min == x_max:
        x_max += 1
    y0 = min(all_y) if y_min is None else y_min
    y1 = max(all_y) if y_max is None else y_max
    if y0 == y1:
        y1 += 1
    span = y1 - y0
    y0 = max(0, y0 - span * 0.08) if y_min is None else y_min
    y1 = y1 + span * 0.12 if y_max is None else y_max
    pad = 48
    grid = []
    for i in range(5):
        y = y0 + (y1 - y0) * i / 4
        sy = height - pad - (y - y0) / (y1 - y0) * (height - 2 * pad)
        grid.append(f"<line class='grid' x1='{pad}' x2='{width-pad}' y1='{sy:.1f}' y2='{sy:.1f}'/>")
        grid.append(f"<text class='axis-label' x='{pad-10}' y='{sy+4:.1f}' text-anchor='end'>{y:.1f}</text>")
    for i in range(5):
        x = x_min + (x_max - x_min) * i / 4
        sx = pad + (x - x_min) / (x_max - x_min) * (width - 2 * pad)
        grid.append(f"<text class='axis-label' x='{sx:.1f}' y='{height-pad+24}' text-anchor='middle'>{x:.0f}</text>")
    paths = []
    for s in series_defs:
        pts = polyline(s["points"], x_min, x_max, y0, y1, width, height, pad)
        paths.append(f"<polyline class='chart-line' points='{pts}' fill='none' stroke='{s['color']}'/>")
        for x, y in s["points"]:
            sx = pad + (x - x_min) / (x_max - x_min) * (width - 2 * pad)
            sy = height - pad - (y - y0) / (y1 - y0) * (height - 2 * pad)
            paths.append(f"<circle cx='{sx:.1f}' cy='{sy:.1f}' r='3.6' fill='{s['color']}'><title>{esc(s['name'])}: step {x:.0f}, {y:.2f}</title></circle>")
    target_items = []
    for t in target_lines:
        y = t["value"]
        sy = height - pad - (y - y0) / (y1 - y0) * (height - 2 * pad)
        target_items.append((t, sy))
        paths.append(f"<line class='target-line' x1='{pad}' x2='{width-pad}' y1='{sy:.1f}' y2='{sy:.1f}' stroke='{t['color']}'/>")
    last_label_y = -1e9
    for t, sy in sorted(target_items, key=lambda item: item[1]):
        label_y = max(sy - 6, last_label_y + 14)
        label_y = min(label_y, height - pad + 34)
        last_label_y = label_y
        paths.append(f"<text class='target-label' x='{width-pad-4}' y='{label_y:.1f}' text-anchor='end' fill='{t['color']}'>{esc(t['name'])} {t['value']:.1f}</text>")
    legend = "".join(
        f"<span><i style='background:{s['color']}'></i>{esc(s['name'])}</span>" for s in series_defs
    )
    if target_lines:
        legend += "".join(
            f"<span><i class='dash' style='background:{t['color']}'></i>{esc(t['name'])}</span>" for t in target_lines
        )
    return f"""
    <figure class="chart">
      <figcaption><strong>{esc(title)}</strong><span>{esc(ylabel)}</span></figcaption>
      <svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">
        <rect class="plot-bg" x="{pad}" y="{pad/2}" width="{width-2*pad}" height="{height-pad*1.5}"/>
        {''.join(grid)}
        <line class="axis" x1="{pad}" x2="{width-pad}" y1="{height-pad}" y2="{height-pad}"/>
        <line class="axis" x1="{pad}" x2="{pad}" y1="{pad/2}" y2="{height-pad}"/>
        {''.join(paths)}
      </svg>
      <div class="legend">{legend}</div>
    </figure>
    """


def bar_chart(title: str, rows: list[tuple[str, float | None, float | None]], width: int = 920) -> str:
    max_v = max([v for _, a, b in rows for v in (a, b) if v is not None] + [1])
    items = []
    for name, current, target in rows:
        cur_w = 0 if current is None else current / max_v * 100
        tar_w = 0 if target is None else target / max_v * 100
        gap = None if current is None or target is None else current - target
        cls = "good" if gap is not None and gap >= 0 else "warn"
        items.append(f"""
          <div class="bar-row">
            <div class="bar-name">{esc(name)}</div>
            <div class="bar-track">
              <div class="bar target" style="width:{tar_w:.2f}%"></div>
              <div class="bar current" style="width:{cur_w:.2f}%"></div>
            </div>
            <div class="bar-value">{pct(current)} / {pct(target)} <b class="{cls}">{fmt(gap)}</b></div>
          </div>
        """)
    return f"""
    <figure class="bar-chart" style="max-width:{width}px">
      <figcaption><strong>{esc(title)}</strong><span>current / paper target / gap</span></figcaption>
      <div class="bar-legend"><span><i class="current-swatch"></i>current</span><span><i class="target-swatch"></i>paper</span></div>
      {''.join(items)}
    </figure>
    """


def table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def metric_snapshot(data: dict[str, Any]) -> dict[str, Any]:
    runs = data["runs"]
    search = runs["search"]["records"]
    deep = runs["deep"]["records"]
    sql = runs["sql"]["records"]

    search_keys = {
        "NQ": "val-aux/searchR1_nq/score/mean@1",
        "TriviaQA": "val-aux/searchR1_triviaqa/score/mean@1",
        "PopQA": "val-aux/searchR1_popqa/score/mean@1",
        "HotpotQA": "val-aux/searchR1_hotpotqa/score/mean@1",
        "2Wiki": "val-aux/searchR1_2wikimultihopqa/score/mean@1",
        "MuSiQue": "val-aux/searchR1_musique/score/mean@1",
        "Bamboogle": "val-aux/searchR1_bamboogle/score/mean@1",
    }
    deep_keys = {
        "GAIA": "val-aux/gaia/accuracy/mean@1",
        "HLE": "val-aux/hle/accuracy/mean@1",
        "WebWalker": "val-aux/webwalker/accuracy/mean@1",
        "XBench": "val-aux/xbench/accuracy/mean@1",
    }
    sql_keys = {
        "Spider Dev": "val-aux/spider_dev/accuracy/mean@1",
        "Spider Test": "val-aux/spider_test/accuracy/mean@1",
        "Spider Realistic": "val-aux/spider_realistic/accuracy/mean@1",
        "Spider-DK": "val-aux/spider_dk/accuracy/mean@1",
        "Spider-Syn": "val-aux/spider_syn/accuracy/mean@1",
    }

    search_latest = {k: latest(search, key, 100)[1] for k, key in search_keys.items()}
    deep_latest = {k: latest(deep, key, 100)[1] for k, key in deep_keys.items()}
    sql_latest = {k: latest(sql, key, 100)[1] for k, key in sql_keys.items()}

    return {
        "search_keys": search_keys,
        "deep_keys": deep_keys,
        "sql_keys": sql_keys,
        "search_latest": search_latest,
        "deep_latest": deep_latest,
        "sql_latest": sql_latest,
        "search_avg": average(list(search_latest.values())),
        "deep_avg_paper_pair": average([deep_latest.get("GAIA"), deep_latest.get("HLE")]),
        "sql_avg": average(list(sql_latest.values())),
    }


def build_report(data: dict[str, Any]) -> str:
    snap = metric_snapshot(data)
    runs = data["runs"]
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    search_resume = data.get("search_resume", {})
    search_base_records = runs["search"]["records"]
    search_resume_records = search_resume.get("records", [])
    search_records = merge_step_records(search_base_records, search_resume_records)
    deep_records = runs["deep"]["records"]
    sql_records = runs["sql"]["records"]
    models = {
        key: model_label(runs[key]["overrides"].get("actor_rollout_ref.model.path"))
        for key in ("search", "deep", "sql")
    }
    deep_eval_setting = "training validation uses snippet/cache path; QwQ-32B is paper eval summarizer, not the trained policy"
    resume_job_id = search_resume.get("job_id", "8045291")
    resume_state = display_status({"status": search_resume.get("status", {})})
    resume_log_ready = search_resume.get("trainer_log", {}).get("exists") or search_resume.get("outer_log", {}).get("exists")
    if search_resume_records:
        resume_note = f"resume job {resume_job_id} has produced {len(search_resume_records)} parsed metric rows; merged into Search curves"
    elif resume_log_ready:
        resume_note = f"resume job {resume_job_id} has startup logs but no parsed metric row yet"
    else:
        resume_note = f"resume job {resume_job_id} is {resume_state}; no startup log or new metric row yet"

    search_target_avg = average(list(PAPER_TARGETS["search_vt_grpo_7b"].values()))
    sql_target_avg = average(list(PAPER_TARGETS["sql_vt_grpo"].values()))
    deep_target_avg = average(list(PAPER_TARGETS["deep_snippets"].values()))

    search_avg_points = []
    for rec in search_records:
        vals = [
            val(rec.get("data", {}), key) * 100
            for key in snap["search_keys"].values()
            if val(rec.get("data", {}), key) is not None
        ]
        if vals:
            search_avg_points.append((rec["step"], sum(vals) / len(vals)))
    search_val_step = int(search_avg_points[-1][0]) if search_avg_points else None

    deep_gaia = series(deep_records, snap["deep_keys"]["GAIA"], 100)
    deep_hle = series(deep_records, snap["deep_keys"]["HLE"], 100)
    sql_avg_points = []
    for rec in sql_records:
        vals = [
            val(rec.get("data", {}), key) * 100
            for key in snap["sql_keys"].values()
            if val(rec.get("data", {}), key) is not None
        ]
        if vals:
            sql_avg_points.append((rec["step"], sum(vals) / len(vals)))

    search_training = series(search_records, "critic/score/mean", 100)
    deep_training = series(deep_records, "critic/score/mean", 100)
    sql_training = series(sql_records, "critic/score/mean", 100)
    deep_train_best_step, deep_train_best_val = best(deep_records, "critic/score/mean", 100)
    deep_train_last = deep_training[-1][1] if deep_training else None

    search_rows = []
    for name, target in PAPER_TARGETS["search_vt_grpo_7b"].items():
        cur = snap["search_latest"][name]
        search_rows.append([esc(name), pct(cur), pct(target), f"<span class='{ 'good' if cur is not None and cur >= target else 'warn' }'>{fmt(None if cur is None else cur-target)}</span>"])

    deep_rows = []
    for name, target in PAPER_TARGETS["deep_snippets"].items():
        cur = snap["deep_latest"][name]
        b_step, b_val = best(deep_records, snap["deep_keys"][name], 100)
        deep_rows.append([esc(name), pct(cur), f"{pct(b_val)} @ {b_step}", pct(target), f"<span class='warn'>{fmt(None if cur is None else cur-target)}</span>"])

    sql_rows = []
    for name, target in PAPER_TARGETS["sql_vt_grpo"].items():
        cur = snap["sql_latest"][name]
        b_step, b_val = best(sql_records, snap["sql_keys"][name], 100)
        sql_rows.append([esc(name), pct(cur), f"{pct(b_val)} @ {b_step}", pct(target), f"<span class='{ 'good' if cur is not None and cur >= target else 'warn' }'>{fmt(None if cur is None else cur-target)}</span>"])

    hparam_keys = [
        ("Model", "actor_rollout_ref.model.path"),
        ("Reward", "reward_model.reward_manager"),
        ("Algorithm", "algorithm.adv_estimator"),
        ("Train batch", "data.train_batch_size"),
        ("N samples", "actor_rollout_ref.rollout.n"),
        ("PPO mini batch", "actor_rollout_ref.actor.ppo_mini_batch_size"),
        ("LR", "actor_rollout_ref.actor.optim.lr"),
        ("Temperature", "actor_rollout_ref.rollout.temperature"),
        ("Top-p", "actor_rollout_ref.rollout.top_p"),
        ("Val temperature", "actor_rollout_ref.rollout.val_kwargs.temperature"),
        ("Val top-p", "actor_rollout_ref.rollout.val_kwargs.top_p"),
        ("Max turns", "actor_rollout_ref.agent.max_turns"),
        ("Prompt / response", ("data.max_prompt_length", "data.max_response_length")),
        ("Action / obs", ("actor_rollout_ref.agent.max_action_length", "actor_rollout_ref.agent.max_obs_length")),
        ("vLLM memory", "actor_rollout_ref.rollout.gpu_memory_utilization"),
        ("Topology", ("trainer.nnodes", "trainer.n_gpus_per_node")),
        ("Save/test freq", ("trainer.save_freq", "trainer.test_freq")),
        ("Total epochs", "trainer.total_epochs"),
        ("Total training steps", "trainer.total_training_steps"),
    ]
    hparam_rows = []
    for label, key in hparam_keys:
        row = [esc(label)]
        for run_key in ("search", "deep", "sql"):
            ov = runs[run_key]["overrides"]
            if isinstance(key, tuple):
                value = " / ".join(ov.get(k, "n/a") for k in key)
            else:
                value = ov.get(key, "n/a")
            row.append(esc(value))
        hparam_rows.append(row)
    hparam_rows.append([
        "Observed metric steps",
        esc(search_records[-1]["step"] if search_records else "n/a"),
        esc(deep_records[-1]["step"] if deep_records else "n/a"),
        esc(sql_records[-1]["step"] if sql_records else "n/a"),
    ])

    status_cards = [
        ("Search-R1 / VT-Search", f"{display_status(runs['search'])}; resume {resume_state}", models["search"], f"step {search_records[-1]['step'] if search_records else 'n/a'} / 1005; {resume_note}", f"val step {fmt(search_val_step)} avg {fmt(snap['search_avg'])}% vs paper {fmt(search_target_avg)}%"),
        ("VT-DeepSearch", display_status(runs["deep"]), models["deep"], f"last metric step {deep_records[-1]['step'] if deep_records else 'n/a'} / planned 100", f"GAIA/HLE val {fmt(snap['deep_avg_paper_pair'])}%; reward best {fmt(deep_train_best_val)}% @ {deep_train_best_step}"),
        ("VT-SQL", display_status(runs["sql"]), models["sql"], f"step {sql_records[-1]['step'] if sql_records else 'n/a'} final", f"avg {fmt(snap['sql_avg'])}% vs paper {fmt(sql_target_avg)}%"),
    ]
    cards_html = "".join(f"""
      <article class="status-card">
        <div class="eyebrow">{esc(state)}</div>
        <h3>{esc(title)}</h3>
        <p class="model-line">Model: <code>{esc(model)}</code></p>
        <p>{esc(progress)}</p>
        <strong>{esc(summary)}</strong>
      </article>
    """ for title, state, model, progress, summary in status_cards)

    search_chart = line_chart(
        "Search-R1 Validation Average vs Paper",
        "Exact-match / reward score (%)",
        [{"name": "current validation avg", "points": search_avg_points, "color": "#0f766e"}],
        [
            {"name": "VT-Search GRPO avg (Qwen2.5-7B)", "value": search_target_avg or 0, "color": "#b45309"},
            {"name": "Search-R1 GRPO avg (Qwen2.5-7B)", "value": PAPER_TARGETS["search_r1_grpo_7b_avg"], "color": "#7c3aed"},
        ],
        y_min=0,
        y_max=70,
    )
    search_train_chart = line_chart(
        "Search-R1 Training Reward",
        "critic/score/mean (%)",
        [{"name": "Search-R1", "points": search_training, "color": "#0f766e"}],
        y_min=0,
        y_max=65,
    )
    deep_train_chart = line_chart(
        "DeepSearch Training Reward",
        "critic/score/mean (%)",
        [{"name": "DeepSearch", "points": deep_training, "color": "#2563eb"}],
        y_min=0,
        y_max=48,
    )
    sql_train_chart = line_chart(
        "SQL Training Reward",
        "critic/score/mean (%)",
        [{"name": "SQL", "points": sql_training, "color": "#be123c"}],
        y_min=55,
        y_max=86,
    )
    deep_chart = line_chart(
        "DeepSearch Training-Time Validation vs Paper Eval",
        "Accuracy (%)",
        [
            {"name": "GAIA current val", "points": deep_gaia, "color": "#2563eb"},
            {"name": "HLE current val", "points": deep_hle, "color": "#0891b2"},
        ],
        [
            {"name": "GAIA Snippets (Qwen3-8B)", "value": PAPER_TARGETS["deep_snippets"]["GAIA"], "color": "#b45309"},
            {"name": "HLE Snippets (Qwen3-8B)", "value": PAPER_TARGETS["deep_snippets"]["HLE"], "color": "#a16207"},
            {"name": "GAIA +QwQ (Qwen3-8B + QwQ-32B eval)", "value": PAPER_TARGETS["deep_qwq"]["GAIA"], "color": "#7c3aed"},
            {"name": "HLE +QwQ (Qwen3-8B + QwQ-32B eval)", "value": PAPER_TARGETS["deep_qwq"]["HLE"], "color": "#6d28d9"},
        ],
        y_min=0,
        y_max=38,
    )
    sql_chart = line_chart(
        "SQL Validation Average vs Paper",
        "Execution accuracy / pass rate (%)",
        [{"name": "Spider-family avg", "points": sql_avg_points, "color": "#be123c"}],
        [{"name": "VT-SQL avg (Qwen2.5-Coder-7B-Instruct)", "value": sql_target_avg or 0, "color": "#b45309"}],
        y_min=55,
        y_max=86,
    )

    search_bars = bar_chart(
        f"Search-R1 Step-{fmt(search_val_step)} Per-Dataset Alignment",
        [(name, snap["search_latest"][name], target) for name, target in PAPER_TARGETS["search_vt_grpo_7b"].items()],
    )
    sql_bars = bar_chart(
        "SQL Final Per-Dataset Alignment",
        [(name, snap["sql_latest"][name], target) for name, target in PAPER_TARGETS["sql_vt_grpo"].items()],
    )

    source_rows = []
    for key in ("search", "deep", "sql"):
        run = runs[key]
        source_rows.append([
            esc(run["name"]),
            esc(models[key]),
            esc(run["job_id"]),
            esc(display_status(run)),
            f"<a href='{esc(run['wandb_url'])}'>{esc(run['wandb_url'])}</a>",
            esc(run["metric_file"].get("mtime", "n/a")),
            esc(", ".join(run["checkpoints"][-3:]) or "n/a"),
        ])
        if key == "search":
            source_rows.append([
                esc(search_resume.get("name", "Search-R1 resume")),
                esc(models["search"]),
                esc(resume_job_id),
                esc(resume_state),
                "pending" if not search_resume.get("paths", {}).get("wandb_url") else f"<a href='{esc(search_resume['paths']['wandb_url'])}'>{esc(search_resume['paths']['wandb_url'])}</a>",
                esc(search_resume.get("trainer_log", {}).get("mtime") or search_resume.get("outer_log", {}).get("mtime", "n/a")),
                esc(", ".join(search_resume.get("checkpoints", [])[-3:]) or "n/a"),
            ])

    css = """
    :root {
      --ink: #172026;
      --muted: #5f6c72;
      --line: #d7dde0;
      --paper: #f7f5ef;
      --panel: #ffffff;
      --teal: #0f766e;
      --blue: #2563eb;
      --rose: #be123c;
      --gold: #b45309;
      --violet: #7c3aed;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: #f0f3f4;
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, #13262a 0%, #1f3531 52%, #46351f 100%);
      color: white;
      padding: 44px 56px 38px;
    }
    header h1 { margin: 0; font-size: 40px; letter-spacing: 0; }
    header p { max-width: 980px; color: #dbe7e5; font-size: 16px; margin: 14px 0 0; }
    main { padding: 28px 56px 56px; }
    section { max-width: 1180px; margin: 0 auto 28px; }
    .status-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-top: -54px; }
    .status-card, .panel, .chart, .bar-chart {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 10px 28px rgba(23, 32, 38, 0.08);
    }
    .status-card { padding: 20px; min-height: 160px; }
    .status-card h3 { margin: 6px 0 12px; font-size: 21px; }
    .status-card p { margin: 0 0 12px; color: var(--muted); }
    .status-card strong { font-size: 16px; }
    .model-line { font-size: 13px; }
    .eyebrow { text-transform: uppercase; color: var(--teal); font-weight: 800; font-size: 12px; letter-spacing: .08em; }
    .panel { padding: 22px; }
    h2 { font-size: 24px; margin: 0 0 12px; }
    h3 { font-size: 18px; margin: 18px 0 10px; }
    .note { color: var(--muted); margin: 0 0 14px; }
    .curve-group { padding-top: 10px; }
    .curve-group + .curve-group { margin-top: 26px; padding-top: 24px; border-top: 1px solid var(--line); }
    .curve-group h3 { margin-top: 0; }
    .chart, .bar-chart { padding: 16px 18px 18px; margin: 18px 0; }
    figcaption { display: flex; justify-content: space-between; gap: 16px; align-items: baseline; margin-bottom: 10px; }
    figcaption span { color: var(--muted); font-size: 13px; }
    svg { display: block; width: 100%; height: auto; }
    .plot-bg { fill: #fbfcfc; stroke: #edf1f2; }
    .grid { stroke: #e6ebed; stroke-width: 1; }
    .axis { stroke: #809097; stroke-width: 1.1; }
    .axis-label { fill: #68767c; font-size: 11px; }
    .chart-line { stroke-width: 2.6; stroke-linejoin: round; stroke-linecap: round; }
    .target-line { stroke-width: 1.8; stroke-dasharray: 7 6; }
    .target-label { font-size: 11px; font-weight: 700; }
    .legend, .bar-legend { display: flex; flex-wrap: wrap; gap: 12px; color: var(--muted); font-size: 13px; }
    .legend span, .bar-legend span { display: inline-flex; align-items: center; gap: 6px; }
    .legend i, .bar-legend i { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
    .legend .dash { height: 3px; border-radius: 2px; }
    .bar-row { display: grid; grid-template-columns: 150px minmax(220px, 1fr) 190px; gap: 12px; align-items: center; padding: 8px 0; border-top: 1px solid #eef2f3; }
    .bar-name { font-weight: 700; }
    .bar-track { position: relative; height: 24px; background: #eef2f3; border-radius: 5px; overflow: hidden; }
    .bar { position: absolute; top: 0; left: 0; height: 100%; }
    .bar.current { background: rgba(15, 118, 110, 0.78); height: 12px; top: 6px; }
    .bar.target { background: rgba(180, 83, 9, 0.38); }
    .current-swatch { background: rgba(15, 118, 110, 0.78); }
    .target-swatch { background: rgba(180, 83, 9, 0.38); }
    .bar-value { color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }
    .good { color: #047857; }
    .warn { color: #b91c1c; }
    .table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; background: white; }
    table { border-collapse: collapse; width: 100%; font-size: 14px; }
    th, td { padding: 10px 12px; border-bottom: 1px solid #edf1f2; text-align: left; vertical-align: top; }
    th { background: #f7f9f9; font-size: 12px; text-transform: uppercase; color: #55646a; letter-spacing: .04em; }
    code { background: #eef2f3; border-radius: 4px; padding: 2px 5px; }
    a { color: #0f5fb8; text-decoration: none; }
    .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
    footer { max-width: 1180px; margin: 28px auto 0; color: var(--muted); font-size: 13px; }
    @media (max-width: 900px) {
      header, main { padding-left: 20px; padding-right: 20px; }
      .status-grid, .two-col { grid-template-columns: 1fr; }
      .bar-row { grid-template-columns: 1fr; }
      .bar-value { text-align: left; }
    }
    """

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VerlTool Baseline Reproduction Report</title>
  <style>{css}</style>
</head>
<body>
  <header>
    <h1>VerlTool Baseline Reproduction Report</h1>
    <p>Search-R1 / VT-Search, VT-DeepSearch, and VT-SQL reproduction status aligned to the VerlTool paper. Generated {esc(generated_at)}; remote snapshot {esc(data['remote_time'])}.</p>
  </header>
  <main>
    <section class="status-grid">{cards_html}</section>

    <section class="panel">
      <h2>Executive Readout</h2>
      <p class="note">论文目标来自本地论文 PDF 的 Table 5 / 6 / 7。Search-R1 原 job 已被 TSUBAME walltime 停止，日志到 step 68、可靠 checkpoint 到 step 60；已提交 resume job {esc(resume_job_id)}，当前状态为 {esc(resume_state)}。DeepSearch 已 exit 0 但实际最后 metric 是 step 80，该停止点来自 10 个 epoch 的 dataloader 批次用尽，而不是训练曲线已经收敛或达到 100-step 上限。SQL 已完成并接近论文结果。</p>
      {table(["Task", "Model", "Current", "Paper Target", "Gap / Note"], [
        ["Search-R1 / VT-Search", f"<code>{esc(models['search'])}</code>", f"val avg {fmt(snap['search_avg'])}% at step {fmt(search_val_step)}; train step {search_records[-1]['step'] if search_records else 'n/a'}; checkpoint step 60; resume {esc(resume_state)}", f"VT-Search GRPO avg {fmt(search_target_avg)}%", f"<span class='warn'>{fmt(None if snap['search_avg'] is None or search_target_avg is None else snap['search_avg']-search_target_avg)} pp</span>; {esc(resume_note)}"],
        ["VT-DeepSearch", f"<code>{esc(models['deep'])}</code>", f"GAIA/HLE avg {fmt(snap['deep_avg_paper_pair'])}% at step 80; train reward {fmt(deep_train_last)}%, best {fmt(deep_train_best_val)}% @ {deep_train_best_step}", f"Snippets-only avg {fmt(deep_target_avg)}%; +QwQ-32B is an eval setting", f"<span class='warn'>{fmt(None if snap['deep_avg_paper_pair'] is None or deep_target_avg is None else snap['deep_avg_paper_pair']-deep_target_avg)} pp</span>; {esc(deep_eval_setting)}; reward curve has not shown a stable plateau"],
        ["VT-SQL", f"<code>{esc(models['sql'])}</code>", f"Spider-family avg {fmt(snap['sql_avg'])}% final step 60", f"VT-SQL GRPO avg {fmt(sql_target_avg)}%", f"<span class='warn'>{fmt(None if snap['sql_avg'] is None or sql_target_avg is None else snap['sql_avg']-sql_target_avg)} pp</span>; close to paper"],
      ])}
    </section>

    <section class="panel">
      <h2>Key Curves</h2>
      <div class="curve-group">
        <h3>Search-R1 / VT-Search</h3>
        <p class="note">Policy model <code>{esc(models['search'])}</code>. Paper reference lines are Qwen2.5-7B rows from Table 5.</p>
        {search_chart}
        {search_train_chart}
      </div>
      <div class="curve-group">
        <h3>VT-DeepSearch</h3>
        <p class="note">Policy model <code>{esc(models['deep'])}</code>. Snippets references use Qwen3-8B; <code>+QwQ-32B</code> is an evaluation-time summarizer setting.</p>
        {deep_train_chart}
        {deep_chart}
      </div>
      <div class="curve-group">
        <h3>VT-SQL</h3>
        <p class="note">Policy model <code>{esc(models['sql'])}</code>. Paper reference line is the Qwen2.5-Coder-7B-Instruct row from Table 6.</p>
        {sql_chart}
        {sql_train_chart}
      </div>
    </section>

    <section class="panel">
      <h2>Paper Alignment Tables</h2>
      <h3>Search-R1 / VT-Search</h3>
      <p class="note">The current Search validation has reached step {fmt(search_val_step)}. The paper row is Table 5, Qwen2.5-7B, VT-Search-base (GRPO). The original job stopped before the intended 1005-step target due to walltime; the latest saved checkpoint is global_step_60. Resume job {esc(resume_job_id)} is currently {esc(resume_state)}; parsed resume metric rows: {len(search_resume_records)}.</p>
      {table(["Dataset", "Current", "Paper", "Gap"], search_rows)}
      {search_bars}

      <h3>VT-DeepSearch</h3>
      <p class="note">DeepSearch policy/base model is aligned with the paper: the paper says VT-DeepSearch starts from Qwen3-8B, local <code>train_8b.sh</code> uses <code>Qwen/Qwen3-8B</code>, and this run used the cached <code>Qwen/Qwen3-8B</code> snapshot. The paper's <code>+ QwQ-32B</code> row is an evaluation-time summarization/browser-agent setting, not the RL-trained policy model. Current training validation uses cached/snippet-only search behavior; the README says official eval enables further snippet processing and optionally QwQ-32B summarization, so the training-time curve is not a final paper-score evaluation. This run consumed the available 10-epoch dataloader schedule: 1071 train rows, batch 128, <code>drop_last=True</code> gives 8 updates per epoch and 80 updates total, so the job stopped before the configured 100-step cap. The reward curve was still active rather than clearly plateaued.</p>
      {table(["Benchmark", "Current", "Best During Run", "Paper Snippets-Only", "Gap"], deep_rows)}

      <h3>VT-SQL</h3>
      <p class="note">The SQL run completed with qacct failed=0 and exit_status=0. Step 50 is slightly better than step 60 on Spider Test and Spider Realistic, which is worth noting if the paper allows best-checkpoint selection.</p>
      {table(["Dataset", "Current Final", "Best During Run", "Paper", "Gap"], sql_rows)}
      {sql_bars}
    </section>

    <section class="panel">
      <h2>Run Metadata</h2>
      {table(["Run", "Model", "Job", "State", "W&B", "Metric mtime", "Recent checkpoints"], source_rows)}
    </section>

    <section class="panel">
      <h2>Hyperparameters Appendix</h2>
      <p class="note">Values are parsed from the submitted run override files on TSUBAME. Topology is reported as <code>nnodes / n_gpus_per_node</code>.</p>
      {table(["Parameter", "Search-R1 / VT-Search", "VT-DeepSearch", "VT-SQL"], hparam_rows)}
    </section>

    <section class="panel">
      <h2>Caveats And Next Checks</h2>
      <ul>
        <li>Search-R1 original job 8027185 stopped with nonzero exit after the 24h walltime. It reached logged train step 68 and validation step {fmt(search_val_step)}, but the latest saved checkpoint is global_step_60; do not treat the current gap as a final 1005-step result.</li>
        <li>Search-R1 resume job {esc(resume_job_id)} has been submitted from global_step_60 and is currently {esc(resume_state)}. Startup verification is still pending until allocation starts: checkpoint precheck, Ray/vLLM/tool server startup, W&B run creation, and first resumed train step.</li>
        <li>DeepSearch ended cleanly at metric step 80 despite the submitted config saying 100 total steps. The current evidence points to dataloader/epoch exhaustion: official train split has 1071 rows, batch size is 128, and verl uses <code>drop_last=True</code>, yielding 8 steps per epoch and 80 updates across 10 epochs.</li>
        <li>DeepSearch policy model is aligned to the paper as <code>Qwen/Qwen3-8B</code>. Paper Table 7's <code>+ QwQ-32B</code> row requires a separate official evaluation path with QwQ-32B summarization; it is not a different trained policy model.</li>
        <li>SQL is close to the paper target; if selecting best checkpoint is legitimate under the official recipe, step 50 may slightly improve Spider Test and Spider Realistic.</li>
      </ul>
    </section>

    <footer>
      Data file: <code>{esc(REPORT_DATA.relative_to(ROOT))}</code>. HTML is standalone and does not load external JavaScript.
    </footer>
  </main>
</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = run_remote_collector()
    data["paper_targets"] = PAPER_TARGETS
    REPORT_DATA.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_HTML.write_text(build_report(data), encoding="utf-8")
    print(REPORT_HTML)
    print(REPORT_DATA)


if __name__ == "__main__":
    main()
