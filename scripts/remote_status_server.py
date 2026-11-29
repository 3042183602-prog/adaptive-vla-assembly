#!/usr/bin/env python3
"""Read-only live status page for the adaptive_vla_assembly GPU runs."""
from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path.home()
PPO_LOG = HOME / "ppo_formal.log"
FORMAL_RUN = HOME / "IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27"
EVAL1 = HOME / "m3_1_eval_formal/eval.json"
EVAL11 = HOME / "m3_1_eval_formal_11/eval.json"
EVAL11_LOG = HOME / "m3_1_eval_formal_11.log"
EVAL_FINAL = HOME / "m3_1_eval_final_20/eval.json"
EVAL_FINAL_LOG = HOME / "m3_1_eval_final_20.log"
EVAL9_LOG = HOME / "m3_1_eval_formal_20.log"
FIRST_RGB = HOME / "m3_1_real_rgb"
BATCH5 = HOME / "m3_1_real_rgb_5"


def run(cmd: list[str], timeout: float = 4.0) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (out.stdout or out.stderr).strip()
    except Exception as exc:
        return f"<{type(exc).__name__}: {exc}>"


def tail(path: Path, lines: int = 600) -> str:
    if not path.is_file():
        return ""
    try:
        data = path.read_text(errors="replace").splitlines()
        return "\n".join(data[-lines:])
    except Exception:
        return ""


def ppo_status() -> dict:
    text = tail(PPO_LOG, 800)
    epochs = re.findall(r"epoch:\s*(\d+)/(\d+)\s+frames:\s*(\d+)", text)
    best = re.findall(r"saving next best rewards:\s*\[([0-9.]+)\]", text)
    fps = re.findall(r"fps total:\s*([0-9.]+)", text)
    ckpt = FORMAL_RUN / "nn/Factory.pth"
    epoch = int(epochs[-1][0]) if epochs else None
    max_epoch = int(epochs[-1][1]) if epochs else None
    frames = int(epochs[-1][2]) if epochs else None
    best_reward = float(best[-1]) if best else None
    history = []
    current_epoch = None
    for line in text.splitlines():
        found = re.search(r"epoch:\s*(\d+)/(\d+)\s+frames:\s*(\d+)", line)
        if found:
            current_epoch = int(found.group(1))
        saved = re.search(r"saving next best rewards:\s*\[([0-9.]+)\]", line)
        if saved and current_epoch is not None:
            history.append({"epoch": current_epoch, "reward": float(saved.group(1))})
    start_ts = FORMAL_RUN.stat().st_ctime if FORMAL_RUN.exists() else None
    elapsed_s = max(0.0, time.time() - start_ts) if start_ts else None
    rate = (epoch / elapsed_s) if epoch and elapsed_s else None
    eta_s = ((max_epoch - epoch) / rate) if rate and max_epoch and epoch else None
    completed = bool(epoch and max_epoch and epoch >= max_epoch)
    return {
        "running": bool(run(["pgrep", "-f", "train.py --rl_library"]).strip()),
        "completed": completed,
        "epoch": epoch,
        "max_epoch": max_epoch,
        "frames": frames,
        "best_reward": best_reward,
        "fps_total": float(fps[-1]) if fps else None,
        "progress_pct": round(100.0 * epoch / max_epoch, 2) if epoch and max_epoch else None,
        "elapsed_hours": round(elapsed_s / 3600.0, 2) if elapsed_s else None,
        "eta_hours": round(eta_s / 3600.0, 2) if eta_s else None,
        "best_history": history[-40:],
        "checkpoint": str(ckpt),
        "checkpoint_size": ckpt.stat().st_size if ckpt.is_file() else None,
        "checkpoint_mtime": datetime.fromtimestamp(ckpt.stat().st_mtime).isoformat() if ckpt.is_file() else None,
        "log_mtime": datetime.fromtimestamp(PPO_LOG.stat().st_mtime).isoformat() if PPO_LOG.is_file() else None,
    }


def eval_file_status(path: Path) -> dict:
    if not path.is_file():
        return {"present": False}
    try:
        data = json.loads(path.read_text())
        return {
            "present": True,
            "episodes": data.get("episodes_evaluated"),
            "success_rate_any_step": data.get("success_rate_any_step"),
            "success_rate_final_step": data.get("success_rate_final_step"),
            "mean_reward": data.get("mean_reward"),
            "mean_steps": data.get("mean_steps"),
            "loaded": data.get("loaded"),
        }
    except Exception as exc:
        return {"present": False, "error": str(exc)}


def eval_log_status(path: Path) -> dict:
    if not path.is_file():
        return {"present": False, "episodes": 0}
    records = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("EP "):
            try:
                records.append(json.loads(line[3:]))
            except Exception:
                pass
    return {
        "present": bool(records),
        "episodes": len(records),
        "successes": sum(1 for item in records if item.get("success_any_step")),
        "success_rate": round(sum(1 for item in records if item.get("success_any_step")) / len(records), 6) if records else None,
    }


def collection_status(root: Path) -> dict:
    metas = sorted(root.glob("*/meta.json")) if root.is_dir() else []
    frames = len(list(root.rglob("*.jpg"))) if root.is_dir() else 0
    episodes = []
    for meta in metas:
        try:
            payload = json.loads(meta.read_text())
            episodes.append({
                "id": payload.get("episode_id"),
                "steps": payload.get("steps"),
                "success": payload.get("success", payload.get("episode_success")),
                "image_size": payload.get("image_size"),
                "jpeg_quality": payload.get("jpeg_quality"),
            })
        except Exception:
            pass
    summary = {}
    summary_path = root / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text())
        except Exception:
            pass
    return {"episodes": episodes, "frames": frames, "summary": summary}


def gpu_status() -> list[dict]:
    raw = run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"])
    rows = []
    for line in raw.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 5:
            rows.append({"index": parts[0], "name": parts[1], "memory_used": parts[2], "memory_total": parts[3], "utilization": parts[4]})
    return rows


def build_status() -> dict:
    disk = shutil.disk_usage(str(HOME))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "host": run(["hostname"]),
        "tailscale_ip": run(["tailscale", "ip", "-4"]),
        "ppo": ppo_status(),
        "evaluations": {
            "one_episode_20_41": eval_file_status(EVAL1),
            "nine_episodes_20_41_log": eval_log_status(EVAL9_LOG),
            "eleven_episodes_21_07": eval_file_status(EVAL11),
            "eleven_episodes_log": eval_log_status(EVAL11_LOG),
            "final_best_checkpoint": eval_file_status(EVAL_FINAL),
            "final_best_checkpoint_log": eval_log_status(EVAL_FINAL_LOG),
        },
        "real_rgb": {
            "first": collection_status(FIRST_RGB),
            "batch5": collection_status(BATCH5),
        },
        "gpu": gpu_status(),
        "disk": {"total_gb": round(disk.total / 1e9, 1), "used_gb": round(disk.used / 1e9, 1), "free_gb": round(disk.free / 1e9, 1)},
    }


def _value(value, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}{suffix}"
    return f"{value}{suffix}"


def _eval_line(label: str, entry: dict) -> str:
    episodes = entry.get("episodes") or 0
    successes = entry.get("successes")
    rate = entry.get("success_rate")
    if successes is None and entry.get("success_rate_any_step") is not None:
        successes = round((entry.get("success_rate_any_step") or 0) * episodes)
        rate = entry.get("success_rate_any_step")
    return (
        "<tr><td>" + html.escape(label) + "</td>"
        "<td>" + html.escape(f"{successes or 0}/{episodes}") + "</td>"
        "<td>" + html.escape("—" if rate is None else f"{rate * 100:.1f}%") + "</td></tr>"
    )


def render_sparkline(history: list[dict]) -> str:
    if len(history) < 2:
        return '<p class="muted">best reward 历史点不足，继续训练后会显示趋势。</p>'
    points = history[-30:]
    width, height, pad = 900, 150, 18
    xs = [pad + i * (width - 2 * pad) / max(1, len(points) - 1) for i in range(len(points))]
    values = [float(item["reward"]) for item in points]
    low, high = min(values), max(values)
    span = max(high - low, 1e-9)
    ys = [height - pad - (value - low) / span * (height - 2 * pad) for value in values]
    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#66e28f" />'
        for x, y in zip(xs, ys)
    )
    labels = (
        f'<text x="{pad}" y="14" fill="#8b98a8" font-size="12">{points[0]["epoch"]}</text>'
        f'<text x="{width - pad}" y="14" fill="#8b98a8" font-size="12" text-anchor="end">{points[-1]["epoch"]}</text>'
        f'<text x="{pad}" y="{height - 2}" fill="#8b98a8" font-size="12">{low:.2f}</text>'
        f'<text x="{width - pad}" y="{height - 2}" fill="#8b98a8" font-size="12" text-anchor="end">{high:.2f}</text>'
    )
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" role="img" aria-label="best reward trend">'
        f'<polyline points="{polyline}" fill="none" stroke="#66e28f" stroke-width="2.5" />'
        f'{circles}{labels}</svg>'
    )


def render_html(status: dict) -> str:
    p = status["ppo"]
    ev = status["evaluations"]
    first = status["real_rgb"]["first"]
    batch = status["real_rgb"]["batch5"]
    first_summary = first.get("summary") or {}
    batch_summary = batch.get("summary") or {}
    first_eps = len(first.get("episodes") or [])
    batch_eps = len(batch.get("episodes") or [])
    if p.get("completed"):
        ppo_state = "已完成"
    elif p.get("running"):
        ppo_state = "运行中"
    else:
        ppo_state = "已停止"
    ppo_class = "ok" if (p.get("running") or p.get("completed")) else "bad"
    eta_text = "训练已结束" if p.get("completed") else f"{_value(p.get('eta_hours'))} 小时"
    checkpoint = p.get("checkpoint") or "—"
    gpu_rows = "".join(
        "<tr><td>" + html.escape(str(g.get("index"))) + "</td>"
        "<td>" + html.escape(str(g.get("name"))) + "</td>"
        "<td>" + html.escape(f"{g.get('memory_used')} / {g.get('memory_total')}") + "</td>"
        "<td>" + html.escape(str(g.get("utilization"))) + "</td></tr>"
        for g in status.get("gpu", [])
    )
    eval_rows_list = [
        _eval_line("20:41 检查点 · 单集", ev["one_episode_20_41"]),
        _eval_line("20:41 检查点 · 9 集", ev["nine_episodes_20_41_log"]),
        _eval_line("21:07 检查点 · 11 集续跑", ev["eleven_episodes_log"]),
    ]
    if ev["final_best_checkpoint_log"].get("present"):
        eval_rows_list.append(_eval_line("最终 best 检查点 · 20 集", ev["final_best_checkpoint_log"]))
    eval_rows = "".join(eval_rows_list)
    spark = render_sparkline(p.get("best_history") or [])
    page = """<!doctype html>
<html lang="zh-CN" translate="no">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="30">
<meta name="google" content="notranslate">
<title>自适应装配 · 服务器实时状态</title>
<style>
:root{color-scheme:dark}
body{background:#0e1117;color:#d7dde5;font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;padding:28px}
.wrap{max-width:1100px;margin:auto}
h1{font-size:24px;color:#8fd3ff;margin:0 0 4px}
.sub{color:#8b98a8;margin:0 0 22px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{background:#161b22;border:1px solid #26303d;border-radius:12px;padding:18px}
.card.wide{grid-column:1/-1}
h2{font-size:15px;color:#9fb3c8;margin:0 0 12px;font-weight:600}
.big{font-size:30px;font-weight:700;margin:2px 0}
.ok{color:#66e28f}.bad{color:#ff8585}.muted{color:#8b98a8}
.progress{height:20px;background:#0b0f14;border:1px solid #26303d;border-radius:10px;overflow:hidden;margin:12px 0 8px}
.bar{height:100%;background:linear-gradient(90deg,#2f81f7,#66e28f);transition:width .5s}
.progress-meta{display:flex;gap:18px;flex-wrap:wrap;color:#9fb3c8;margin-bottom:8px}
.spark{width:100%;height:auto;background:#0b0f14;border:1px solid #26303d;border-radius:8px;margin-top:8px}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:7px 8px;border-bottom:1px solid #26303d}
th{color:#8b98a8;font-weight:500}code{word-break:break-all;color:#b9d7ff}
a{color:#8fd3ff}
@media(max-width:760px){.grid{grid-template-columns:1fr}body{padding:16px}}
</style>
</head>
<body><div class="wrap">
<h1>自适应精密装配 · 服务器实时状态</h1>
<p class="sub">只读页面 · 每 30 秒自动刷新 · 生成于 __GENERATED__ · 机器可读：<a href="/status.json">/status.json</a></p>
<div class="grid">
<div class="card">
<h2>正式 PPO · 512 envs</h2>
<div class="big __PPO_CLASS__">__PPO_STATE__</div>
<div>epoch <b>__EPOCH__</b> / __MAX_EPOCH__</div>
<div>累计 frames <b>__FRAMES__</b></div>
<div>best reward <b>__BEST__</b></div>
<div>吞吐 __FPS__ fps</div>
<div class="muted">checkpoint：<code>__CKPT__</code></div>
</div>
<div class="card">
<h2>真实 RGB 采集</h2>
<div class="big">__BATCH_DONE__ / __BATCH_TOTAL__ episode</div>
<div>原始分辨率 __IMG_SIZE__ × __IMG_SIZE__，JPEG q__QUALITY__</div>
<div>帧数 <b>__BATCH_FRAMES__</b> · 成功 episode <b>__BATCH_SUCCESS__</b></div>
<div class="muted">首条轨迹：__FIRST_FRAMES__ 帧，success=__FIRST_SUCCESS__</div>
<div class="muted">路径：<code>~/m3_1_real_rgb_5</code></div>
</div>
<div class="card wide">
<h2>正式 PPO 长训进度</h2>
<div class="progress"><div class="bar" style="width:__PCT__%"></div></div>
<div class="progress-meta">
<span>进度 <b>__PCT__%</b></span>
<span>已运行 <b>__ELAPSED__ h</b></span>
<span>剩余时间 <b>__ETA_TEXT__</b></span>
<span>当前 epoch <b>__EPOCH__ / __MAX_EPOCH__</b></span>
</div>
__SPARK__
<p class="muted">曲线是日志中的 best reward（不是每个 epoch 的训练回报）；横轴为 epoch。ETA 按当前平均速度估算，会随 GPU 竞争变化。</p>
</div>
<div class="card wide">
<h2>独立 PPO 评估</h2>
<table><thead><tr><th>批次</th><th>成功率</th><th>比例</th></tr></thead><tbody>__EVAL_ROWS__</tbody></table>
<p class="muted">20 集最终汇总尚未完成时，不把中间结果当作最终成功率。检查点版本不同会分开展示。</p>
</div>
<div class="card wide">
<h2>GPU 与磁盘</h2>
<table><thead><tr><th>GPU</th><th>型号</th><th>显存</th><th>利用率</th></tr></thead><tbody>__GPU_ROWS__</tbody></table>
<p>磁盘：已用 __DISK_USED__ GB / __DISK_TOTAL__ GB，剩余 <b>__DISK_FREE__</b> GB</p>
</div>
</div>
<p class="muted">服务器：__HOST__ · Tailscale：__TSIP__</p>
</div></body></html>"""
    replacements = {
        "__GENERATED__": html.escape(str(status.get("generated_at", "—"))),
        "__PPO_CLASS__": ppo_class,
        "__PPO_STATE__": html.escape(ppo_state),
        "__EPOCH__": _value(p.get("epoch")),
        "__MAX_EPOCH__": _value(p.get("max_epoch")),
        "__FRAMES__": f"{p.get('frames'):,}" if p.get("frames") is not None else "—",
        "__BEST__": _value(p.get("best_reward")),
        "__FPS__": _value(p.get("fps_total")),
        "__CKPT__": html.escape(checkpoint),
        "__PCT__": _value(p.get("progress_pct")),
        "__ELAPSED__": _value(p.get("elapsed_hours")),
        "__ETA__": _value(p.get("eta_hours")),
        "__ETA_TEXT__": html.escape(str(eta_text)),
        "__SPARK__": spark,
        "__BATCH_DONE__": str(batch_eps),
        "__BATCH_TOTAL__": str(batch_eps),
        "__IMG_SIZE__": str(batch_summary.get("image_size", "—")),
        "__QUALITY__": str(batch_summary.get("jpeg_quality", "—")),
        "__BATCH_FRAMES__": str(batch.get("frames", 0)),
        "__BATCH_SUCCESS__": str(batch_summary.get("successful_episodes", "—")),
        "__FIRST_FRAMES__": str(first_summary.get("total_frames", "—")),
        "__FIRST_SUCCESS__": str(first_summary.get("successful_episodes", "—")),
        "__EVAL_ROWS__": eval_rows,
        "__GPU_ROWS__": gpu_rows,
        "__DISK_USED__": _value(status.get("disk", {}).get("used_gb")),
        "__DISK_TOTAL__": _value(status.get("disk", {}).get("total_gb")),
        "__DISK_FREE__": _value(status.get("disk", {}).get("free_gb")),
        "__HOST__": html.escape(str(status.get("host", "—"))),
        "__TSIP__": html.escape(str(status.get("tailscale_ip", "—"))),
    }
    for key, value in replacements.items():
        page = page.replace(key, value)
    return page


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path not in ("/", "/status.json"):
            self.send_error(404)
            return
        status = build_status()
        if self.path == "/status.json":
            body = json.dumps(status, indent=2, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
        else:
            body = render_html(status).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        return


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8099), Handler).serve_forever()
