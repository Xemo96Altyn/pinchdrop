#!/usr/bin/env python3
"""Local scene library server: upload a photo from any device on the LAN, get a splat scene on the headset.

Why a server and not an adb push: files pushed into /sdcard/Android/data/<pkg>/files/ are owned by uid
shell and the app cannot read them (FUSE checks ownership, not mode), so the only reliable channel into
the headset is the app pulling files itself. Hence HTTP: the app polls this server's manifest, downloads
what is new, deletes what is gone, and rebuilds its scene list without a restart or a new APK.

Endpoints
    GET    /                     upload form, scene list with delete buttons, job status (auto-refresh)
    POST   /upload               multipart photo -> queued job
    GET    /api/scenes           manifest: id, title, size, mtime, job state
    GET    /api/jobs             just the job states
    DELETE /api/scenes/<id>      remove a scene (pds + jpg + json)
    GET    /files/<name>         scene payloads the headset downloads
    POST   /api/rescan           rebuild the manifest from disk

The conversion chain is the same one that produced the shipped scenes: SHARP predict, then
ply_to_splat.py, then pdsbuild.py. Override it with --pipeline if the host differs. The
server is only the orchestration and delivery layer: install ML-SHARP separately and point
--sharp-dir at it, or supply another generator with --pipeline.

    python library_server.py --sharp-dir /path/to/ml-sharp \
        --tools-dir tools --port 8080
"""
from __future__ import annotations

import argparse
import html
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from scene_progress import SceneProgress

STATE_LOCK = threading.Lock()
BUNDLED: set[str] = set()   # ids that ship inside the APK; deleting those hides them, never removes files
JOBS: dict[str, dict] = {}
JOB_QUEUE: deque[str] = deque()
_QUEUE_WORKER: threading.Thread | None = None
SCENES: dict[str, dict] = {}
OPTS: argparse.Namespace
LIB = ""

# The headset broadcasts this on the LAN and the server answers with its HTTP port, so a fresh
# install finds the library without anyone editing config.json or typing an IP.
DISCOVERY_PORTS = (47831, 47832)
DISCOVERY_REQUEST = b"PINCHDROP_DISCOVER_V1"
DISCOVERY_REPLY = b"PINCHDROP_LIBRARY_V1 "


# ----------------------------------------------------------------------------- storage

def hidden_path() -> str:
    return os.path.join(LIB, "hidden.json")


def load_hidden() -> set[str]:
    try:
        with open(hidden_path(), "r", encoding="utf-8") as f:
            return set(json.load(f))
    except (OSError, ValueError):
        return set()


def save_hidden(ids: set[str]) -> None:
    with open(hidden_path(), "w", encoding="utf-8") as f:
        json.dump(sorted(ids), f, ensure_ascii=False, indent=2)


def scene_dir() -> str:
    return os.path.join(LIB, "scenes")


def uploads_dir() -> str:
    return os.path.join(LIB, "uploads")


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:32] or "scene"


def scan() -> dict[str, dict]:
    """Manifest from disk, so a scene that exists is always listed even after a server restart."""
    out: dict[str, dict] = {}
    hidden = load_hidden()
    d = scene_dir()
    if not os.path.isdir(d):
        return out
    for name in os.listdir(d):
        if not name.endswith(".pds"):
            continue
        sid = name[:-4]
        if sid in hidden:
            continue
        pds = os.path.join(d, name)
        meta = {}
        meta_path = os.path.join(d, sid + ".json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                meta = {}
        out[sid] = {
            "id": sid,
            "title": meta.get("title", sid),
            "pds": name,
            "photo": sid + ".jpg" if os.path.isfile(os.path.join(d, sid + ".jpg")) else "",
            "size": os.path.getsize(pds),
            "mtime": int(os.path.getmtime(pds)),
            "meta": meta,
        }
    return out


def refresh() -> None:
    with STATE_LOCK:
        SCENES.clear()
        SCENES.update(scan())


# ----------------------------------------------------------------------------- pipeline

def run(cmd: list[str], log: list[str], cwd: str | None = None,
        on_line: object | None = None) -> int:
    log.append("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if OPTS.sharp_pythonpath:
        env["PYTHONPATH"] = OPTS.sharp_pythonpath + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if on_line is not None:
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                cwd=cwd, env=env, bufsize=1)
        except OSError as e:
            log.append(f"failed to start: {e}")
            return 1
        timed_out = threading.Event()

        def _kill_on_timeout() -> None:
            timed_out.set()
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(1800, _kill_on_timeout)
        timer.daemon = True
        timer.start()
        tail: deque[str] = deque(maxlen=12)
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                tail.append(line)
                on_line(line)
            rc = proc.wait()
        except OSError as e:
            log.append(f"failed while running: {e}")
            return 1
        finally:
            timer.cancel()
        for line in tail:
            log.append("  " + line)
        if timed_out.is_set():
            log.append("timed out after 1800s")
            return 1
        return rc
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=1800, cwd=cwd, env=env)
    except (OSError, subprocess.SubprocessError) as e:
        log.append(f"failed to start: {e}")
        return 1
    for line in (p.stdout or "").splitlines()[-12:]:
        log.append("  " + line)
    for line in (p.stderr or "").splitlines()[-12:]:
        log.append("  ! " + line)
    return p.returncode


def pipeline(photo: str, sid: str, title: str, log: list[str],
             progress: SceneProgress | None = None) -> bool:
    """SHARP predict -> PLY -> .splat -> .pds, the same chain the shipped scenes came from."""
    if OPTS.pipeline:
        if progress:
            progress.stage("Custom pipeline")
        cmd = OPTS.pipeline.format(photo=photo, id=sid, title=title,
                                   out_pds=os.path.join(scene_dir(), sid + ".pds"),
                                   out_jpg=os.path.join(scene_dir(), sid + ".jpg"),
                                   work=os.path.join(LIB, "work", sid))
        log.append("[pipeline] custom template")
        return run([os.environ.get("COMSPEC", "sh"), "/c", cmd]
                   if os.name == "nt" else ["sh", "-c", cmd], log) == 0

    work = os.path.join(LIB, "work", sid)
    indir = os.path.join(work, "in")
    outdir = os.path.join(work, "out")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(indir, exist_ok=True)
    os.makedirs(outdir, exist_ok=True)
    shutil.copy2(photo, os.path.join(indir, "photo.jpg"))

    py = sys.executable
    if not OPTS.sharp_dir:
        log.append("[pipeline] no --sharp-dir given, skipping SHARP")
        return False
    fill_occlusions = getattr(OPTS, "fill_occlusions", False)
    fill_mode = getattr(OPTS, "fill_mode", "inpaint")
    if fill_occlusions and fill_mode == "inpaint":
        if progress:
            progress.stage("Predicting 3D scene")
        inpaint_ply = os.path.join(outdir, "photo.ply")

        def _on_inpaint_line(line: str) -> None:
            if progress and line.startswith("PROGRESS_STAGE: Filling occlusions"):
                progress.stage("Filling occlusions")

        inpaint_cmd = [
            py,
            os.path.join(OPTS.tools_dir, "inpaint_scene.py"),
            os.path.join(indir, "photo.jpg"),
            "-o",
            inpaint_ply,
            "--sharp-dir",
            OPTS.sharp_dir,
        ]
        fill_inpainter = getattr(OPTS, "fill_inpainter", "auto")
        if fill_inpainter != "auto":
            inpaint_cmd += ["--inpainter", fill_inpainter]

        if run(inpaint_cmd, log, on_line=_on_inpaint_line) != 0:
            detail = ""
            for entry in reversed(log):
                s = entry.strip()
                if s and not s.startswith("$ "):
                    detail = s
                    break
            log.append(f"[pipeline] occlusion inpainting failed: {detail}" if detail
                       else "[pipeline] occlusion inpainting failed")
            return False
        if progress:
            progress.stage("Filling occlusions")
    else:
        # Same invocation that produced the shipped scenes: sharp's CLI with the checkout as cwd, so its
        # package resolves, plus the gsplat stub on PYTHONPATH when the host keeps one (prediction does not
        # render, but the module is imported at load).
        code = ("import sys; from sharp.cli import main_cli; "
                "sys.argv = ['sharp', 'predict', '-i', %r, '-o', %r]; main_cli()" % (indir, outdir))
        if progress:
            progress.stage("Predicting 3D scene")
        if run([py, "-c", code], log, cwd=OPTS.sharp_dir) != 0:
            log.append("[pipeline] sharp predict failed")
            return False

    ply = None
    for name in sorted(os.listdir(outdir), key=lambda n: os.path.getsize(os.path.join(outdir, n)) if n.endswith(".ply") else 0, reverse=True):
        if name.endswith(".ply"):
            ply = os.path.join(outdir, name)
            break
    if not ply:
        log.append("[pipeline] SHARP produced no .ply")
        return False

    splat = os.path.join(work, sid + ".splat")
    if progress:
        progress.stage("Converting splats")
    if run([py, os.path.join(OPTS.tools_dir, "ply_to_splat.py"), ply, "-o", splat,
            "--min-depth", "0.3"], log) != 0:
        return False
    splat_for_build = splat
    if fill_occlusions and fill_mode == "extend":
        filled_splat = os.path.join(work, sid + ".filled.splat")
        if progress:
            progress.stage("Filling occlusions")
        if run([py, os.path.join(OPTS.tools_dir, "fill_splats.py"), splat,
                "-o", filled_splat, "--radius",
                str(getattr(OPTS, "fill_radius", 24))], log) != 0:
            return False
        splat_for_build = filled_splat
    pds = os.path.join(scene_dir(), sid + ".pds")
    if progress:
        progress.stage("Building scene")
    if run([py, os.path.join(OPTS.tools_dir, "pdsbuild.py"), "build", splat_for_build, "-o", pds,
            "--max-splats", str(OPTS.max_splats), "--thinning", "random", "--min-depth", "0.3",
            "--chunk-size", "65536", "--id", sid, "--title", title, "--title-en", title,
            "--photo", sid + ".jpg"], log) != 0:
        return False

    # Photo thumb + per-scene metadata travel with the scene so the headset can build an entry
    # without being told anything by hand.
    if progress:
        progress.stage("Finalizing scene")
    try:
        from PIL import Image, ImageOps  # optional: the host already needs it for the pipeline
        im = Image.open(photo)
        im = ImageOps.exif_transpose(im)
        im.thumbnail((1280, 1280))
        im.convert("RGB").save(os.path.join(scene_dir(), sid + ".jpg"), quality=86)
    except Exception as e:  # noqa: BLE001 - a missing thumb must not fail the scene
        log.append(f"[pipeline] thumbnail skipped: {e}")
    return True


def worker(sid: str) -> None:
    job = JOBS[sid]
    progress = SceneProgress(sid, job["title"], custom=bool(OPTS.pipeline),
                             fill_occlusions=getattr(OPTS, "fill_occlusions", False),
                             fill_mode=getattr(OPTS, "fill_mode", "inpaint"))
    with STATE_LOCK:
        job["state"] = "running"
        job["started"] = time.time()
        job["progress"] = progress
    ok = False
    try:
        progress.start()
        ok = pipeline(job["photo"], sid, job["title"], job["log"], progress)
        if ok:
            progress.stage("Finalizing scene")
            meta = {"id": sid, "title": job["title"], "photo": sid + ".jpg",
                    "revealScale": OPTS.reveal_scale, "mirrorX": OPTS.mirror_x,
                    "order": int(time.time())}
            with open(os.path.join(scene_dir(), sid + ".json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            shutil.rmtree(os.path.join(LIB, "work", sid), ignore_errors=True)
            refresh()
    except Exception as e:  # noqa: BLE001 - report, never take the server down
        ok = False
        job["log"].append(f"exception: {e}")
    finally:
        if not ok:
            try:
                os.remove(os.path.join(scene_dir(), sid + ".pds"))
            except FileNotFoundError:
                pass
            except OSError as e:
                job["log"].append(f"cleanup failed: {e}")
        with STATE_LOCK:
            job["state"] = "done" if ok else "error"
            job["finished"] = time.time()
        progress.finish(ok, job["log"][-1] if job["log"] else "generation failed")


def _queue_loop() -> None:
    global _QUEUE_WORKER
    while True:
        with STATE_LOCK:
            if not JOB_QUEUE:
                _QUEUE_WORKER = None
                return
            sid = JOB_QUEUE.popleft()
            if sid not in JOBS:
                continue
        try:
            worker(sid)
        except Exception:  # noqa: BLE001 - keep draining remaining queued jobs
            pass


def enqueue_job(sid: str) -> None:
    global _QUEUE_WORKER
    with STATE_LOCK:
        JOB_QUEUE.append(sid)
        if _QUEUE_WORKER is None or not _QUEUE_WORKER.is_alive():
            _QUEUE_WORKER = threading.Thread(target=_queue_loop, name="scene-queue", daemon=True)
            _QUEUE_WORKER.start()


# ----------------------------------------------------------------------------- http

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0e0f11">
<meta name="color-scheme" content="dark">
<title>PinchDrop — Scenes</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%230e0f11'/%3E%3Crect x='6' y='8' width='16' height='16' rx='2' fill='none' stroke='%23f2f0ea' stroke-width='2'/%3E%3Cpath d='M12 6h12a2 2 0 0 1 2 2v12' fill='none' stroke='%23e6c84c' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E">
<style>
  :root {
    --bg: #0e0f11;
    --surface: #16181b;
    --surface-2: #1e2126;
    --surface-hover: #262a30;
    --border: #262a31;
    --border-strong: #393f49;
    --ink: #f2f0ea;
    --ink-2: #989ea6;
    --ink-3: #686f78;
    --accent: #f2f0ea;
    --accent-ink: #0e0f11;
    --signal: #e6c84c;
    --ok: #46b87f;
    --danger: #e05858;
    --danger-solid: #cf4343;
    --danger-surface: #281618;
    --danger-border: #4a2326;
    --radius-lg: 16px;
    --radius-md: 12px;
    --radius-sm: 8px;
    --mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
  }

  *, *::before, *::after { box-sizing: border-box; }

  html {
    background: var(--bg);
    color: var(--ink);
    -webkit-text-size-adjust: 100%;
  }

  body {
    margin: 0;
    min-height: 100dvh;
    font: 15px/1.45 var(--sans);
    background: var(--bg);
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
    -webkit-tap-highlight-color: transparent;
    padding-bottom: calc(28px + env(safe-area-inset-bottom));
  }

  button, input {
    font: inherit;
    color: inherit;
    touch-action: manipulation;
  }

  button:focus-visible, input:focus-visible, label.picker:focus-within {
    outline: 2px solid var(--signal);
    outline-offset: 2px;
  }

  /* Top bar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 20;
    background: var(--bg);
    border-bottom: 1px solid #1f2228;
    padding-top: env(safe-area-inset-top);
  }

  .topbar-inner {
    max-width: 780px;
    margin: 0 auto;
    height: 54px;
    padding: 0 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }

  .brand {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    min-width: 0;
  }

  .brand-mark {
    width: 22px;
    height: 22px;
    flex: none;
    display: block;
  }

  .brand-name {
    margin: 0;
    font-size: 16px;
    font-weight: 650;
    letter-spacing: -0.02em;
    color: var(--ink);
  }

  .topbar-right {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    flex: none;
  }

  .lang-switch {
    display: inline-flex;
    align-items: center;
    height: 30px;
    padding: 2px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
  }

  .lang-btn {
    height: 24px;
    min-width: 30px;
    padding: 0 8px;
    border: 0;
    border-radius: 999px;
    background: transparent;
    color: var(--ink-2);
    font: 600 11px/1 var(--mono);
    letter-spacing: 0.04em;
    cursor: pointer;
    transition: background-color 120ms ease, color 120ms ease;
  }

  .lang-btn:hover { color: var(--ink); }
  .lang-btn[aria-pressed="true"] {
    background: var(--ink);
    color: var(--bg);
  }

  .conn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    height: 30px;
    padding: 0 10px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
    font-size: 12px;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .conn-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ok);
    flex: none;
  }

  .conn.offline .conn-dot { background: var(--danger); }
  .conn.offline { color: var(--danger); border-color: var(--danger-border); }

  /* Main container */
  main {
    max-width: 780px;
    margin: 0 auto;
    padding: 16px 16px 0;
    display: flex;
    flex-direction: column;
    gap: 24px;
  }

  /* Upload composer */
  .composer {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .sr-file {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }

  .picker-wrap {
    position: relative;
  }

  .picker {
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
    width: 100%;
    min-height: 192px;
    padding: 28px 16px;
    border-radius: var(--radius-md);
    background: var(--bg);
    border: 1px solid var(--border);
    cursor: pointer;
    text-align: center;
    overflow: hidden;
    transition: border-color 140ms ease, background-color 140ms ease;
  }

  .picker:hover { border-color: var(--border-strong); }
  .picker:active { background: #131518; }
  .picker.drag { border-color: var(--signal); background: #151618; }
  .picker.has-file {
    padding: 0;
    min-height: 0;
    border-style: solid;
    border-color: var(--border);
    aspect-ratio: 16 / 10;
    max-height: 300px;
  }

  /* Optical viewfinder corner ticks */
  .vf-corner {
    position: absolute;
    width: 14px;
    height: 14px;
    border-color: #505865;
    border-style: solid;
    border-width: 0;
    pointer-events: none;
    transition: border-color 140ms ease;
  }
  .picker:hover .vf-corner { border-color: #7c8594; }
  .picker.drag .vf-corner { border-color: var(--signal); }
  .picker.has-file .vf-corner { display: none; }
  .vf-tl { top: 12px; left: 12px; border-top-width: 1.5px; border-left-width: 1.5px; border-top-left-radius: 3px; }
  .vf-tr { top: 12px; right: 12px; border-top-width: 1.5px; border-right-width: 1.5px; border-top-right-radius: 3px; }
  .vf-bl { bottom: 12px; left: 12px; border-bottom-width: 1.5px; border-left-width: 1.5px; border-bottom-left-radius: 3px; }
  .vf-br { bottom: 12px; right: 12px; border-bottom-width: 1.5px; border-right-width: 1.5px; border-bottom-right-radius: 3px; }

  .picker-empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 5px;
  }

  .picker-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    display: grid;
    place-items: center;
    color: var(--ink);
    margin-bottom: 4px;
  }

  .picker-title {
    font-size: 16px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--ink);
  }

  .picker-sub {
    font-size: 13px;
    color: var(--ink-2);
  }

  .preview-img {
    display: none;
    width: 100%;
    height: 100%;
    object-fit: cover;
    background: #0a0b0d;
  }

  .picker.has-file .preview-img.ready { display: block; }
  .picker.has-file .picker-empty { display: none; }

  .preview-fallback {
    display: none;
    padding: 24px 16px;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    color: var(--ink-2);
  }
  .picker.has-file.fallback .preview-fallback { display: flex; }
  .picker.has-file.fallback .preview-img { display: none; }

  .preview-meta {
    position: absolute;
    left: 10px;
    bottom: 10px;
    display: none;
    padding: 4px 8px;
    border-radius: 6px;
    background: rgba(14, 15, 17, 0.84);
    border: 1px solid rgba(255, 255, 255, 0.14);
    font: 11px/1.2 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    pointer-events: none;
  }

  .preview-actions {
    position: absolute;
    top: 10px;
    right: 10px;
    display: none;
    gap: 6px;
    z-index: 2;
  }

  .picker-wrap.has-file .preview-meta,
  .picker-wrap.has-file .preview-actions {
    display: flex;
  }

  .pill-btn {
    height: 36px;
    padding: 0 12px;
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, 0.16);
    background: rgba(14, 15, 17, 0.86);
    color: var(--ink);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
  }
  .pill-btn.icon-only { width: 36px; padding: 0; }
  .pill-btn:active { background: #000; transform: scale(0.97); }

  .field-row {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .title-input {
    width: 100%;
    height: 48px;
    padding: 0 14px;
    border-radius: var(--radius-md);
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    font-size: 16px; /* Prevents iOS Safari zoom on focus */
    transition: border-color 140ms ease;
  }

  .title-input::placeholder { color: var(--ink-3); }
  .title-input:focus { border-color: var(--ink-2); outline: none; }

  .submit-btn {
    width: 100%;
    height: 50px;
    padding: 0 18px;
    border-radius: var(--radius-md);
    border: 1px solid transparent;
    background: var(--accent);
    color: var(--accent-ink);
    font-size: 15px;
    font-weight: 650;
    letter-spacing: -0.01em;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    transition: transform 100ms ease, opacity 140ms ease, background-color 140ms ease;
  }

  .submit-btn:active:not(:disabled) { transform: scale(0.985); background: #dfdCD3; }
  .submit-btn.idle-empty {
    background: var(--surface-2);
    border-color: var(--border);
    color: var(--ink-2);
  }
  .submit-btn:disabled {
    background: var(--surface-2);
    border-color: var(--border);
    color: var(--ink-2);
    cursor: default;
  }

  /* Upload progress & feedback banner */
  .status-box {
    display: none;
    flex-direction: column;
    gap: 8px;
    padding: 10px 12px;
    border-radius: 10px;
    background: var(--bg);
    border: 1px solid var(--border);
    font-size: 13px;
  }
  .status-box.show { display: flex; }
  .status-box.ok { border-color: #214533; color: #8adbb1; }
  .status-box.err { border-color: var(--danger-border); background: var(--danger-surface); color: #f09595; }

  .status-line {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .mono-num {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }

  .bar-track {
    width: 100%;
    height: 3px;
    border-radius: 2px;
    background: var(--surface-2);
    overflow: hidden;
  }

  .bar-fill {
    height: 100%;
    width: 0%;
    background: var(--signal);
    transition: width 220ms ease;
  }

  .bar-fill.indeterminate {
    width: 34%;
    animation: slide 1.25s ease-in-out infinite;
  }

  @keyframes slide {
    0% { transform: translateX(-110%); }
    100% { transform: translateX(320%); }
  }

  /* Section headings */
  .section {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .section[hidden] { display: none; }

  .section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    padding: 0 2px;
  }

  .section-title {
    margin: 0;
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-2);
  }

  .section-count {
    font: 12px/1 var(--sans);
    font-variant-numeric: tabular-nums;
    color: var(--ink-3);
  }

  /* Active jobs */
  .jobs-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .job-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 13px 14px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }

  .job-card.error {
    border-color: var(--danger-border);
    background: var(--danger-surface);
  }

  .job-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }

  .job-title {
    font-weight: 600;
    font-size: 15px;
    color: var(--ink);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .job-pct {
    flex: none;
    font: 12px/1 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--signal);
  }

  .job-card.error .job-pct { color: var(--danger); }

  .job-sub {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 13px;
    color: var(--ink-2);
  }

  .job-err-text {
    color: #e69d9d;
    font-size: 12px;
    font-family: var(--mono);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
  }

  .job-dismiss {
    flex: none;
    height: 32px;
    padding: 0 11px;
    border-radius: 8px;
    border: 1px solid var(--danger-border);
    background: var(--bg);
    color: var(--ink);
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }

  /* Scene archive grid */
  .scenes-grid {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    grid-template-columns: 1fr;
    gap: 14px;
  }

  .scene-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }

  .scene-thumb-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 10;
    background: #0a0b0d;
    overflow: hidden;
  }

  .scene-thumb {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }

  .scene-thumb-empty {
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 6px;
    color: var(--ink-3);
    font: 12px/1 var(--mono);
  }

  .badge {
    position: absolute;
    top: 10px;
    left: 10px;
    padding: 4px 8px;
    border-radius: 6px;
    background: rgba(14, 15, 17, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.14);
    font: 11px/1.1 var(--mono);
    letter-spacing: 0.02em;
    color: var(--ink);
  }

  .scene-body {
    padding: 12px 12px 12px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }

  .scene-info {
    min-width: 0;
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }

  .scene-title {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--ink);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .scene-meta {
    font: 12px/1.3 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--ink-2);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .del-btn {
    flex: none;
    width: 40px;
    height: 40px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--ink-2);
    display: grid;
    place-items: center;
    cursor: pointer;
    transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease;
  }

  .del-btn:hover, .del-btn:active {
    background: var(--danger-surface);
    border-color: var(--danger-border);
    color: var(--danger);
  }

  .empty-state {
    background: var(--surface);
    border: 1px dashed var(--border);
    border-radius: 14px;
    padding: 36px 20px;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    color: var(--ink-2);
  }

  .empty-state strong {
    font-size: 15px;
    color: var(--ink);
    font-weight: 600;
  }

  .empty-state span {
    font-size: 13px;
    max-width: 280px;
  }

  /* Footer */
  .foot {
    margin: 4px 0 0;
    padding: 0 2px;
    font-size: 12px;
    line-height: 1.5;
    color: var(--ink-3);
  }

  /* Delete confirmation bottom sheet (mobile) / modal (desktop) */
  .sheet-backdrop {
    position: fixed;
    inset: 0;
    z-index: 50;
    background: rgba(7, 8, 10, 0.72);
    display: none;
    align-items: flex-end;
    justify-content: center;
  }

  .sheet-backdrop.open { display: flex; }

  .sheet {
    width: 100%;
    max-width: 440px;
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-bottom: 0;
    border-radius: 20px 20px 0 0;
    padding: 10px 18px calc(18px + env(safe-area-inset-bottom));
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  .sheet-handle {
    width: 36px;
    height: 4px;
    border-radius: 2px;
    background: #3a404a;
    margin: 0 auto 2px;
  }

  .sheet-scene {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px;
    border-radius: 12px;
    background: var(--bg);
    border: 1px solid var(--border);
  }

  .sheet-thumb {
    width: 56px;
    height: 40px;
    border-radius: 6px;
    object-fit: cover;
    background: #0a0b0d;
    flex: none;
  }

  .sheet-title {
    margin: 0;
    font-size: 17px;
    font-weight: 650;
    letter-spacing: -0.01em;
  }

  .sheet-desc {
    margin: 0;
    font-size: 14px;
    color: var(--ink-2);
    line-height: 1.45;
  }

  .sheet-actions {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 2px;
  }

  .btn-secondary, .btn-danger {
    height: 48px;
    border-radius: 12px;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid transparent;
  }

  .btn-secondary {
    background: var(--surface-2);
    border-color: var(--border);
    color: var(--ink);
  }

  .btn-danger {
    background: var(--danger-solid);
    color: #fff;
  }
  .btn-danger:disabled { opacity: 0.6; cursor: default; }

  /* Tablet & desktop refinements */
  @media (min-width: 640px) {
    main { padding: 24px 24px 0; gap: 28px; }
    .topbar-inner { padding: 0 24px; }
    .composer { padding: 18px; gap: 14px; }
    .field-row {
      flex-direction: row;
      align-items: stretch;
    }
    .title-input { flex: 1; height: 50px; }
    .submit-btn { width: auto; min-width: 230px; }
    .scenes-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
    .sheet-backdrop { align-items: center; padding: 20px; }
    .sheet {
      border-bottom: 1px solid var(--border-strong);
      border-radius: 18px;
      padding: 20px;
    }
    .sheet-handle { display: none; }
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <svg class="brand-mark" viewBox="0 0 24 24" aria-hidden="true">
        <rect x="2.5" y="6" width="13.5" height="13.5" rx="2.5" fill="none" stroke="#f2f0ea" stroke-width="1.8"/>
        <path d="M8.5 3.5h10.5a2.5 2.5 0 0 1 2.5 2.5v10.5" fill="none" stroke="#e6c84c" stroke-width="1.8" stroke-linecap="round"/>
      </svg>
      <h1 class="brand-name">PinchDrop</h1>
    </div>
    <div class="topbar-right">
      <div id="lang-switch" class="lang-switch" role="group" aria-label="Language">
        <button id="lang-en" class="lang-btn" type="button" data-lang="en" aria-pressed="true">EN</button>
        <button id="lang-ru" class="lang-btn" type="button" data-lang="ru" aria-pressed="false">RU</button>
      </div>
      <div id="conn" class="conn" role="status" aria-live="polite">
        <span class="conn-dot" aria-hidden="true"></span>
        <span id="conn-text">Online</span>
      </div>
    </div>
  </div>
</header>

<main>
  <form id="f" class="composer" method="post" action="/upload" enctype="multipart/form-data">
    <div id="picker-wrap" class="picker-wrap">
      <input id="photo" class="sr-file" type="file" name="photo" accept="image/*" required>
      <label id="picker" class="picker" for="photo">
        <span class="vf-corner vf-tl" aria-hidden="true"></span>
        <span class="vf-corner vf-tr" aria-hidden="true"></span>
        <span class="vf-corner vf-bl" aria-hidden="true"></span>
        <span class="vf-corner vf-br" aria-hidden="true"></span>
        <div class="picker-empty">
          <div class="picker-icon" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <rect x="3" y="5" width="18" height="14" rx="2.5"/>
              <circle cx="8.5" cy="10" r="1.5"/>
              <path d="m21 15-4.5-4.5a1.5 1.5 0 0 0-2.1 0L7 18"/>
            </svg>
          </div>
          <div id="picker-title" class="picker-title">Choose a photo</div>
          <div id="picker-sub" class="picker-sub">Library or camera · JPG, PNG, HEIC</div>
        </div>
        <img id="preview-img" class="preview-img" alt="Selected photo preview">
        <div id="preview-fallback" class="preview-fallback">
          <strong id="fallback-name"></strong>
          <span id="fallback-hint">Preview unavailable, file is ready to upload</span>
        </div>
      </label>
      <div id="preview-meta" class="preview-meta"></div>
      <div class="preview-actions">
        <button id="change-btn" class="pill-btn" type="button">Replace</button>
        <button id="clear-btn" class="pill-btn icon-only" type="button" aria-label="Remove photo">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
            <path d="M18 6 6 18M6 6l12 12"/>
          </svg>
        </button>
      </div>
    </div>

    <div class="field-row">
      <input id="title" class="title-input" type="text" name="title" maxlength="120" autocomplete="off"
             placeholder="Scene name (optional)">
      <button id="send" class="submit-btn idle-empty" type="submit">Upload &amp; render</button>
    </div>

    <div id="status-box" class="status-box" role="status" aria-live="polite">
      <div class="status-line">
        <span id="status-text"></span>
        <span id="status-pct" class="mono-num"></span>
      </div>
      <div id="status-track" class="bar-track" hidden>
        <div id="status-bar" class="bar-fill"></div>
      </div>
    </div>
  </form>

  <section id="jobs-sec" class="section" hidden>
    <div class="section-head">
      <h2 id="jobs-heading" class="section-title">Processing</h2>
      <span id="jobs-count" class="section-count"></span>
    </div>
    <ul id="jobs-list" class="jobs-list"></ul>
  </section>

  <section class="section">
    <div class="section-head">
      <h2 id="scenes-heading" class="section-title">Library</h2>
      <span id="scenes-count" class="section-count"></span>
    </div>
    <ul id="list" class="scenes-grid"></ul>
    <p id="foot" class="foot">Syncs to the headset automatically. Removing a bundled scene hides it on this server only, not from the APK.</p>
  </section>
</main>

<div id="sheet-backdrop" class="sheet-backdrop" role="dialog" aria-modal="true" aria-labelledby="sheet-title">
  <div class="sheet">
    <div class="sheet-handle" aria-hidden="true"></div>
    <h3 id="sheet-title" class="sheet-title">Delete scene?</h3>
    <div class="sheet-scene">
      <img id="sheet-thumb" class="sheet-thumb" alt="" hidden>
      <div class="scene-info">
        <div id="sheet-name" class="scene-title"></div>
        <div id="sheet-meta" class="scene-meta"></div>
      </div>
    </div>
    <p id="sheet-desc" class="sheet-desc"></p>
    <div class="sheet-actions">
      <button id="sheet-cancel" class="btn-secondary" type="button">Cancel</button>
      <button id="sheet-confirm" class="btn-danger" type="button">Delete</button>
    </div>
  </div>
</div>

<script>
// The list refreshes itself; the page never reloads. A timed location.reload() wiped the chosen file
// from the input every 4 s, so the form submitted empty and looked like "the button does nothing".
const form = document.getElementById('f');
const photoInput = document.getElementById('photo');
const titleInput = document.getElementById('title');
const pickerWrap = document.getElementById('picker-wrap');
const picker = document.getElementById('picker');
const previewImg = document.getElementById('preview-img');
const previewMeta = document.getElementById('preview-meta');
const fallbackName = document.getElementById('fallback-name');
const fallbackHint = document.getElementById('fallback-hint');
const pickerTitle = document.getElementById('picker-title');
const pickerSub = document.getElementById('picker-sub');
const changeBtn = document.getElementById('change-btn');
const clearBtn = document.getElementById('clear-btn');
const sendBtn = document.getElementById('send');
const statusBox = document.getElementById('status-box');
const statusText = document.getElementById('status-text');
const statusPct = document.getElementById('status-pct');
const statusTrack = document.getElementById('status-track');
const statusBar = document.getElementById('status-bar');
const langSwitch = document.getElementById('lang-switch');
const langBtns = langSwitch.querySelectorAll('.lang-btn');
const connEl = document.getElementById('conn');
const connText = document.getElementById('conn-text');
const jobsSec = document.getElementById('jobs-sec');
const jobsHeading = document.getElementById('jobs-heading');
const jobsCount = document.getElementById('jobs-count');
const jobsList = document.getElementById('jobs-list');
const scenesHeading = document.getElementById('scenes-heading');
const scenesCount = document.getElementById('scenes-count');
const scenesList = document.getElementById('list');
const footEl = document.getElementById('foot');
const sheetBackdrop = document.getElementById('sheet-backdrop');
const sheetTitle = document.getElementById('sheet-title');
const sheetThumb = document.getElementById('sheet-thumb');
const sheetName = document.getElementById('sheet-name');
const sheetMeta = document.getElementById('sheet-meta');
const sheetDesc = document.getElementById('sheet-desc');
const sheetCancel = document.getElementById('sheet-cancel');
const sheetConfirm = document.getElementById('sheet-confirm');

const I18N = {
  en: {
    docTitle: 'PinchDrop — Scenes',
    langAria: 'Language',
    online: 'Online',
    offline: 'Offline',
    choosePhoto: 'Choose a photo',
    pickerSub: 'Library or camera · JPG, PNG, HEIC',
    previewAlt: 'Selected photo preview',
    previewFallback: 'Preview unavailable, file is ready to upload',
    replace: 'Replace',
    removePhotoAria: 'Remove photo',
    titlePlaceholder: 'Scene name (optional)',
    defaultSuffix: ' (default)',
    uploadBtn: 'Upload & render',
    uploadingBtn: 'Uploading…',
    sendingStatus: 'Uploading photo to server…',
    queuedStatus: 'Photo queued for rendering',
    uploadErr: code => 'Upload failed (' + code + '). Please try again.',
    networkErr: 'Could not reach the server. Check Wi-Fi.',
    deleteErr: msg => 'Could not delete scene: ' + msg,
    processingHeading: 'Processing',
    libraryHeading: 'Library',
    footerNote: 'Syncs to the headset automatically. Removing a bundled scene hides it on this server only, not from the APK.',
    emptyTitle: 'Library is empty',
    emptySub: 'Choose a photo above — once rendered, the scene will appear in your headset.',
    bundledBadge: 'In APK',
    hideSceneAria: title => 'Hide scene ' + title,
    deleteSceneAria: title => 'Delete scene ' + title,
    sheetHideTitle: 'Hide bundled scene?',
    sheetDeleteTitle: 'Delete scene?',
    sheetHideDesc: 'The scene will disappear from this server, but remains built into the APK.',
    sheetDeleteDesc: 'Scene files will be deleted from the server and removed from the headset on sync.',
    cancel: 'Cancel',
    hide: 'Hide',
    hiding: 'Hiding…',
    del: 'Delete',
    deleting: 'Deleting…',
    jobError: 'Error',
    jobErrorFallback: 'Check server console for details',
    dismiss: 'Dismiss',
    waiting: 'Waiting',
    rendering: 'Rendering',
    mb: 'MB',
    kb: 'KB',
    sec: 's',
    min: 'm',
    jobsCount: n => n === 1 ? '1 job' : n + ' jobs',
    scenesCount: n => n === 1 ? '1 scene' : n + ' scenes',
    stages: {
      'Queued': 'Queued',
      'Preparing': 'Preparing photo',
      'Predicting 3D scene': 'Predicting 3D scene',
      'Converting splats': 'Converting splats',
      'Filling occlusions': 'Filling occlusions',
      'Building scene': 'Building scene',
      'Finalizing scene': 'Finalizing',
      'Custom pipeline': 'Processing scene',
    },
  },
  ru: {
    docTitle: 'PinchDrop — Сцены',
    langAria: 'Язык',
    online: 'Онлайн',
    offline: 'Офлайн',
    choosePhoto: 'Выбрать фото',
    pickerSub: 'Галерея или камера · JPG, PNG, HEIC',
    previewAlt: 'Предпросмотр выбранного фото',
    previewFallback: 'Предпросмотр недоступен, файл готов к загрузке',
    replace: 'Заменить',
    removePhotoAria: 'Убрать фото',
    titlePlaceholder: 'Название сцены (необязательно)',
    defaultSuffix: ' (по умолчанию)',
    uploadBtn: 'Загрузить и отрендерить',
    uploadingBtn: 'Загрузка…',
    sendingStatus: 'Отправка фото на сервер…',
    queuedStatus: 'Фото отправлено в очередь рендера',
    uploadErr: code => 'Ошибка загрузки (' + code + '). Попробуйте ещё раз.',
    networkErr: 'Не удалось подключиться к серверу. Проверьте Wi-Fi.',
    deleteErr: msg => 'Не удалось удалить сцену: ' + msg,
    processingHeading: 'В обработке',
    libraryHeading: 'Библиотека',
    footerNote: 'Синхронизируется со шлемом автоматически. Удаление встроенной сцены скрывает её только на этом сервере, не из APK.',
    emptyTitle: 'Библиотека пока пуста',
    emptySub: 'Выберите фото выше — после рендера сцена появится в шлеме.',
    bundledBadge: 'В APK',
    hideSceneAria: title => 'Скрыть сцену ' + title,
    deleteSceneAria: title => 'Удалить сцену ' + title,
    sheetHideTitle: 'Скрыть встроенную сцену?',
    sheetDeleteTitle: 'Удалить сцену?',
    sheetHideDesc: 'Сцена исчезнет из списка на этом сервере, но останется встроенной внутри APK.',
    sheetDeleteDesc: 'Файлы сцены будут удалены с сервера и пропадут со шлема при синхронизации.',
    cancel: 'Отмена',
    hide: 'Скрыть',
    hiding: 'Скрытие…',
    del: 'Удалить',
    deleting: 'Удаление…',
    jobError: 'Ошибка',
    jobErrorFallback: 'Подробности в окне сервера',
    dismiss: 'Скрыть',
    waiting: 'Ожидание',
    rendering: 'Рендеринг',
    mb: 'МБ',
    kb: 'КБ',
    sec: 'с',
    min: 'м',
    jobsCount: n => pluralRu(n, 'задача', 'задачи', 'задач'),
    scenesCount: n => pluralRu(n, 'сцена', 'сцены', 'сцен'),
    stages: {
      'Queued': 'В очереди',
      'Preparing': 'Подготовка фото',
      'Predicting 3D scene': 'Построение 3D-сцены',
      'Converting splats': 'Конвертация сплатов',
      'Filling occlusions': 'Заполнение скрытых областей',
      'Building scene': 'Сборка сцены',
      'Finalizing scene': 'Финализация',
      'Custom pipeline': 'Обработка сцены',
    },
  },
};

function loadSavedLang() {
  try {
    const saved = localStorage.getItem('pinchdrop_lang');
    if (saved === 'en' || saved === 'ru') return saved;
  } catch {}
  return 'en';
}

let lang = loadSavedLang();
let uploading = false;
let isOffline = false;
let previewUrl = null;
let selectedFile = null;
let lastStatusState = null;
let lastScenesData = [];
let lastJobsData = {};
let lastScenesSig = '';
let lastJobsSig = '';
let scenesById = new Map();
let pendingDelete = null;
let pollTimer = null;
let hasActiveJobs = false;

function t() { return I18N[lang]; }

function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

function pluralRu(n, one, few, many) {
  const a = Math.abs(n) % 100, b = a % 10;
  if (a > 10 && a < 20) return n + ' ' + many;
  if (b > 1 && b < 5) return n + ' ' + few;
  if (b === 1) return n + ' ' + one;
  return n + ' ' + many;
}

function fmtBytes(bytes) {
  const tr = t();
  if (bytes >= 1048576) return (bytes / 1048576).toFixed(1) + ' ' + tr.mb;
  return Math.max(1, Math.round(bytes / 1024)) + ' ' + tr.kb;
}

function fmtDuration(sec) {
  const tr = t();
  sec = Math.max(0, Math.round(sec));
  if (sec < 60) return sec + ' ' + tr.sec;
  const m = Math.floor(sec / 60), s = sec % 60;
  return m + ' ' + tr.min + ' ' + String(s).padStart(2, '0') + ' ' + tr.sec;
}

function sceneDisplayTitle(s) {
  if (lang === 'en' && s.meta?.titleEN) return s.meta.titleEN;
  return s.meta?.title || s.title;
}

function updatePreviewMetaText() {
  if (!selectedFile) {
    previewMeta.textContent = '';
    return;
  }
  if (previewImg.classList.contains('ready') && previewImg.naturalWidth && previewImg.naturalHeight) {
    previewMeta.textContent = previewImg.naturalWidth + '×' + previewImg.naturalHeight + ' · ' + fmtBytes(selectedFile.size);
  } else {
    previewMeta.textContent = fmtBytes(selectedFile.size);
  }
}

function updateTitlePlaceholder() {
  const tr = t();
  if (!selectedFile) {
    titleInput.placeholder = tr.titlePlaceholder;
    return;
  }
  const baseName = selectedFile.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim();
  titleInput.placeholder = baseName ? baseName + tr.defaultSuffix : tr.titlePlaceholder;
}

function setStatus(kind, text, pct, progress) {
  if (!text) {
    lastStatusState = null;
    statusBox.className = 'status-box';
    statusTrack.hidden = true;
    return;
  }
  statusBox.className = 'status-box show' + (kind ? ' ' + kind : '');
  statusText.textContent = text;
  statusPct.textContent = pct || '';
  if (typeof progress === 'number') {
    statusTrack.hidden = false;
    statusBar.className = 'bar-fill';
    statusBar.style.width = Math.max(2, Math.min(100, progress)) + '%';
  } else if (progress === 'indeterminate') {
    statusTrack.hidden = false;
    statusBar.className = 'bar-fill indeterminate';
    statusBar.style.width = '';
  } else {
    statusTrack.hidden = true;
  }
}

function setStatusKey(kind, key, arg, pct, progress) {
  lastStatusState = { kind, key, arg, pct, progress };
  const tr = t();
  const raw = tr[key];
  const text = typeof raw === 'function' ? raw(arg) : raw;
  setStatus(kind, text, pct, progress);
}

function applyLanguage(nextLang, persist) {
  lang = nextLang === 'ru' ? 'ru' : 'en';
  if (persist) {
    try { localStorage.setItem('pinchdrop_lang', lang); } catch {}
  }
  const tr = t();
  document.documentElement.lang = lang;
  document.title = tr.docTitle;
  langSwitch.setAttribute('aria-label', tr.langAria);
  langBtns.forEach(btn => {
    btn.setAttribute('aria-pressed', btn.dataset.lang === lang ? 'true' : 'false');
  });
  connText.textContent = isOffline ? tr.offline : tr.online;
  pickerTitle.textContent = tr.choosePhoto;
  pickerSub.textContent = tr.pickerSub;
  previewImg.alt = tr.previewAlt;
  fallbackHint.textContent = tr.previewFallback;
  changeBtn.textContent = tr.replace;
  clearBtn.setAttribute('aria-label', tr.removePhotoAria);
  sendBtn.textContent = uploading ? tr.uploadingBtn : tr.uploadBtn;
  jobsHeading.textContent = tr.processingHeading;
  scenesHeading.textContent = tr.libraryHeading;
  footEl.textContent = tr.footerNote;
  sheetCancel.textContent = tr.cancel;
  updateTitlePlaceholder();
  updatePreviewMetaText();
  if (lastStatusState) {
    const s = lastStatusState;
    setStatusKey(s.kind, s.key, s.arg, s.pct, s.progress);
  }
  if (pendingDelete && sheetBackdrop.classList.contains('open')) {
    populateDeleteSheet(pendingDelete);
  }
  lastJobsSig = '';
  lastScenesSig = '';
  renderJobs(lastJobsData);
  renderScenes(lastScenesData);
}

langBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    if (btn.dataset.lang !== lang) applyLanguage(btn.dataset.lang, true);
  });
});

function revokePreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
}

function applySelectedFile(file) {
  revokePreview();
  selectedFile = file || null;
  if (!file) {
    pickerWrap.classList.remove('has-file');
    picker.classList.remove('has-file', 'fallback');
    previewImg.classList.remove('ready');
    previewImg.removeAttribute('src');
    previewMeta.textContent = '';
    sendBtn.classList.add('idle-empty');
    updateTitlePlaceholder();
    return;
  }
  pickerWrap.classList.add('has-file');
  picker.classList.add('has-file');
  picker.classList.remove('fallback');
  sendBtn.classList.remove('idle-empty');
  fallbackName.textContent = file.name;
  updatePreviewMetaText();
  updateTitlePlaceholder();

  previewUrl = URL.createObjectURL(file);
  previewImg.classList.remove('ready');
  previewImg.onload = () => {
    previewImg.classList.add('ready');
    updatePreviewMetaText();
  };
  previewImg.onerror = () => {
    picker.classList.add('fallback');
  };
  previewImg.src = previewUrl;
  setStatus('', '');
}

photoInput.addEventListener('change', () => {
  applySelectedFile(photoInput.files[0] || null);
});

changeBtn.addEventListener('click', () => {
  if (!uploading) photoInput.click();
});

clearBtn.addEventListener('click', () => {
  if (uploading) return;
  photoInput.value = '';
  applySelectedFile(null);
});

// Drag-and-drop support for desktop browsers
['dragenter', 'dragover'].forEach(ev => picker.addEventListener(ev, e => {
  e.preventDefault();
  if (!uploading) picker.classList.add('drag');
}));
['dragleave', 'drop'].forEach(ev => picker.addEventListener(ev, e => {
  e.preventDefault();
  picker.classList.remove('drag');
}));
picker.addEventListener('drop', e => {
  if (uploading) return;
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (!file) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  photoInput.files = dt.files;
  applySelectedFile(file);
});

sendBtn.addEventListener('click', e => {
  if (!uploading && !photoInput.files[0]) {
    e.preventDefault();
    photoInput.click();
  }
});

form.addEventListener('submit', e => {
  e.preventDefault();
  if (uploading) return;
  const file = photoInput.files[0];
  if (!file) {
    photoInput.click();
    return;
  }
  uploading = true;
  sendBtn.disabled = true;
  sendBtn.textContent = t().uploadingBtn;
  setStatusKey('', 'sendingStatus', null, '0%', 0);

  const fd = new FormData(form);
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/upload');
  xhr.setRequestHeader('Accept', 'application/json');
  xhr.upload.onprogress = ev => {
    if (!ev.lengthComputable) return;
    const p = Math.round((ev.loaded / ev.total) * 100);
    setStatusKey('', 'sendingStatus', null, p + '%', p);
  };
  xhr.onload = () => {
    uploading = false;
    sendBtn.disabled = false;
    sendBtn.textContent = t().uploadBtn;
    if (xhr.status >= 200 && xhr.status < 400) {
      form.reset();
      applySelectedFile(null);
      setStatusKey('ok', 'queuedStatus', null, '', null);
      setTimeout(() => {
        if (!uploading && statusBox.classList.contains('ok')) setStatus('', '');
      }, 4500);
      tick();
    } else {
      setStatusKey('err', 'uploadErr', xhr.status, '', null);
    }
  };
  xhr.onerror = () => {
    uploading = false;
    sendBtn.disabled = false;
    sendBtn.textContent = t().uploadBtn;
    setStatusKey('err', 'networkErr', null, '', null);
  };
  xhr.send(fd);
});

function populateDeleteSheet(scene) {
  const tr = t();
  sheetTitle.textContent = scene.bundled ? tr.sheetHideTitle : tr.sheetDeleteTitle;
  sheetName.textContent = sceneDisplayTitle(scene);
  sheetMeta.textContent = scene.id + ' · ' + fmtBytes(scene.size);
  if (scene.photo) {
    sheetThumb.src = '/files/' + encodeURIComponent(scene.photo);
    sheetThumb.hidden = false;
  } else {
    sheetThumb.hidden = true;
  }
  sheetDesc.textContent = scene.bundled ? tr.sheetHideDesc : tr.sheetDeleteDesc;
  sheetConfirm.textContent = scene.bundled ? tr.hide : tr.del;
}

function openDeleteSheet(scene) {
  pendingDelete = scene;
  populateDeleteSheet(scene);
  sheetConfirm.disabled = false;
  sheetBackdrop.classList.add('open');
  sheetCancel.focus();
}

function closeDeleteSheet() {
  pendingDelete = null;
  sheetBackdrop.classList.remove('open');
}

sheetCancel.addEventListener('click', closeDeleteSheet);
sheetBackdrop.addEventListener('click', e => {
  if (e.target === sheetBackdrop) closeDeleteSheet();
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && sheetBackdrop.classList.contains('open')) closeDeleteSheet();
});

sheetConfirm.addEventListener('click', async () => {
  if (!pendingDelete) return;
  const target = pendingDelete;
  const tr = t();
  sheetConfirm.disabled = true;
  sheetConfirm.textContent = target.bundled ? tr.hiding : tr.deleting;
  try {
    const res = await fetch('/api/scenes/' + encodeURIComponent(target.id), {method: 'DELETE'});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    closeDeleteSheet();
    tick();
  } catch (e) {
    sheetConfirm.disabled = false;
    sheetConfirm.textContent = target.bundled ? t().hide : t().del;
    setStatusKey('err', 'deleteErr', e.message, '', null);
    closeDeleteSheet();
  }
});

function renderJobs(jb) {
  lastJobsData = jb || {};
  const tr = t();
  const active = Object.entries(lastJobsData).filter(([, j]) => j.state === 'queued' || j.state === 'running' || j.state === 'error');
  hasActiveJobs = active.some(([, j]) => j.state === 'queued' || j.state === 'running');
  const sig = lang + '|' + JSON.stringify(active);
  if (sig === lastJobsSig) return;
  lastJobsSig = sig;

  if (!active.length) {
    jobsSec.hidden = true;
    jobsList.innerHTML = '';
    return;
  }

  jobsSec.hidden = false;
  jobsCount.textContent = tr.jobsCount(active.length);
  const rows = [];
  for (const [id, j] of active) {
    if (j.state === 'error') {
      const detail = j.error || tr.jobErrorFallback;
      rows.push(
        '<li class="job-card error">' +
          '<div class="job-top">' +
            '<span class="job-title">' + esc(j.title) + '</span>' +
            '<span class="job-pct">' + esc(tr.jobError) + '</span>' +
          '</div>' +
          '<div class="job-sub">' +
            '<span class="job-err-text">' + esc(detail) + '</span>' +
            '<button class="job-dismiss" type="button" data-dismiss="' + esc(id) + '">' + esc(tr.dismiss) + '</button>' +
          '</div>' +
        '</li>'
      );
    } else {
      const isQueued = j.state === 'queued';
      const stageLabel = tr.stages[j.stage] || (isQueued ? tr.stages.Queued : tr.rendering);
      const pct = isQueued ? tr.waiting : (typeof j.percent === 'number' ? j.percent + '%' : '…');
      let sub = stageLabel;
      if (!isQueued && typeof j.eta === 'number') sub += ' · ~' + fmtDuration(j.eta);
      else if (!isQueued && typeof j.elapsed === 'number' && j.elapsed > 0) sub += ' · ' + fmtDuration(j.elapsed);
      const barHtml = isQueued
        ? '<div class="bar-fill indeterminate"></div>'
        : '<div class="bar-fill" style="width:' + Math.max(3, Math.min(99, j.percent || 5)) + '%"></div>';
      rows.push(
        '<li class="job-card">' +
          '<div class="job-top">' +
            '<span class="job-title">' + esc(j.title) + '</span>' +
            '<span class="job-pct">' + esc(pct) + '</span>' +
          '</div>' +
          '<div class="job-sub"><span>' + esc(sub) + '</span></div>' +
          '<div class="bar-track">' + barHtml + '</div>' +
        '</li>'
      );
    }
  }
  jobsList.innerHTML = rows.join('');
  jobsList.querySelectorAll('[data-dismiss]').forEach(btn => {
    btn.onclick = async () => {
      btn.disabled = true;
      await fetch('/api/scenes/' + encodeURIComponent(btn.dataset.dismiss), {method: 'DELETE'});
      tick();
    };
  });
}

function renderScenes(scenes) {
  lastScenesData = scenes || [];
  const tr = t();
  const sorted = [...lastScenesData].sort((a, b) => b.mtime - a.mtime);
  scenesById = new Map(sorted.map(s => [s.id, s]));
  scenesCount.textContent = tr.scenesCount(sorted.length);

  const sig = lang + '|' + sorted.map(s => [s.id, s.mtime, s.size, s.photo, s.bundled ? 1 : 0, sceneDisplayTitle(s)].join('|')).join('\n');
  if (sig === lastScenesSig) return;
  lastScenesSig = sig;

  if (!sorted.length) {
    scenesList.innerHTML =
      '<li class="empty-state" style="grid-column:1/-1">' +
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
          '<rect x="3" y="5" width="18" height="14" rx="2.5"/>' +
          '<path d="m3 15 5-5 4 4 3-3 6 6"/>' +
        '</svg>' +
        '<strong>' + esc(tr.emptyTitle) + '</strong>' +
        '<span>' + esc(tr.emptySub) + '</span>' +
      '</li>';
    return;
  }

  const rows = [];
  for (const s of sorted) {
    const title = sceneDisplayTitle(s);
    const thumb = s.photo
      ? '<img class="scene-thumb" src="/files/' + encodeURIComponent(s.photo) + '" alt="' + esc(title) + '" loading="lazy" decoding="async">'
      : '<div class="scene-thumb-empty"><span>' + esc(s.id) + '</span></div>';
    const badge = s.bundled ? '<span class="badge">' + esc(tr.bundledBadge) + '</span>' : '';
    const actionLabel = s.bundled ? tr.hideSceneAria(title) : tr.deleteSceneAria(title);
    const icon = s.bundled
      ? '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M17.94 17.94A10.94 10.94 0 0 1 12 20c-7 0-11-8-11-8a21.77 21.77 0 0 1 5.06-5.94"/><path d="M9.9 4.24A10.94 10.94 0 0 1 12 4c7 0 11 8 11 8a21.8 21.8 0 0 1-3.17 4.49"/><path d="M1 1l22 22"/></svg>'
      : '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>';
    rows.push(
      '<li class="scene-card">' +
        '<div class="scene-thumb-wrap">' + thumb + badge + '</div>' +
        '<div class="scene-body">' +
          '<div class="scene-info">' +
            '<div class="scene-title">' + esc(title) + '</div>' +
            '<div class="scene-meta">' + esc(s.id) + ' · ' + fmtBytes(s.size) + '</div>' +
          '</div>' +
          '<button class="del-btn" type="button" data-id="' + esc(s.id) + '" aria-label="' + esc(actionLabel) + '">' + icon + '</button>' +
        '</div>' +
      '</li>'
    );
  }
  scenesList.innerHTML = rows.join('');
  scenesList.querySelectorAll('.del-btn').forEach(btn => {
    btn.onclick = () => {
      const scene = scenesById.get(btn.dataset.id);
      if (scene) openDeleteSheet(scene);
    };
  });
}

function schedulePoll() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(tick, hasActiveJobs ? 2000 : 4000);
}

async function tick() {
  clearTimeout(pollTimer);
  try {
    const [scRes, jbRes] = await Promise.all([
      fetch('/api/scenes', {cache: 'no-store'}),
      fetch('/api/jobs', {cache: 'no-store'}),
    ]);
    if (!scRes.ok || !jbRes.ok) throw new Error('HTTP error');
    const [sc, jb] = await Promise.all([scRes.json(), jbRes.json()]);
    isOffline = false;
    connEl.classList.remove('offline');
    connText.textContent = t().online;
    renderJobs(jb);
    renderScenes(sc.scenes || []);
  } catch (e) {
    isOffline = true;
    connEl.classList.add('offline');
    connText.textContent = t().offline;
  }
  schedulePoll();
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) tick();
});

applyLanguage(lang, false);
tick();
</script>
</body></html>"""


def render_page() -> bytes:
    return PAGE.encode("utf-8")


def _render_page_unused() -> bytes:
    with STATE_LOCK:
        scenes = dict(SCENES)
        jobs = {k: dict(v) for k, v in JOBS.items()}
    rows = []
    for sid, s in sorted(scenes.items(), key=lambda kv: -kv[1]["mtime"]):
        img = f'<img src="/files/{html.escape(s["photo"])}" alt="">' if s["photo"] else '<img alt="">'
        rows.append(
            f'<li>{img}<span class="grow"><b>{html.escape(s["title"])}</b><br>'
            f'<span class="muted">{sid} &middot; {s["size"] / 1e6:.1f} МБ</span></span>'
            f'<button class="del" onclick="del(\'{html.escape(sid)}\')">Удалить</button></li>')
    for sid, j in jobs.items():
        if j["state"] in ("queued", "running"):
            tail = html.escape(" · ".join(j["log"][-2:]))
            rows.append(f'<li><span class="grow">{html.escape(j["title"])}<br>'
                        f'<span class="muted">{j["state"]} &middot; {tail}</span></span></li>')
        elif j["state"] == "error":
            tail = html.escape(" · ".join(j["log"][-3:]))
            rows.append(f'<li><span class="grow err">{html.escape(j["title"])} — ошибка<br>'
                        f'<span class="muted">{tail}</span></span></li>')
    body = PAGE.replace("{rows}", "".join(rows) or '<li class="muted">Пока пусто</li>')
    body = body.replace("{count}", str(len(scenes)))
    body = body.replace("</main>", """<script>
async function del(id){
  if(!confirm('Удалить сцену '+id+'?')) return;
  await fetch('/api/scenes/'+id,{method:'DELETE'});
  location.reload();
}
setTimeout(()=>location.reload(), 4000);
</script></main>""")
    return body.encode("utf-8")


def parse_multipart(body: bytes, boundary: bytes) -> dict[str, tuple[str, bytes]]:
    out = {}
    for part in body.split(b"--" + boundary):
        if b"Content-Disposition" not in part:
            continue
        head, _, data = part.partition(b"\r\n\r\n")
        m = re.search(rb'name="([^"]+)"', head)
        if not m:
            continue
        name = m.group(1).decode()
        fn = re.search(rb'filename="([^"]*)"', head)
        out[name] = (fn.group(1).decode() if fn else "", data.rstrip(b"\r\n-"))
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "PinchDropLibrary/1.0"

    def log_request(self, code="-", size="-"):
        try:
            status = int(code)
        except (TypeError, ValueError):
            status = None
        if self.command == "GET" and status is not None and (200 <= status < 300 or status == 304):
            return
        super().log_request(code, size)

    def log_message(self, fmt, *args):  # quieter than the default
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            data = render_page()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/scenes":
            refresh()
            with STATE_LOCK:
                items = []
                for sid, s in SCENES.items():
                    items.append({
                        "id": sid, "title": s["title"],
                        "pds": s["pds"], "photo": s["photo"],
                        "size": s["size"], "mtime": s["mtime"],
                        "meta": s["meta"],
                        "bundled": sid in BUNDLED or "format" in s["meta"],
                    })
                self.send_json({"scenes": items})
            return
        if path == "/api/jobs":
            with STATE_LOCK:
                snapshot_jobs = [
                    (k, v["state"], v["title"], v.get("progress"), list(v.get("log") or []))
                    for k, v in JOBS.items()
                ]
            payload = {}
            for sid, state, title, progress, log in snapshot_jobs:
                entry: dict[str, object] = {"state": state, "title": title}
                if state == "queued":
                    entry["stage"] = "Queued"
                elif state == "running" and progress is not None:
                    entry.update(progress.snapshot())
                elif state == "error" and log:
                    entry["error"] = log[-1].strip()
                payload[sid] = entry
            self.send_json(payload)
            return
        if path.startswith("/files/"):
            name = unquote(path[len("/files/"):])
            full = os.path.join(scene_dir(), os.path.basename(name))
            if not os.path.isfile(full):
                self.send_error(404)
                return
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            size = os.path.getsize(full)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self.send_header("Accept-Ranges", "none")
            self.end_headers()
            with open(full, "rb") as f:
                shutil.copyfileobj(f, self.wfile)
            return
        self.send_error(404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/rescan":
            refresh()
            self.send_json({"ok": True})
            return
        if path != "/upload":
            self.send_error(404)
            return
        ctype = self.headers.get("Content-Type", "")
        m = re.search(r"boundary=(.+)", ctype)
        if not m:
            self.send_error(400, "no boundary")
            return
        length = int(self.headers.get("Content-Length") or 0)
        fields = parse_multipart(self.rfile.read(length), m.group(1).strip().strip('"').encode())
        photo = fields.get("photo")
        if not photo or not photo[1]:
            self.send_error(400, "no photo: the form reached the server without a file - "
                                 "pick the image again after this page finishes loading")
            return
        title = (fields.get("title", ("", b""))[1] or b"").decode("utf-8", "replace").strip()
        sid = slug(title or os.path.splitext(photo[0])[0]) + "-" + uuid.uuid4().hex[:4]
        os.makedirs(uploads_dir(), exist_ok=True)
        ext = os.path.splitext(photo[0])[1].lower() or ".jpg"
        stored = os.path.join(uploads_dir(), sid + ext)
        with open(stored, "wb") as f:
            f.write(photo[1])
        with STATE_LOCK:
            JOBS[sid] = {"id": sid, "title": title or sid, "photo": stored, "state": "queued",
                         "log": ["queued"], "created": time.time()}
        enqueue_job(sid)
        if "application/json" in self.headers.get("Accept", ""):
            self.send_json({"ok": True, "id": sid, "title": title or sid})
            return
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def do_DELETE(self):
        path = urlparse(self.path).path
        if not path.startswith("/api/scenes/"):
            self.send_error(404)
            return
        sid = unquote(path[len("/api/scenes/"):])
        meta = {}
        meta_path = os.path.join(scene_dir(), sid + ".json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                meta = {}
        removed = []
        if sid in BUNDLED or "format" in meta:
            # Bundled scene: it is inside the APK, so deleting the copy here would only make the library
            # disagree with the headset. Hide it instead - the manifest stops listing it, and the app
            # treats that as "remove it".
            hidden = load_hidden()
            hidden.add(sid)
            save_hidden(hidden)
            removed = ["hidden"]
        else:
            for ext in (".pds", ".jpg", ".json"):
                full = os.path.join(scene_dir(), sid + ext)
                if os.path.isfile(full):
                    os.remove(full)
                    removed.append(ext)
        with STATE_LOCK:
            JOBS.pop(sid, None)
        refresh()
        self.send_json({"removed": removed})


def open_discovery_socket(http_port: int) -> socket.socket | None:
    for port in DISCOVERY_PORTS:
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("", port))
        except OSError as error:
            if sock is not None:
                sock.close()
            print(f"Discovery could not bind UDP port {port}: {error}", file=sys.stderr)
            continue
        print(f"Discovery listening on UDP port {port}", flush=True)
        if port != DISCOVERY_PORTS[0]:
            print(f"Older headset builds only discover on UDP port {DISCOVERY_PORTS[0]}. "
                  f"For those builds, set libraryUrl to http://<PC-LAN-IP>:{http_port}.", flush=True)
        return sock
    print("Automatic headset discovery is disabled. The web library is still available. "
          f"Set libraryUrl to http://<PC-LAN-IP>:{http_port} in the headset config.json.", file=sys.stderr)
    return None


def discovery_loop(sock: socket.socket, http_port: int) -> None:
    reply = DISCOVERY_REPLY + str(http_port).encode("ascii")
    with sock:
        while True:
            try:
                data, addr = sock.recvfrom(256)
                if data.strip() == DISCOVERY_REQUEST:
                    sock.sendto(reply, addr)
            except OSError:
                time.sleep(0.5)


def main() -> int:
    global OPTS, LIB
    ap = argparse.ArgumentParser(description="Local splat-scene library server")
    ap.add_argument("--root", default="library", help="state directory")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--sharp-dir", default="", help="checkout of ml-sharp (its CLI is run with this as cwd)")
    ap.add_argument("--sharp-pythonpath", default="",
                    help="extra PYTHONPATH for the sharp step, e.g. a stub dir providing gsplat")
    ap.add_argument("--tools-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--max-splats", type=int, default=600000)
    ap.add_argument("--fill-occlusions", action="store_true",
                    help="fill occluded areas behind foreground objects before building the scene")
    ap.add_argument("--fill-mode", choices=("inpaint", "extend"), default="inpaint",
                    help="inpaint: context-aware LaMa/SDXL + 2-pass SHARP (default); "
                         "extend: legacy lightweight splat extension")
    ap.add_argument("--fill-inpainter", choices=("auto", "sdxl", "lama"), default="auto",
                    help="2D inpainter backend for --fill-mode inpaint (auto uses SDXL on CUDA)")
    ap.add_argument("--fill-radius", type=int, choices=range(1, 129), default=24,
                    help="neighborhood radius for --fill-mode extend (1..128)")
    ap.add_argument("--reveal-scale", type=float, default=0.86)
    ap.add_argument("--mirror-x", action="store_true", default=True)
    ap.add_argument("--seed-dir", default="",
                    help="scene directory whose files are copied into the library at startup, so bundled "
                         "scenes can be listed and removed from the web UI")
    ap.add_argument("--pipeline", default="", help="custom shell template with {photo} {id} {title} {out_pds}")
    ap.add_argument("--no-discover", action="store_true",
                    help="disable UDP discovery; the headset then needs libraryUrl in config.json")
    OPTS = ap.parse_args()
    LIB = os.path.abspath(OPTS.root)
    os.makedirs(scene_dir(), exist_ok=True)
    os.makedirs(uploads_dir(), exist_ok=True)
    if OPTS.seed_dir and os.path.isdir(OPTS.seed_dir):
        for name in os.listdir(OPTS.seed_dir):
            if name.endswith(".pds"):
                BUNDLED.add(name[:-4])
        seeded = 0
        for name in os.listdir(OPTS.seed_dir):
            if not name.endswith((".pds", ".jpg", ".json")):
                continue
            src = os.path.join(OPTS.seed_dir, name)
            dst = os.path.join(scene_dir(), name)
            if os.path.isfile(dst):
                continue
            try:
                shutil.copy2(src, dst)
                seeded += 1
            except OSError as e:
                print(f"seed failed for {name}: {e}", file=sys.stderr)
        if seeded:
            print(f"seeded {seeded} files from {OPTS.seed_dir}")
    refresh()
    print(f"library: {LIB}")
    print(f"scenes:  {len(SCENES)}")
    try:
        httpd = ThreadingHTTPServer((OPTS.host, OPTS.port), Handler)
    except OSError as error:
        print(f"Could not start the web library on {OPTS.host}:{OPTS.port} (TCP): {error}\n"
              "Check for an already-running library server, or restart with a free --port.", file=sys.stderr)
        return 1
    with httpd:
        http_port = httpd.server_address[1]
        if not OPTS.no_discover and OPTS.host not in ("127.0.0.1", "localhost"):
            sock = open_discovery_socket(http_port)
            if sock is not None:
                threading.Thread(target=discovery_loop, args=(sock, http_port), daemon=True).start()
        print(f"listening on http://{OPTS.host}:{http_port}/", flush=True)
        httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
