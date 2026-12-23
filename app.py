"""Lightweight Flask Frontend & API for Render Free -> GitHub Actions TTS -> Backblaze B2.

Render Free handles ONLY tiny HTTP requests (no PyTorch, no Colab CLI, no ONNX, no full MP3 buffering!):
  1. Accepts pasted text, uploaded .txt files, OR novel URLs (wtr-lab / freewebnovel / novellunar).
  2. Stores input text on Backblaze B2 (private bucket).
  3. Dispatches GitHub Actions `repository_dispatch` (4 vCPU, 16 GB RAM on public repo).
  4. Receives POST /api/tts-callback when finished (AND also checks B2 jobs/<id>/result.json as backup).
  5. Streams/downloads Hindi .txt and .mp3 directly via Backblaze B2 presigned GET URLs.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import uuid
from typing import Any, Dict, List, Optional

import requests
from flask import Flask, jsonify, redirect, render_template, request

from b2_s3 import B2S3Client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv(path: str) -> None:
    if not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                ln = raw.strip()
                if not ln or ln.startswith("#") or "=" not in ln:
                    continue
                k, v = ln.split("=", 1)
                k, v = k.strip(), v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                    v = v[1:-1]
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass


_load_dotenv(os.path.join(BASE_DIR, ".env"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("novel2tts")

DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
STATE_FILE = os.path.join(DATA_DIR, "jobs.json")
STATE_B2_KEY = "_meta/novel2tts_jobs.json"

GITHUB_OWNER = (os.environ.get("GITHUB_OWNER") or "").strip()
GITHUB_REPO = (os.environ.get("GITHUB_REPO") or "novel2tts").strip()
GITHUB_TOKEN = (os.environ.get("GITHUB_TOKEN") or "").strip()
CALLBACK_SECRET = (os.environ.get("CALLBACK_SECRET") or "").strip()
PUBLIC_BASE_URL = (os.environ.get("PUBLIC_BASE_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")

b2 = B2S3Client()

VALID_ENGINES: Dict[str, List[str]] = {
    "indic_tiny": ["female", "male"],
    "piper": ["rohan", "pratham", "priyamvada"],
    "edge": ["madhur", "swara"],
    "google": ["hi"],
    "espeak": ["hi+klatt3", "hi+klatt2", "hi+f3", "hi+m3", "hi+m7", "hi"],
}

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.RLock()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


def _load_jobs() -> None:
    loaded = None
    if os.path.isfile(STATE_FILE):
        try:
            loaded = json.loads(open(STATE_FILE, "r", encoding="utf-8").read())
        except Exception:
            loaded = None
    if not loaded and b2.configured:
        try:
            raw = b2.get_bytes_optional(STATE_B2_KEY)
            if raw:
                loaded = json.loads(raw.decode("utf-8"))
        except Exception:
            loaded = None
    if isinstance(loaded, dict):
        with JOBS_LOCK:
            for j in loaded.get("jobs", []):
                if isinstance(j, dict) and j.get("job_id"):
                    JOBS[j["job_id"]] = j


def _save_jobs(sync_b2: bool = True) -> None:
    with JOBS_LOCK:
        payload = {"jobs": list(JOBS.values())}
    body = json.dumps(payload, ensure_ascii=False)
    try:
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(body)
        os.replace(tmp, STATE_FILE)
    except OSError:
        pass
    if sync_b2 and b2.configured:
        threading.Thread(
            target=lambda: _safe_b2_save(body.encode("utf-8")),
            daemon=True,
        ).start()


def _safe_b2_save(data: bytes) -> None:
    try:
        b2.put_bytes(STATE_B2_KEY, data, content_type="application/json")
    except Exception as exc:
        log.warning("B2 state sync failed: %s", exc)


_load_jobs()


def _sanitize_name(raw: str, fallback: str = "novel") -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw or "").strip()).strip("._-")
    return (clean or fallback)[:64]


def _normalize_engine(engine: str, voice: str) -> tuple[str, str]:
    eng = (engine or "indic_tiny").strip().lower()
    if eng not in VALID_ENGINES:
        eng = "indic_tiny"
    voices = VALID_ENGINES[eng]
    v = (voice or "").strip().lower()
    if v not in voices:
        v = voices[0]
    return eng, v


def _dispatch_github_action(payload: Dict[str, Any], event_type: str = "generate-hindi-tts") -> None:
    if not (GITHUB_OWNER and GITHUB_REPO and GITHUB_TOKEN):
        raise RuntimeError("Missing GITHUB_OWNER / GITHUB_REPO / GITHUB_TOKEN env vars.")
    url = f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/dispatches"
    r = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "novel2tts-flask",
        },
        json={"event_type": event_type, "client_payload": payload},
        timeout=20,
    )
    if r.status_code not in (200, 204):
        raise RuntimeError(f"GitHub dispatch failed: HTTP {r.status_code} {r.text[:240]}")


def _sync_job_from_b2(job: Dict[str, Any]) -> bool:
    """Poll B2 jobs/<id>/result.json so jobs complete even if Render missed the webhook."""
    if not b2.configured or job.get("status") in ("done", "error"):
        return False
    jid = job["job_id"]
    raw = b2.get_bytes_optional(f"jobs/{jid}/result.json", timeout=15)
    if not raw:
        return False
    try:
        res = json.loads(raw.decode("utf-8"))
    except Exception:
        return False
    st = res.get("status")
    if st in ("done", "error"):
        with JOBS_LOCK:
            cur = JOBS.get(jid)
            if cur:
                cur["status"] = st
                cur["text_key"] = res.get("text_key") or cur.get("text_key", "")
                cur["audio_key"] = res.get("audio_key") or cur.get("audio_key", "")
                cur["audio_bytes"] = res.get("audio_bytes") or 0
                cur["text_chars"] = res.get("text_chars") or 0
                cur["elapsed_seconds"] = res.get("elapsed_seconds") or 0
                cur["github_run_id"] = res.get("github_run_id") or cur.get("github_run_id", "")
                cur["error"] = res.get("error") or ""
                cur["updated_at"] = time.time()
        _save_jobs(sync_b2=True)
        return True
    return False


def _public_job(j: Dict[str, Any]) -> Dict[str, Any]:
    jid = j["job_id"]
    has_text = bool(j.get("text_key"))
    has_audio = bool(j.get("audio_key"))
    return {
        "job_id": jid,
        "title": j.get("title") or jid,
        "mode": j.get("mode", "text"),
        "status": j.get("status", "queued"),
        "tts_engine": j.get("tts_engine", "indic_tiny"),
        "tts_voice": j.get("tts_voice", "female"),
        "text_only": bool(j.get("text_only", False)),
        "text_chars": j.get("text_chars", 0),
        "audio_bytes": j.get("audio_bytes", 0),
        "elapsed_seconds": j.get("elapsed_seconds", 0),
        "github_run_id": j.get("github_run_id", ""),
        "github_runs_url": f"https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}/actions" if (GITHUB_OWNER and GITHUB_REPO) else "",
        "error": j.get("error", ""),
        "created_at": j.get("created_at"),
        "updated_at": j.get("updated_at"),
        "has_text": has_text,
        "has_audio": has_audio,
        "audio_url": f"/audio/{jid}" if has_audio else None,
        "download_audio_url": f"/download/audio/{jid}" if has_audio else None,
        "text_url": f"/text/{jid}" if has_text else None,
        "download_text_url": f"/download/text/{jid}" if has_text else None,
    }


def _callback_url() -> str:
    base = PUBLIC_BASE_URL or request.url_root.rstrip("/")
    if any(h in base for h in ("localhost", "127.0.0.1")):
        return ""
    return f"{base}/api/tts-callback"


@app.route("/")
def index():
    return render_template(
        "index.html",
        engines=VALID_ENGINES,
        b2_ok=b2.configured,
        gh_ok=bool(GITHUB_OWNER and GITHUB_REPO and GITHUB_TOKEN),
        repo_url=f"https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}" if (GITHUB_OWNER and GITHUB_REPO) else "",
    )


@app.route("/ping", methods=["GET", "HEAD"])
def ping():
    return "ok", 200


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "b2_configured": b2.configured,
        "b2_bucket": b2.bucket,
        "github_configured": bool(GITHUB_OWNER and GITHUB_REPO and GITHUB_TOKEN),
        "github_repo": f"{GITHUB_OWNER}/{GITHUB_REPO}",
        "callback_enabled": bool(CALLBACK_SECRET),
    })


@app.route("/api/jobs", methods=["POST"])
def create_job():
    if not b2.configured:
        return jsonify({"status": "error", "message": "Backblaze B2 is not configured."}), 500

    if request.content_type and "multipart/form-data" in request.content_type:
        data = request.form.to_dict()
        files = request.files.getlist("files") or request.files.getlist("file")
        uploaded_parts = []
        for f in files:
            if f and f.filename:
                txt = f.read().decode("utf-8", errors="replace").strip()
                if txt:
                    uploaded_parts.append(txt)
        raw_text = "\n\n".join(uploaded_parts)
    else:
        data = request.get_json(force=True, silent=True) or {}
        raw_text = str(data.get("text") or "").strip()

    novel_url = str(data.get("novel_url") or "").strip()
    title = _sanitize_name(str(data.get("title") or ""), fallback="")
    tts_engine, tts_voice = _normalize_engine(str(data.get("tts_engine") or "indic_tiny"), str(data.get("tts_voice") or ""))
    translate_mode = "none" if str(data.get("translate") or "auto").strip().lower() == "none" else "auto"
    text_only = str(data.get("text_only") or "0").strip().lower() in ("1", "true", "yes")
    src_lang = str(data.get("src_lang") or "auto").strip()
    wtr_service = str(data.get("wtr_service") or "webplus").strip()

    if not raw_text and not novel_url:
        return jsonify({"status": "error", "message": "Provide text, upload a .txt file, or paste a novel URL."}), 400

    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    cb_url = _callback_url()

    # Keep client_payload <= 10 top-level keys (GitHub repository_dispatch limit!)
    if novel_url:
        try:
            ch_from = max(1, int(data.get("ch_from") or 1))
            ch_to = max(ch_from, int(data.get("ch_to") or ch_from))
        except (TypeError, ValueError):
            return jsonify({"status": "error", "message": "Invalid chapter range."}), 400
        if ch_to - ch_from + 1 > 50:
            return jsonify({"status": "error", "message": "Max 50 chapters per job."}), 400
        if not title:
            slug = urllib.parse.urlparse(novel_url).path.rstrip("/").split("/")[-1]
            title = f"{_sanitize_name(slug)}_ch{ch_from}" + (f"-{ch_to}" if ch_to != ch_from else "")
        payload = {
            "job_id": job_id,
            "novel_url": novel_url,
            "ch_from": str(ch_from),
            "ch_to": str(ch_to),
            "wtr_service": wtr_service,
            "src_lang": src_lang,
            "translate": translate_mode,
            "tts_engine": tts_engine,
            "tts_voice": tts_voice,
            "text_only": "1" if text_only else "0",
        }
        if cb_url:
            # Drop wtr_service if payload hits GitHub's 10-key limit
            payload.pop("wtr_service", None)
            payload["callback_url"] = cb_url
        event_type = "scrape-translate-tts"
        mode = "url"
        input_key = ""
    else:
        input_key = f"jobs/{job_id}/input.txt"
        b2.put_bytes(input_key, raw_text.encode("utf-8"), content_type="text/plain; charset=utf-8")
        if not title:
            title = f"text_{job_id[:6]}"
        payload = {
            "job_id": job_id,
            "text_key": input_key,
            "src_lang": src_lang,
            "translate": translate_mode,
            "tts_engine": tts_engine,
            "tts_voice": tts_voice,
            "text_only": "1" if text_only else "0",
        }
        if cb_url:
            payload["callback_url"] = cb_url
        event_type = "generate-hindi-tts"
        mode = "text"

    try:
        _dispatch_github_action(payload, event_type=event_type)
    except Exception as exc:
        if input_key:
            b2.delete_object(input_key)
        return jsonify({"status": "error", "message": str(exc)}), 502

    job = {
        "job_id": job_id,
        "title": title,
        "mode": mode,
        "novel_url": novel_url,
        "input_key": input_key,
        "status": "dispatched",
        "tts_engine": tts_engine,
        "tts_voice": tts_voice,
        "text_only": text_only,
        "text_key": "",
        "audio_key": "",
        "error": "",
        "created_at": now,
        "updated_at": now,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    _save_jobs(sync_b2=True)
    return jsonify({"status": "ok", "job": _public_job(job)}), 202


@app.route("/api/tts-callback", methods=["POST"])
def tts_callback():
    if CALLBACK_SECRET:
        supplied = request.headers.get("X-Webhook-Secret") or ""
        if not hmac.compare_digest(supplied.encode("utf-8"), CALLBACK_SECRET.encode("utf-8")):
            return jsonify({"status": "error", "message": "Invalid webhook secret."}), 401
    data = request.get_json(force=True, silent=True) or {}
    jid = str(data.get("job_id") or "").strip()
    if not jid:
        return jsonify({"status": "error", "message": "Missing job_id."}), 400
    with JOBS_LOCK:
        cur = JOBS.get(jid) or {"job_id": jid, "title": jid, "created_at": time.time()}
        cur["status"] = str(data.get("status") or cur.get("status") or "done")
        for field in ("text_key", "audio_key", "audio_bytes", "text_chars", "elapsed_seconds", "github_run_id", "tts_engine", "tts_voice", "error"):
            if field in data and data[field] is not None:
                cur[field] = data[field]
        cur["updated_at"] = time.time()
        JOBS[jid] = cur
    _save_jobs(sync_b2=True)
    return jsonify({"status": "ok"})


@app.route("/api/jobs", methods=["GET"])
def list_jobs():
    with JOBS_LOCK:
        pending = [dict(j) for j in JOBS.values() if j.get("status") not in ("done", "error")]
    for j in pending[:10]:
        _sync_job_from_b2(j)
    with JOBS_LOCK:
        all_jobs = sorted(JOBS.values(), key=lambda x: x.get("created_at", 0), reverse=True)
        out = [_public_job(j) for j in all_jobs]
    return jsonify({"status": "ok", "jobs": out})


@app.route("/api/jobs/<job_id>", methods=["GET"])
def get_job(job_id: str):
    with JOBS_LOCK:
        j = dict(JOBS[job_id]) if job_id in JOBS else None
    if not j:
        # Try discovering directly from B2 (e.g. workflow_dispatch run started on GitHub UI)
        raw = b2.get_bytes_optional(f"jobs/{job_id}/result.json")
        if raw:
            res = json.loads(raw.decode("utf-8"))
            res.setdefault("title", job_id)
            res.setdefault("created_at", res.get("finished_at") or time.time())
            with JOBS_LOCK:
                JOBS[job_id] = res
            j = res
        else:
            return jsonify({"status": "error", "message": "Job not found."}), 404
    else:
        _sync_job_from_b2(j)
        with JOBS_LOCK:
            j = dict(JOBS[job_id])
    return jsonify({"status": "ok", "job": _public_job(j)})


@app.route("/api/jobs/<job_id>/delete", methods=["POST"])
def delete_job(job_id: str):
    with JOBS_LOCK:
        j = JOBS.pop(job_id, None)
    if not j:
        return jsonify({"status": "error", "message": "Job not found."}), 404
    if b2.configured:
        for obj in b2.list_objects(prefix=f"jobs/{job_id}/"):
            b2.delete_object(obj["key"])
    _save_jobs(sync_b2=True)
    return jsonify({"status": "ok"})


@app.route("/audio/<job_id>")
def stream_audio(job_id: str):
    return _serve_audio(job_id, download=False)


@app.route("/download/audio/<job_id>")
def download_audio(job_id: str):
    return _serve_audio(job_id, download=True)


def _serve_audio(job_id: str, download: bool):
    with JOBS_LOCK:
        j = dict(JOBS.get(job_id) or {})
    key = j.get("audio_key") or ""
    if not key:
        return jsonify({"status": "error", "message": "Audio not ready."}), 404
    ext = os.path.splitext(key)[1] or ".mp3"
    mime = "audio/wav" if ext == ".wav" else "audio/mpeg"
    fn = f"{_sanitize_name(j.get('title') or job_id)}{ext}"
    return redirect(b2.presign_url(key, expires=3600, download_name=fn if download else None, content_type=mime), code=302)


@app.route("/text/<job_id>")
def view_text(job_id: str):
    return _serve_text(job_id, download=False)


@app.route("/download/text/<job_id>")
def download_text(job_id: str):
    return _serve_text(job_id, download=True)


def _serve_text(job_id: str, download: bool):
    with JOBS_LOCK:
        j = dict(JOBS.get(job_id) or {})
    key = j.get("text_key") or ""
    if not key:
        return jsonify({"status": "error", "message": "Text not ready."}), 404
    fn = f"{_sanitize_name(j.get('title') or job_id)}_hi.txt"
    return redirect(
        b2.presign_url(key, expires=3600, download_name=fn if download else None, content_type="text/plain; charset=utf-8"),
        code=302,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5060")), debug=False, threaded=True)
