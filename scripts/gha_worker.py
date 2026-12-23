"""GitHub Actions worker for novel2tts (4 vCPU, 16 GB RAM on public repo).

Supports:
  * Input from Backblaze B2 key (preferred), raw text, OR direct URL scraping
    (wtr-lab.com / freewebnovel.com / novellunar.com via curl_cffi + optional proxy)
  * Translation to Hindi via Chrome PA (translate-pa.googleapis.com) -> Brave -> Legacy gtx
  * Unlimited open-source TTS:
      - indic_tiny (default: sulabhkatiyar/indic-tiny-tts-hindi ONNX, voices: female, male)
      - piper (fastest CPU: rohan, pratham, priyamvada)
      - edge (edge-tts neural: madhur, swara -> Google fallback)
      - google (translate_tts)
      - espeak (offline eSpeak-NG Klatt)
  * Proper paragraph/sentence packing so Piper & Indic Tiny run fast on all 4 CPU cores
  * Streams finished Hindi .txt + .mp3 + result.json straight to Backblaze B2
  * Sends optional webhook POST callback back to Render (timeout=45s, retried)
"""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
import html as html_lib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import wave
from typing import Any, Dict, List, Optional, Tuple

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b2_s3 import B2S3Client

CHROME_PA_URL = "https://translate-pa.googleapis.com/v1/translateHtml"
BRAVE_URL = "https://translate.brave.com/translate_a/t"
DEFAULT_CHROME_API_KEY = "AIzaSyATBXajvzQLTDHEQbcpq0Ihe0vWDHmO520"
DEFAULT_BRAVE_KEY = "qztbjzBqJueQZLFkwTTJrieu8Vw3789u"
DEFAULT_BRAVE_LOGLD = "vTE_20220615"
CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
WTR_AES_KEY = b"IJAFUUxjM25hyzL2AZrn0wl7cESED6Ru"[:32]

_PROXY_POOL_CACHE: Optional[List[Optional[str]]] = None


def mask_proxy(p: Optional[str]) -> str:
    if not p:
        return "direct"
    return re.sub(r"//[^@/]+@", "//***@", p)


def _parse_api_keys(raw: str) -> List[str]:
    keys: List[str] = []
    for tok in re.split(r"[\n,\s]+", (raw or "").strip()):
        t = tok.strip().strip("\"'")
        if not t or t.startswith("#"):
            continue
        for sep in ("|", ":"):
            if sep in t:
                left, right = t.split(sep, 1)
                if "@" in left and right.strip():
                    t = right.strip()
                    break
        if t and t not in keys:
            keys.append(t)
    return keys


def _parse_proxy_urls(raw: str) -> List[str]:
    out: List[str] = []
    for tok in re.split(r"[\n,\s]+", (raw or "").strip()):
        t = tok.strip().strip("\"'").rstrip("/")
        if not t or t.startswith("#"):
            continue
        if not t.lower().startswith(("http://", "https://", "socks5://", "socks5h://")):
            if "@" in t:
                t = "http://" + t
            else:
                parts = t.split(":", 3)
                if len(parts) == 4 and parts[1].isdigit():
                    host, port, user, pwd = parts
                    t = f"http://{user}:{pwd}@{host}:{port}"
                elif len(parts) == 2 and parts[1].isdigit():
                    t = f"http://{t}"
                else:
                    continue
        if t not in out:
            out.append(t)
    return out


def get_proxy_pool(force_refresh: bool = False) -> List[Optional[str]]:
    """Build proxy pool from WEBSHARE_API_KEYS, PROXY_URLS, WEBSHARE_PROXY_URL (+ direct fallback)."""
    global _PROXY_POOL_CACHE
    if _PROXY_POOL_CACHE is not None and not force_refresh:
        return _PROXY_POOL_CACHE

    static_list: List[str] = []
    rotating_list: List[str] = []

    def _add(url: str, rotating: bool = False) -> None:
        if not url:
            return
        if rotating or "-rotate" in url.lower() or "p.webshare.io" in url.lower():
            if url not in rotating_list:
                rotating_list.append(url)
        else:
            if url not in static_list:
                static_list.append(url)

    for p in _parse_proxy_urls(os.environ.get("PROXY_URLS", "")):
        _add(p)
    for p in _parse_proxy_urls(os.environ.get("WEBSHARE_PROXY_URL", "")):
        _add(p)

    api_keys = _parse_api_keys(os.environ.get("WEBSHARE_API_KEYS", ""))
    if api_keys:
        resolved_accts = 0
        for key in api_keys:
            hdrs = {"Authorization": f"Token {key}"}
            try:
                cr_cfg = requests.get("https://proxy.webshare.io/api/v2/proxy/config/", headers=hdrs, timeout=10)
                if cr_cfg.status_code == 200:
                    cd = cr_cfg.json() or {}
                    u, p = cd.get("username"), cd.get("password")
                    if u and p:
                        _add(f"http://{u}-rotate:{p}@p.webshare.io:80", rotating=True)
                lr = requests.get(
                    "https://proxy.webshare.io/api/v2/proxy/list/?mode=direct&page=1&page_size=25",
                    headers=hdrs,
                    timeout=10,
                )
                if lr.status_code == 200:
                    for item in (lr.json() or {}).get("results") or []:
                        if item.get("valid", True) and item.get("proxy_address") and item.get("port"):
                            u, p = item.get("username") or "", item.get("password") or ""
                            auth = f"{u}:{p}@" if u else ""
                            _add(f"http://{auth}{item['proxy_address']}:{item['port']}", rotating=False)
                    resolved_accts += 1
            except Exception as exc:
                log(f"Webshare API resolve warning: {type(exc).__name__}")
        log(f"Webshare resolved {resolved_accts}/{len(api_keys)} key(s) -> {len(static_list)} static, {len(rotating_list)} rotating proxies")

    pool: List[Optional[str]] = list(static_list) + list(rotating_list) + [None]
    _PROXY_POOL_CACHE = pool
    return pool


def _compute_tk(text: str, tkk: str = "0") -> str:
    def _rl(a: int, b: str) -> int:
        for c in range(0, len(b) - 2, 3):
            ch = b[c + 2]
            d = ord(ch) - 87 if ch >= "a" else int(ch)
            d = (a & 0xFFFFFFFF) >> d if b[c + 1] == "+" else (a << d) & 0xFFFFFFFF
            a = (a + d) & 0xFFFFFFFF if b[c] == "+" else a ^ d
        return a

    parts = tkk.split(".")
    b = int(parts[0]) if parts and parts[0].lstrip("-").isdigit() else 0
    b2 = int(parts[1]) if len(parts) > 1 and parts[1].lstrip("-").isdigit() else 0
    a = b
    for byte in text.encode("utf-8"):
        a += byte
        a = _rl(a, "+-a^+6")
    a = _rl(a, "+-3^+b+-f")
    a ^= b2
    if a >= 0x80000000:
        a = -((~a & 0xFFFFFFFF) + 1)
    if a < 0:
        a = (a & 2147483647) + 2147483648
    c = int(a % 1_000_000)
    return f"{c}.{c ^ b}"

EDGE_VOICES = {"madhur": "hi-IN-MadhurNeural", "swara": "hi-IN-SwaraNeural"}
PIPER_MODELS = {
    "rohan": ("rhasspy/piper-voices", "hi/hi_IN/rohan/medium/hi_IN-rohan-medium.onnx"),
    "pratham": ("rhasspy/piper-voices", "hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx"),
    "priyamvada": ("rhasspy/piper-voices", "hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx"),
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_DEVA_RE = re.compile(r"[\u0900-\u097f]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_SPEAKABLE_RE = re.compile(r"[^\W_]", re.UNICODE)


def log(msg: str) -> None:
    print(f"[gha-tts] {msg}", flush=True)


def detect_lang(text: str) -> str:
    sample = (text or "")[:6000]
    cjk = len(_CJK_RE.findall(sample))
    deva = len(_DEVA_RE.findall(sample))
    latin = len(_LATIN_RE.findall(sample))
    if deva > max(cjk * 2, latin // 2, 20):
        return "hi_direct"
    if cjk >= 15 and cjk >= latin // 3:
        return "zh-CN"
    return "en"


def clean_line(t: str) -> str:
    return re.sub(r"[ \t]+", " ", (t or "").replace("\u00a0", " ")).strip()


# ── Optional URL Scraping (WTR-Lab / FreeWebNovel / Novellunar) ──────────────

def _wtr_decrypt(raw: Any) -> Any:
    if isinstance(raw, list) or not isinstance(raw, str):
        return raw
    is_arr = raw.startswith("arr:")
    if is_arr:
        payload = raw[4:]
    elif raw.startswith("str:"):
        payload = raw[4:]
    else:
        return raw
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    iv_s, tag_s, ct_s = payload.split(":", 2)
    pt = AESGCM(WTR_AES_KEY).decrypt(
        base64.b64decode(iv_s), base64.b64decode(ct_s) + base64.b64decode(tag_s), None
    ).decode("utf-8")
    return json.loads(pt) if is_arr else pt


def scrape_novel_chapters(
    raw_url: str,
    ch_from: int,
    ch_to: int,
    wtr_service: str = "webplus",
    proxy_url: str = "",
) -> str:
    from bs4 import BeautifulSoup
    from curl_cffi import requests as cr

    url = raw_url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    u = urllib.parse.urlparse(url)
    host = u.netloc.lower()
    pool = ([proxy_url] if proxy_url else []) + [p for p in get_proxy_pool() if p != proxy_url]
    if not pool:
        pool = [None]
    sessions: Dict[Optional[str], Any] = {}
    gated: set[Optional[str]] = set()
    px_cursor = 0
    parts: List[str] = []

    def _get_sess(px: Optional[str]):
        s = sessions.get(px)
        if s is None:
            s = cr.Session(impersonate="chrome")
            sessions[px] = s
        return s

    def _try_proxies(fetch_fn, label: str) -> str:
        nonlocal px_cursor
        avail = [p for p in pool if p not in gated]
        if not avail:
            raise RuntimeError(f"{label}: all proxies/direct hit Cloudflare or blocks.")
        last_err = "unknown"
        for _ in range(min(len(avail), 10)):
            avail_now = [p for p in pool if p not in gated]
            if not avail_now:
                break
            px = avail_now[px_cursor % len(avail_now)]
            px_cursor += 1
            try:
                res, is_gate, err = fetch_fn(px)
                if res is not None:
                    log(f"{label} OK via {mask_proxy(px)} ({len(res)} chars)")
                    return res
                last_err = err or "failed"
                if is_gate:
                    gated.add(px)
                    log(f"{label} gated on {mask_proxy(px)} ({last_err}); rotating...")
                else:
                    log(f"{label} failed on {mask_proxy(px)} ({last_err}); trying next...")
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:140]}"
                log(f"{label} error on {mask_proxy(px)} ({last_err}); trying next...")
        raise RuntimeError(f"{label} failed after rotating proxies: {last_err}")

    if "wtr-lab.com" in host:
        m = re.search(r"/(?:([a-z]{2})/)?novel/(\d+)/([^/?#]+)", u.path, re.I)
        if not m:
            raise ValueError(f"Invalid WTR-Lab URL: {url}")
        lang = (m.group(1) or "en").lower()
        raw_id = int(m.group(2))
        slug = m.group(3)
        base = f"https://{u.netloc}/{lang}/novel/{raw_id}/{slug}"
        for ch_no in range(ch_from, ch_to + 1):
            ref = f"{base}/chapter-{ch_no}?service={wtr_service}"

            def _fetch_wtr(px: Optional[str]):
                s = _get_sess(px)
                pd = {"http": px, "https": px} if px else None
                rm = s.post(
                    "https://wtr-lab.com/api/reader/get",
                    json={"translate": wtr_service, "language": lang, "raw_id": raw_id, "chapter_no": ch_no, "retry": False, "force_retry": False},
                    proxies=pd,
                    headers={"Content-Type": "application/json", "Origin": "https://wtr-lab.com", "Referer": ref},
                    timeout=25,
                )
                if not rm.ok:
                    return None, rm.status_code in (403, 429), f"HTTP {rm.status_code}"
                meta = rm.json()
                if not meta.get("success"):
                    if meta.get("requireTurnstile"):
                        return None, True, "requireTurnstile"
                    return None, False, str(meta.get("code") or meta.get("error") or "reader/get failed")
                cu = meta.get("content_url")
                if not cu:
                    return None, False, "no content_url"
                full_cu = cu if cu.startswith("http") else f"https://wtr-lab.com{cu}"
                rc = s.get(full_cu, proxies=pd, headers={"Referer": ref}, timeout=25)
                if not rc.ok:
                    return None, rc.status_code in (403, 429), f"content HTTP {rc.status_code}"
                dec = _wtr_decrypt((((rc.json().get("data") or {}).get("data") or {}).get("body")))
                if isinstance(dec, list):
                    lines = [clean_line(html_lib.unescape(re.sub(r"<[^>]+>", "", str(x)))) for x in dec]
                    body = "\n\n".join(x for x in lines if x)
                else:
                    body = clean_line(str(dec))
                if not body:
                    return None, False, "empty body"
                title = clean_line((meta.get("chapter") or {}).get("title") or "")
                return (f"{title}\n\n{body}" if title and not body.lower().startswith(title.lower()) else body), False, ""

            parts.append(_try_proxies(_fetch_wtr, f"WTR ch {ch_no}"))
    elif "freewebnovel.com" in host:
        m = re.search(r"/novel/([^/?#]+?)(?:/chapter[-_/]?(\d+))?/?$", u.path, re.I)
        if not m:
            raise ValueError(f"Invalid FreeWebNovel URL: {url}")
        base = f"https://{u.netloc}/novel/{m.group(1)}"
        for ch_no in range(ch_from, ch_to + 1):
            def _fetch_fwn(px: Optional[str]):
                s = _get_sess(px)
                pd = {"http": px, "https": px} if px else None
                r = s.get(f"{base}/chapter-{ch_no}", proxies=pd, timeout=25)
                if not r.ok:
                    return None, r.status_code in (403, 429), f"HTTP {r.status_code}"
                soup = BeautifulSoup(r.text, "html.parser")
                art = soup.find(id="article")
                if not art:
                    gate = ("Just a moment" in r.text or "cf-turnstile" in r.text)
                    return None, gate, "Cloudflare gate" if gate else "#article missing"
                ps = [p for p in art.find_all("p", recursive=False)] or art.find_all("p")
                paras = [clean_line(p.get_text()) for p in ps if clean_line(p.get_text())]
                ti = soup.select_one(".top .chapter, span.chapter")
                head = clean_line(ti.get_text()) if ti else f"Chapter {ch_no}"
                return head + "\n\n" + "\n\n".join(paras), False, ""

            parts.append(_try_proxies(_fetch_fwn, f"FWN ch {ch_no}"))
    elif "novellunar.com" in host:
        m = re.search(r"/novel/([^/?#]+?)(?:/chapter[-_/]?(\d+))?/?$", u.path, re.I)
        if not m:
            raise ValueError(f"Invalid Novellunar URL: {url}")
        base = f"https://{u.netloc}/novel/{m.group(1)}"
        for ch_no in range(ch_from, ch_to + 1):
            def _fetch_nl(px: Optional[str]):
                s = _get_sess(px)
                pd = {"http": px, "https": px} if px else None
                r = s.get(f"{base}/chapter/{ch_no}", proxies=pd, timeout=25)
                if r.status_code == 403 or "Just a moment" in r.text:
                    return None, True, f"Cloudflare HTTP {r.status_code}"
                if not r.ok:
                    return None, r.status_code == 429, f"HTTP {r.status_code}"
                soup = BeautifulSoup(r.text, "html.parser")
                nl = soup.select_one('article [style*="pre-wrap"]') or soup.select_one("article")
                if not nl:
                    return None, False, "<article> missing"
                lines = [clean_line(x) for x in re.split(r"\r?\n", nl.get_text()) if clean_line(x)]
                h1 = soup.select_one("h1.font-semibold")
                nt = clean_line(h1.get_text()) if h1 else ""
                if nt and lines and not lines[0].lower().startswith(nt.lower()) and not re.match(r"^chapter\b", lines[0], re.I):
                    lines.insert(0, nt)
                return "\n\n".join(lines), False, ""

            parts.append(_try_proxies(_fetch_nl, f"Novellunar ch {ch_no}"))
    else:
        raise ValueError(f"Unsupported novel host: {host}")

    return "\n\n".join(p for p in parts if p.strip())


# ── Fast 3-Tier Translation (Chrome PA -> Brave -> Legacy gtx) with Proxy Rotation ──

def _translate_batch_pa(items: List[str], src: str, tgt: str) -> List[str]:
    from curl_cffi import requests as cr

    escaped = [html_lib.escape(p, quote=True) for p in items]
    body = json.dumps([[escaped, src, tgt], "te_lib", None, 1], ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json+protobuf",
        "X-goog-api-key": os.environ.get("GOOGLE_PA_API_KEY", DEFAULT_CHROME_API_KEY),
        "User-Agent": CHROME_UA,
        "Origin": "null",
    }
    last_err = "PA failed"
    pool = get_proxy_pool()
    for px in pool[:6]:
        pd = {"http": px, "https": px} if px else None
        try:
            r = cr.post(CHROME_PA_URL, data=body, proxies=pd, impersonate="chrome", headers=headers, timeout=20)
            if r.status_code == 200:
                data = r.json()
                raw = data[0] if data and isinstance(data[0], list) else []
                out = [html_lib.unescape(str(x)) for x in raw]
                if len(out) == len(items):
                    return out
                last_err = f"PA length mismatch {len(out)} != {len(items)}"
            else:
                last_err = f"PA HTTP {r.status_code} via {mask_proxy(px)}"
        except Exception as exc:
            last_err = f"PA {type(exc).__name__} via {mask_proxy(px)}"
    raise RuntimeError(last_err)


def _translate_batch_brave(items: List[str], src: str, tgt: str, tc: int = 1) -> List[str]:
    from curl_cffi import requests as cr

    params = {
        "anno": "3", "client": "te_lib", "format": "html", "v": "1.0",
        "key": os.environ.get("BRAVE_TRANSLATE_KEY", DEFAULT_BRAVE_KEY),
        "logld": os.environ.get("BRAVE_TRANSLATE_LOGLD", DEFAULT_BRAVE_LOGLD),
        "sl": src, "tl": tgt, "tc": str(tc), "sr": "1",
        "tk": _compute_tk("".join(items), "0"), "mode": "1",
    }
    encoded = urllib.parse.urlencode([("q", f"\n{html_lib.escape(p, quote=True)}") for p in items])
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": CHROME_UA, "Origin": "null", "Sec-GPC": "1",
    }
    last_err = "Brave failed"
    # Direct first, then proxies
    pool = [None] + [p for p in get_proxy_pool() if p][:4]
    for px in pool:
        pd = {"http": px, "https": px} if px else None
        try:
            r = cr.post(BRAVE_URL, params=params, data=encoded, proxies=pd, impersonate="chrome", headers=headers, timeout=25)
            if r.status_code == 200:
                parsed = r.json()
                if isinstance(parsed, list):
                    out = [html_lib.unescape(str(it[0] if isinstance(it, list) and it else it)).strip() for it in parsed]
                    if len(out) == len(items):
                        return out
                    last_err = f"Brave length mismatch {len(out)} != {len(items)}"
            else:
                last_err = f"Brave HTTP {r.status_code} via {mask_proxy(px)}"
        except Exception as exc:
            last_err = f"Brave {type(exc).__name__} via {mask_proxy(px)}"
    raise RuntimeError(last_err)


def _translate_legacy(text: str, src: str, tgt: str) -> str:
    sl = "zh-CN" if src == "zh-CN" else ("en" if src == "en" else "auto")
    url = "https://translate.googleapis.com/translate_a/single?" + urllib.parse.urlencode({
        "client": "gtx", "sl": sl, "tl": tgt, "dt": "t", "q": text
    })
    last_err = "gtx failed"
    for px in get_proxy_pool()[:5]:
        pd = {"http": px, "https": px} if px else None
        try:
            r = requests.get(url, proxies=pd, headers={"User-Agent": CHROME_UA}, timeout=20)
            if r.status_code == 200:
                return "".join(str(seg[0]) for seg in (r.json()[0] or []) if seg and seg[0])
            last_err = f"gtx HTTP {r.status_code} via {mask_proxy(px)}"
        except Exception as exc:
            last_err = f"gtx {type(exc).__name__} via {mask_proxy(px)}"
    raise RuntimeError(last_err)


def translate_to_hindi(text: str, src_lang: str = "auto") -> str:
    eff = detect_lang(text) if src_lang == "auto" else src_lang
    if eff == "hi_direct":
        return text
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n")]
    segs = [ln for ln in lines if ln]
    if not segs:
        return text

    batches: List[List[str]] = []
    cur: List[str] = []
    cur_len = 0
    for s in segs:
        if cur and (cur_len + len(s) > 2600 or len(cur) >= 20):
            batches.append(cur)
            cur, cur_len = [], 0
        cur.append(s)
        cur_len += len(s)
    if cur:
        batches.append(cur)

    t0 = time.perf_counter()
    log(f"Translating {len(batches)} batch(es) ({len(text)} chars, {eff}->hi) via Chrome PA -> Brave -> gtx...")

    def _do_batch(idx_b: Tuple[int, List[str]]) -> List[str]:
        idx, b = idx_b
        try:
            return _translate_batch_pa(b, eff, "hi")
        except Exception as e1:
            log(f"Batch {idx + 1} Chrome PA failed ({e1}); trying Brave...")
        try:
            return _translate_batch_brave(b, eff, "hi", tc=idx + 1)
        except Exception as e2:
            log(f"Batch {idx + 1} Brave failed ({e2}); falling back to legacy gtx...")
        return [_translate_legacy(x, eff, "hi") for x in b]

    with ThreadPoolExecutor(max_workers=min(6, len(batches))) as ex:
        res_batches = list(ex.map(_do_batch, list(enumerate(batches))))
    flat = [x for b in res_batches for x in b]
    it = iter(flat)
    rebuilt = [next(it) if ln else "" for ln in lines]
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(rebuilt)).strip()
    log(f"Translated to {len(out)} Hindi chars in {time.perf_counter() - t0:.2f}s")
    return out


# ── Smart Paragraph Packing for Faster CPU TTS ───────────────────────────────

def pack_tts_chunks(text: str, max_chars: int = 420) -> List[str]:
    """Pack short paragraphs/dialogue lines into ~420-char chunks so CPU TTS runs far fewer calls."""
    raw_paras = [clean_line(p) for p in re.split(r"\n+", (text or "").replace("\r\n", "\n")) if clean_line(p)]
    chunks: List[str] = []
    cur = ""
    for para in raw_paras:
        if not _SPEAKABLE_RE.search(para):
            continue
        if len(para) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            sents = re.split(r"(?<=[।॥\.!\?])\s+", para)
            s_cur = ""
            for s in sents:
                s = s.strip()
                if not s:
                    continue
                if len(s) > max_chars:
                    if s_cur:
                        chunks.append(s_cur)
                        s_cur = ""
                    words = s.split()
                    w_cur = ""
                    for w in words:
                        if len(w_cur) + len(w) + 1 <= max_chars:
                            w_cur = f"{w_cur} {w}".strip()
                        else:
                            if w_cur:
                                chunks.append(w_cur)
                            w_cur = w
                    if w_cur:
                        chunks.append(w_cur)
                elif len(s_cur) + len(s) + 1 <= max_chars:
                    s_cur = f"{s_cur} {s}".strip()
                else:
                    if s_cur:
                        chunks.append(s_cur)
                    s_cur = s
            if s_cur:
                chunks.append(s_cur)
        elif cur and len(cur) + len(para) + 1 <= max_chars:
            sep = "" if cur[-1] in "।॥.!?,;:" else "।"
            cur = f"{cur}{sep} {para}"
        elif cur:
            chunks.append(cur)
            cur = para
        else:
            cur = para
    if cur:
        chunks.append(cur)
    return [c for c in chunks if _SPEAKABLE_RE.search(c)]


def _wav_to_mp3(wav_path: Path, mp3_path: Path, bitrate: str = "64k") -> Path:
    ff = shutil.which("ffmpeg")
    if not ff:
        log("ffmpeg not found; keeping WAV output.")
        return wav_path
    subprocess.check_call([
        ff, "-y", "-loglevel", "error",
        "-i", str(wav_path),
        "-codec:a", "libmp3lame", "-b:a", bitrate,
        str(mp3_path),
    ])
    wav_path.unlink(missing_ok=True)
    return mp3_path


# ── TTS Engines ──────────────────────────────────────────────────────────────

def synth_indic_tiny(text: str, voice: str, out_mp3: Path, cache_dir: Path) -> Path:
    import numpy as np
    import soundfile as sf
    from huggingface_hub import snapshot_download

    model_dir = cache_dir / "indic-tiny-tts-hindi"
    if not (model_dir / "onnx" / "text_encoder.onnx").is_file():
        log("Downloading sulabhkatiyar/indic-tiny-tts-hindi (ONNX only, skipping safetensors/samples)...")
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id="sulabhkatiyar/indic-tiny-tts-hindi",
            local_dir=str(model_dir),
            ignore_patterns=["*.safetensors", "assets/*", "samples/*"],
        )
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    from indic_tiny_tts import TinyTTSOnnx

    threads = max(1, os.cpu_count() or 4)
    log(f"Loading Indic Tiny TTS ONNX (threads={threads}, voice={voice})...")
    tts = TinyTTSOnnx.from_pretrained(str(model_dir), threads=threads)
    sr = int(getattr(tts, "sample_rate", 24000) or 24000)
    avail = list(getattr(tts, "voices", []) or [])
    if avail and voice not in avail:
        voice = avail[0]

    chunks = pack_tts_chunks(text, max_chars=420)
    if not chunks:
        raise ValueError("No speakable text for Indic Tiny TTS.")
    log(f"Synthesizing {len(chunks)} packed chunk(s) via Indic Tiny TTS ({voice})...")
    t0 = time.perf_counter()
    wav_tmp = out_mp3.with_suffix(".wav")
    pause = np.zeros(int(sr * 0.16), dtype=np.int16)
    wrote = False
    with sf.SoundFile(str(wav_tmp), mode="w", samplerate=sr, channels=1, subtype="PCM_16") as wf:
        for i, ch in enumerate(chunks, 1):
            try:
                raw = tts.synthesize(ch, voice=voice, seed=0)
                if raw is not None:
                    arr = np.asarray(raw)
                    if arr.dtype != np.int16:
                        arr = (np.clip(arr.astype(np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
                    arr = arr.reshape(-1)
                    if arr.size:
                        if wrote:
                            wf.write(pause)
                        wf.write(arr)
                        wrote = True
            except Exception as exc:
                log(f"Skipping chunk {i}/{len(chunks)} ({exc}): {ch[:60]!r}")
            if i == 1 or i == len(chunks) or i % 10 == 0:
                log(f"Indic Tiny progress: {i}/{len(chunks)} ({time.perf_counter() - t0:.1f}s)")
    if not wrote:
        raise RuntimeError("Indic Tiny TTS produced empty audio.")
    return _wav_to_mp3(wav_tmp, out_mp3, bitrate="64k")


def synth_piper(text: str, voice: str, out_mp3: Path, cache_dir: Path) -> Path:
    import numpy as np
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    try:
        from piper import PiperVoice
    except ImportError:
        from piper_tts import PiperVoice

    v_key = voice if voice in PIPER_MODELS else "rohan"
    repo_id, rel_onnx = PIPER_MODELS[v_key]
    p_dir = cache_dir / "piper_voices"
    p_dir.mkdir(parents=True, exist_ok=True)
    onnx_p = p_dir / rel_onnx
    json_p = Path(f"{onnx_p}.json")
    if not (onnx_p.is_file() and json_p.is_file()):
        log(f"Downloading Piper voice {v_key} ({rel_onnx})...")
        onnx_p = Path(hf_hub_download(repo_id=repo_id, filename=rel_onnx, local_dir=str(p_dir)))
        json_p = Path(hf_hub_download(repo_id=repo_id, filename=f"{rel_onnx}.json", local_dir=str(p_dir)))

    pv = PiperVoice.load(str(onnx_p), config_path=str(json_p), use_cuda=False)
    sr = int(getattr(getattr(pv, "config", None), "sample_rate", 22050) or 22050)
    chunks = pack_tts_chunks(text, max_chars=700)
    if not chunks:
        raise ValueError("No speakable text for Piper TTS.")
    log(f"Synthesizing {len(chunks)} packed chunk(s) via Piper ({v_key})...")
    t0 = time.perf_counter()
    wav_tmp = out_mp3.with_suffix(".wav")
    pause = np.zeros(int(sr * 0.14), dtype=np.int16)
    wrote = False
    with sf.SoundFile(str(wav_tmp), mode="w", samplerate=sr, channels=1, subtype="PCM_16") as wf:
        for i, ch in enumerate(chunks, 1):
            parts = [np.asarray(c.audio_int16_array, dtype=np.int16).reshape(-1) for c in pv.synthesize(ch)]
            parts = [p for p in parts if p.size]
            if parts:
                if wrote:
                    wf.write(pause)
                wf.write(np.concatenate(parts))
                wrote = True
            if i == 1 or i == len(chunks) or i % 10 == 0:
                log(f"Piper progress: {i}/{len(chunks)} ({time.perf_counter() - t0:.1f}s)")
    if not wrote:
        raise RuntimeError("Piper TTS produced empty audio.")
    return _wav_to_mp3(wav_tmp, out_mp3, bitrate="64k")


def _strip_id3(data: bytes) -> bytes:
    if len(data) > 10 and data[:3] == b"ID3":
        sz = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        data = data[10 + sz:]
    if len(data) > 128 and data[-128:-125] == b"TAG":
        data = data[:-128]
    return data


def _google_tts_one(chunk: str) -> bytes:
    url = "https://translate.google.com/translate_tts?" + urllib.parse.urlencode({
        "ie": "UTF-8", "q": chunk, "tl": "hi", "client": "tw-ob"
    })
    r = requests.get(url, headers={"User-Agent": CHROME_UA, "Referer": "https://translate.google.com/"}, timeout=25)
    r.raise_for_status()
    return _strip_id3(r.content)


def synth_edge_or_google(text: str, voice: str, out_mp3: Path, google_only: bool = False) -> Path:
    if google_only:
        chunks = pack_tts_chunks(text, max_chars=180)
        log(f"Synthesizing {len(chunks)} chunk(s) via Google TTS (parallel=4)...")
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(chunks)))) as ex:
            blobs = list(ex.map(_google_tts_one, chunks))
        out_mp3.write_bytes(b"".join(blobs))
        return out_mp3

    import edge_tts

    vid = EDGE_VOICES.get(voice, EDGE_VOICES["madhur"])
    chunks = pack_tts_chunks(text, max_chars=1200)
    log(f"Synthesizing {len(chunks)} chunk(s) via Edge TTS ({vid})...")

    async def _run_all() -> List[bytes]:
        sem = asyncio.Semaphore(4)

        async def _one(c: str) -> bytes:
            async with sem:
                for attempt in range(2):
                    try:
                        comm = edge_tts.Communicate(c, vid)
                        buf = bytearray()
                        async for msg in comm.stream():
                            if msg.get("type") == "audio" and msg.get("data"):
                                buf.extend(msg["data"])
                        if buf:
                            return _strip_id3(bytes(buf))
                    except Exception as exc:
                        log(f"Edge retry {attempt + 1} failed ({exc})")
                        await asyncio.sleep(1.0)
                # Fallback to parallel Google TTS for this chunk
                subs = pack_tts_chunks(c, max_chars=180) or [c]
                return b"".join(_google_tts_one(sc) for sc in subs)

        return await asyncio.gather(*(_one(c) for c in chunks))

    blobs = asyncio.run(_run_all())
    out_mp3.write_bytes(b"".join(blobs))
    return out_mp3


def synth_espeak(text: str, voice: str, out_mp3: Path) -> Path:
    import espeakng_loader

    lib = ctypes.CDLL(espeakng_loader.get_library_path())
    data_path = espeakng_loader.get_data_path().encode("utf-8")
    SYNTH_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)
    lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.espeak_Initialize.restype = ctypes.c_int
    lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    lib.espeak_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.espeak_SetSynthCallback.argtypes = [SYNTH_CB]
    lib.espeak_Synth.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]

    sr = lib.espeak_Initialize(1, 500, data_path, 0)
    if sr <= 0:
        raise RuntimeError(f"espeak_Initialize failed: {sr}")
    pcm: List[bytes] = []
    try:
        lib.espeak_SetVoiceByName((voice or "hi+klatt3").encode("utf-8"))
        lib.espeak_SetParameter(1, 155, 0)

        @SYNTH_CB
        def _cb(ptr, n, _ev):
            if ptr and n > 0:
                pcm.append(ctypes.string_at(ptr, n * 2))
            return 0

        lib.espeak_SetSynthCallback(_cb)
        for blk in pack_tts_chunks(text, max_chars=2400):
            buf = blk.encode("utf-8") + b"\x00"
            lib.espeak_Synth(buf, len(buf), 0, 1, 0, 1, None, None)
            lib.espeak_Synchronize()
    finally:
        lib.espeak_Terminate()

    wav_tmp = out_mp3.with_suffix(".wav")
    with wave.open(str(wav_tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"".join(pcm))
    return _wav_to_mp3(wav_tmp, out_mp3, bitrate="64k")


# ── Callback Helper ──────────────────────────────────────────────────────────

def post_callback(callback_url: str, payload: Dict[str, Any]) -> None:
    if not callback_url:
        return
    secret = os.environ.get("CALLBACK_SECRET", "").strip()
    headers = {"Content-Type": "application/json"}
    if secret:
        headers["X-Webhook-Secret"] = secret
    for attempt in range(3):
        try:
            r = requests.post(callback_url, json=payload, headers=headers, timeout=45)
            log(f"Callback -> {callback_url} HTTP {r.status_code}")
            if r.status_code < 500:
                return
        except Exception as exc:
            log(f"Callback attempt {attempt + 1} failed: {exc}")
        time.sleep(3 * (attempt + 1))


def main() -> int:
    job_id = (os.environ.get("JOB_ID") or f"job_{int(time.time())}").strip()
    b2_text_key = (os.environ.get("TEXT_KEY") or "").strip()
    text_url = (os.environ.get("TEXT_URL") or "").strip()
    raw_text_in = (os.environ.get("RAW_TEXT") or "").strip()
    novel_url = (os.environ.get("NOVEL_URL") or "").strip()
    ch_from = int(os.environ.get("CH_FROM") or "1")
    ch_to = int(os.environ.get("CH_TO") or str(ch_from))
    wtr_service = (os.environ.get("WTR_SERVICE") or "webplus").strip()
    src_lang = (os.environ.get("SRC_LANG") or "auto").strip()
    do_translate = (os.environ.get("TRANSLATE") or "auto").strip().lower() != "none"
    tts_engine = (os.environ.get("TTS_ENGINE") or "indic_tiny").strip().lower()
    tts_voice = (os.environ.get("TTS_VOICE") or "").strip().lower()
    text_only = (os.environ.get("TEXT_ONLY") or "0").strip().lower() in ("1", "true", "yes")
    callback_url = (os.environ.get("CALLBACK_URL") or "").strip()
    proxy_url = (os.environ.get("WEBSHARE_PROXY_URL") or "").strip()

    b2 = B2S3Client()
    if not b2.configured:
        raise RuntimeError("Missing Backblaze B2 secrets (B2_KEY_ID, B2_APP_KEY, B2_BUCKET, B2_ENDPOINT).")

    work = Path("/tmp/novel2tts_work")
    work.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("TTS_CACHE_DIR") or "/tmp/novel2tts_models")
    cache_dir.mkdir(parents=True, exist_ok=True)

    run_id = os.environ.get("GITHUB_RUN_ID", "")
    t_start = time.perf_counter()

    try:
        # 1. Load source text
        if b2_text_key:
            log(f"Downloading input text from B2: {b2_text_key}")
            src_text = b2.get_bytes(b2_text_key).decode("utf-8", errors="replace").strip()
        elif text_url:
            log(f"Downloading input text from URL...")
            r = requests.get(text_url, timeout=60)
            r.raise_for_status()
            src_text = r.text.strip()
        elif novel_url:
            src_text = scrape_novel_chapters(novel_url, ch_from, ch_to, wtr_service=wtr_service, proxy_url=proxy_url)
        elif raw_text_in:
            src_text = raw_text_in
        else:
            raise ValueError("Provide TEXT_KEY, TEXT_URL, NOVEL_URL, or RAW_TEXT.")

        if not src_text:
            raise ValueError("Source text is empty.")
        log(f"Loaded source text: {len(src_text)} chars")

        # 2. Translate if requested & not already Hindi
        if do_translate and detect_lang(src_text) != "hi_direct":
            hindi_text = translate_to_hindi(src_text, src_lang=src_lang)
        else:
            hindi_text = src_text

        txt_key = f"jobs/{job_id}/hindi.txt"
        b2.put_bytes(txt_key, hindi_text.encode("utf-8"), content_type="text/plain; charset=utf-8")
        log(f"Uploaded Hindi text -> b2://{b2.bucket}/{txt_key} ({len(hindi_text.encode('utf-8'))} bytes)")

        audio_key = ""
        audio_size = 0
        if not text_only:
            out_mp3 = work / f"{job_id}.mp3"
            if tts_engine == "piper":
                actual = synth_piper(hindi_text, tts_voice or "rohan", out_mp3, cache_dir)
            elif tts_engine == "edge":
                actual = synth_edge_or_google(hindi_text, tts_voice or "madhur", out_mp3, google_only=False)
            elif tts_engine == "google":
                actual = synth_edge_or_google(hindi_text, "hi", out_mp3, google_only=True)
            elif tts_engine == "espeak":
                actual = synth_espeak(hindi_text, tts_voice or "hi+klatt3", out_mp3)
            else:
                tts_engine = "indic_tiny"
                actual = synth_indic_tiny(hindi_text, tts_voice or "female", out_mp3, cache_dir)

            ext = actual.suffix.lower() or ".mp3"
            mime = "audio/wav" if ext == ".wav" else "audio/mpeg"
            audio_key = f"jobs/{job_id}/audio{ext}"
            audio_size = actual.stat().st_size
            b2.put_file(audio_key, str(actual), content_type=mime)
            log(f"Uploaded audio -> b2://{b2.bucket}/{audio_key} ({audio_size / 1024:.1f} KB)")

        elapsed = round(time.perf_counter() - t_start, 2)
        result = {
            "job_id": job_id,
            "status": "done",
            "tts_engine": tts_engine,
            "tts_voice": tts_voice,
            "text_key": txt_key,
            "audio_key": audio_key,
            "text_chars": len(hindi_text),
            "audio_bytes": audio_size,
            "elapsed_seconds": elapsed,
            "github_run_id": run_id,
            "finished_at": time.time(),
        }
        b2.put_bytes(
            f"jobs/{job_id}/result.json",
            json.dumps(result, indent=2).encode("utf-8"),
            content_type="application/json",
        )
        post_callback(callback_url, result)
        log(f"DONE in {elapsed}s!")
        return 0

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        log(f"FAILED: {err_msg}")
        result = {
            "job_id": job_id,
            "status": "error",
            "error": err_msg[:500],
            "github_run_id": run_id,
            "finished_at": time.time(),
        }
        try:
            b2.put_bytes(
                f"jobs/{job_id}/result.json",
                json.dumps(result, indent=2).encode("utf-8"),
                content_type="application/json",
            )
        except Exception:
            pass
        post_callback(callback_url, result)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
