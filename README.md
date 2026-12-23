# novel2tts (Render Free + GitHub Actions + Backblaze B2)

Lightweight Hindi audiobook pipeline where **heavy CPU TTS runs on GitHub Actions** (`ubuntu-latest`: 4 vCPU, 16 GB RAM, unlimited minutes on public repos) and **audio/text are stored directly in Backblaze B2** so Render Free (512 MB RAM) never OOM-crashes.

## Architecture

- **Frontend / API (`app.py`)** — Tiny Flask app for Render Free (no PyTorch, no ONNX, no Colab CLI, no buffering full MP3s in RAM).
- **Worker (`.github/workflows/tts-worker.yml` + `scripts/gha_worker.py`)** — Runs on GitHub Actions:
  - Scrapes `wtr-lab.com`, `freewebnovel.com`, or `novellunar.com` (via `curl_cffi` + rotating `WEBSHARE_API_KEYS` / `PROXY_URLS` secrets), **or** reads input text straight from Backblaze B2.
  - Translates to Hindi via `translate-pa.googleapis.com` (Chrome PA) → Brave Translate → Legacy `gtx` fallback (with proxy rotation).
  - Synthesizes Hindi audio via `indic_tiny` (ONNX, default), `piper` (fastest CPU), `edge` (`edge-tts`), `google`, or `espeak`.
  - Uses smart paragraph packing + `actions/cache@v4` for models.
  - Streams finished `.mp3`, `.txt`, and `result.json` straight to **Backblaze B2**.
  - POSTs a webhook callback back to Render (`/api/tts-callback`, protected by `X-Webhook-Secret`).
- **Why not host Flask directly on GitHub Pages?**
  - GitHub Pages only serves static HTML/JS (cannot run Python Flask or keep `GITHUB_TOKEN` / `B2_APP_KEY` secret).
  - You *can* run jobs manually with zero Flask server via **GitHub → Actions → Hindi TTS Worker → Run workflow** (`workflow_dispatch`).

## GitHub Actions Secrets Required

Store these in **Repo → Settings → Secrets and variables → Actions** (never commit them):

- `B2_KEY_ID`
- `B2_APP_KEY`
- `B2_BUCKET`
- `B2_ENDPOINT` (e.g. `s3.us-east-005.backblazeb2.com`)
- `B2_REGION` (e.g. `us-east-005`)
- `CALLBACK_SECRET`
- `WEBSHARE_API_KEYS` *(optional — comma-separated or `email:key`, auto-resolves rotating + static proxies for scraping & translation)*
- `PROXY_URLS` *(optional)*
- `WEBSHARE_PROXY_URL` *(optional)*

> **Security Note:** If you initially tested with a Backblaze **Master Application Key** or broad GitHub token, **rotate them** and switch to a bucket-scoped B2 Application Key and a repo-scoped Fine-grained GitHub PAT (`Contents: Read/Write` + `Actions: Read/Write`).

## Deploy Flask App to Render Free

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn -w 1 -k gthread --threads 4 --timeout 120 --graceful-timeout 30 -b 0.0.0.0:$PORT app:app`
- Set the env vars listed in `render.yaml` (matching your GitHub Secrets).
