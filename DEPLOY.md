# Deploying the ForgeAI web UI on a free tier

The app is `app.py` (Streamlit). Free hosts have no GPU and no Ollama, so a hosted app runs in one of two modes:

- **offline** (default, needs no secrets): the full pipeline with deterministic heuristics and extractive
  answers. Every build finishes in seconds.
- **hosted model**: point it at any OpenAI-compatible API by setting these four values:

| setting | example |
|---|---|
| `FORGEAI_BACKEND` | `openai` |
| `FORGEAI_BASE_URL` | `https://router.huggingface.co/v1` (Hugging Face Inference Providers) or `https://api.groq.com/openai/v1` (Groq) |
| `FORGEAI_MODEL` | a small instruct model that provider serves, e.g. `meta-llama/Llama-3.1-8B-Instruct` (HF) or `llama-3.1-8b-instant` (Groq); check the provider's current model list |
| `OPENAI_API_KEY` | your HF access token / Groq API key, **as a secret** |

Visitors can also choose the backend in the sidebar and paste their own key. That key is used only in their
browser session and is not stored.

Run `python -m pytest -q tests` before deploying.

---

## Option A: Streamlit Community Cloud (easiest)

1. Push the repository to GitHub (public, or private with Streamlit access granted).
2. Go to <https://share.streamlit.io> and sign in with GitHub, then choose **Create app → Deploy a public app from GitHub**.
3. Repository: `<you>/forgeai`, branch: `main`, main file path: `app.py`.
4. Under **Advanced settings**, pick Python 3.11. Optionally paste secrets in TOML form:
   ```toml
   FORGEAI_BACKEND = "openai"
   FORGEAI_BASE_URL = "https://router.huggingface.co/v1"
   FORGEAI_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
   OPENAI_API_KEY = "hf_..."
   ```
5. Click **Deploy**. The app installs from `requirements.txt` and gets a `https://<name>.streamlit.app` URL.

## Option B: Hugging Face Spaces (Docker)

Hugging Face no longer offers Streamlit as a built-in Space type; Streamlit apps run as **Docker** Spaces. The
repository already has the needed `Dockerfile`, and its `README.md` starts with the Space config block
(`sdk: docker`, `app_port: 7860`).

1. At <https://huggingface.co/new-space>, create a Space with SDK **Docker** and template **Blank**, on the free CPU hardware.
2. Push this repository to it:
   ```bash
   git remote add space https://huggingface.co/spaces/<you>/forgeai
   git push space main            # use an HF access token (write) as the password
   ```
   The Space repo starts with its own commit. If the push is rejected, run `git push --force space main` the first time.
3. Optional: under **Settings → Variables and secrets**, add `FORGEAI_BACKEND`, `FORGEAI_BASE_URL` and
   `FORGEAI_MODEL` as variables and `OPENAI_API_KEY` as a secret.
4. The Space builds the image and serves at `https://huggingface.co/spaces/<you>/forgeai`.

Free Spaces sleep when idle and lose files on restart, which is fine: runs are written to `/tmp/forgeai_runs`,
and users download their artifacts as a zip.

## Option C: Render (Docker web service)

1. At <https://dashboard.render.com>, choose **New → Web Service → Build and deploy from a Git repository**, and pick the GitHub repo.
2. Language/runtime: **Docker** (Render detects the `Dockerfile`); instance type: **Free**.
3. Optional environment variables: the same four as above.
4. Deploy. The container listens on Render's `$PORT` automatically.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py                      # http://localhost:8501
# or exactly as hosted:
docker build -t forgeai . && docker run -p 7860:7860 forgeai
```
With Ollama running locally, pick **ollama** in the sidebar (base URL `http://localhost:11434`, e.g.
model `qwen2.5:7b-instruct`).
