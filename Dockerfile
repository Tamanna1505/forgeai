# ForgeAI web UI — works on Hugging Face Spaces (Docker SDK), Render (Docker web service) and locally.
#   docker build -t forgeai . && docker run -p 7860:7860 forgeai
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FORGEAI_WORKDIR=/tmp/forgeai_runs \
    HOME=/home/user

# Hugging Face Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user . .
USER user

EXPOSE 7860
# $PORT is set by Render; HF Spaces uses app_port (7860). XSRF protection is disabled because
# Streamlit file uploads are rejected (403) behind the HF Spaces proxy otherwise.
CMD streamlit run app.py --server.port=${PORT:-7860} --server.address=0.0.0.0 \
    --server.headless=true --server.enableXsrfProtection=false --browser.gatherUsageStats=false
