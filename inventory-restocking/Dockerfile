# ── Inventory Restocking OpenEnv — Updated for Streamlit ─────────────────────
# Targets Hugging Face Spaces (port 7860, user 1000).

# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps for numpy/scipy/pandas compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libffi-dev && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install to /install prefix
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim

# HF Spaces requires a non-root user named "user" (UID 1000)
RUN useradd -m -u 1000 user
WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source (including streamlit_app.py and /data folder)
COPY --chown=user:user . .

USER user

# Set environment variables for Streamlit
ENV STREAMLIT_SERVER_PORT=7860
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# HF Spaces default port (UI)
EXPOSE 7860
# OpenEnv API port
EXPOSE 8000

# Updated Health check for Streamlit
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:7860/_stcore/health').raise_for_status()"

# Launch both servers
CMD uvicorn app:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app.py --server.port 7860 --server.address 0.0.0.0