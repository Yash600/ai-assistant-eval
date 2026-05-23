# ── Hugging Face Spaces — Docker deployment for Streamlit app ──────────────────
# Base image: Python 3.11 slim
FROM python:3.11-slim

# HF Spaces runs as non-root user (UID 1000)
RUN useradd -m -u 1000 user
USER user

# Set PATH so pip-installed binaries are available
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

# Copy requirements and install dependencies
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY --chown=user . .

# Create required runtime directories (logs/eval/report)
RUN mkdir -p logs eval report

# Streamlit listens on 7860 in HF Spaces (mapped to public port 80)
EXPOSE 7860

CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
