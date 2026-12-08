FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    PORT=7860 \
    COMPARE_RUNS_DIR=/tmp/extract_agent_output/compare_runs

# Create non-root user (UID 1000 required by Hugging Face Spaces Docker SDK)
RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app/extract_agent

RUN mkdir -p /tmp/extract_agent_output/compare_runs && chown -R user:user /tmp/extract_agent_output

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn extract_agent.api.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
