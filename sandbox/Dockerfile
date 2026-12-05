FROM python:3.11-slim

RUN useradd -m -u 1000 -s /bin/bash pmuser

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY evals/eval_harness.py ./evals/

RUN mkdir -p /app/evals/scenarios /app/evals/results && \
    chown -R pmuser:pmuser /app

USER pmuser

ENV PYTHONPATH=/app/src

ENTRYPOINT ["/bin/bash", "-c", "python3 src/pm_agent_evals/data_generator.py && python3 evals/eval_harness.py"]
