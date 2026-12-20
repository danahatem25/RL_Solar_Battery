# Build from the RL_Solar_Battery repository root.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    RL_DATASET=all_17_buildings

WORKDIR /app

# Install the CPU-only PyTorch wheel first. Keep the exact torch version aligned
# with the version used to train the checkpoints (see notes in README_DOCKER.md).
RUN python -m pip install --no-cache-dir --upgrade pip
RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1

COPY requirements.txt /app/requirements.txt
# The requirements file also lists torch; install the remaining dependencies
# separately so pip does not replace the CPU-only wheel.
RUN grep -v -E '^[[:space:]]*torch([<=>!~]|$)' requirements.txt > /tmp/requirements-no-torch.txt \
    && python -m pip install --no-cache-dir -r /tmp/requirements-no-torch.txt

COPY code/ /app/code/
COPY prepared_data/ /app/prepared_data/
COPY results/all_17_buildings/models/ /app/results/all_17_buildings/models/
COPY results/all_17_buildings/final_table.csv /app/results/all_17_buildings/final_table.csv
COPY evaluate_submission.py /app/evaluate_submission.py
COPY dashboard.html /app/dashboard.html
COPY container_entrypoint.py /app/container_entrypoint.py
COPY README.md PLAN.md /app/

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin runner \
    && mkdir -p /out \
    && chown -R runner:runner /app /out

USER runner

EXPOSE 8000

ENTRYPOINT ["python", "/app/container_entrypoint.py"]
