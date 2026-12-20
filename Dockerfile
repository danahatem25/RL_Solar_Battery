
# Build from the RL_Solar_Battery repository root.
# Build with: docker build --platform linux/amd64 ...

FROM --platform=linux/amd64 python:3.11-slim

# Keep runtime caches and temporary files in writable locations.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    NUMBA_CACHE_DIR=/tmp/numba \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    RL_DATASET=all_17_buildings

WORKDIR /app

# Install CPU-only PyTorch.
RUN python -m pip install --no-cache-dir --upgrade pip

RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1

# Install remaining dependencies without replacing the CPU-only PyTorch wheel.
COPY requirements.txt /app/requirements.txt

RUN grep -v -E '^[[:space:]]*torch([<=>!~]|$)' requirements.txt \
    > /tmp/requirements-no-torch.txt \
    && python -m pip install --no-cache-dir \
    -r /tmp/requirements-no-torch.txt

# Application code, evaluation data, and saved model weights.
# These are stored under /app, NOT /tmp.
COPY code/ /app/code/
COPY prepared_data/ /app/prepared_data/
COPY results/all_17_buildings/models/ /app/results/all_17_buildings/models/
COPY results/all_17_buildings/final_table.csv /app/results/all_17_buildings/final_table.csv

# Evaluation and optional dashboard files.
COPY evaluate_submission.py /app/evaluate_submission.py
COPY dashboard.html /app/dashboard.html
COPY container_entrypoint.py /app/container_entrypoint.py

COPY README.md PLAN.md /app/

# Create a non-root user.
# Do NOT create, chown, or chmod /out here.
RUN useradd --create-home --uid 10001 \
    --shell /usr/sbin/nologin runner \
    && chown -R runner:runner /app

USER runner

# Optional dashboard port. Does not change the default batch command.
EXPOSE 8000

# No arguments must start the saved-model evaluation.
ENTRYPOINT ["python", "/app/container_entrypoint.py"]
