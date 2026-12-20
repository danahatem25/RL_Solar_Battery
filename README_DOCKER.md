# Docker submission — RL Solar Battery

## What this image does
The default container command evaluates the 30 already-trained PPO/DQN checkpoints
(6 agent variants × 5 seeds) on the held-out `all_17_buildings` test split. It
does not train. It runs on CPU and writes all generated files to `/out`.

## Important torch version check
The repository's original `requirements.txt` says `torch==2.15.0`. That is not
a published PyTorch release number and will prevent a normal pip installation.
The Dockerfile currently installs CPU-only `torch==2.5.1`. Before submitting,
confirm the exact version used to create the checkpoints with:

```bash
python -c "import torch; print(torch.__version__)"
```

If your training environment reports a different real version, update the
Dockerfile CPU wheel version to that exact version and verify the loader works.
Do not claim exact numerical reproducibility until this has been checked.

## Build (Docker Hub — professor's RL PDF)
Replace `<dockerhub-user>` with the image owner's Docker Hub username. Replace
`<team-name>` with the team's agreed short name.

```bash
docker build --platform linux/amd64 -t <dockerhub-user>/dsai402-2627-<team-name>:final .
docker run --rm --network none --read-only \
  --tmpfs /tmp:rw,size=2g,exec,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges \
  --memory 8g --cpus 4 \
  -v "$PWD/sample_out":/out:rw \
  <dockerhub-user>/dsai402-2627-<team-name>:final
```

Create a writable local output folder first:

```bash
mkdir -p sample_out && chmod 777 sample_out
```

The image is self-contained; no `/data` input is needed because the prepared
held-out dataset is baked into the image. `/out` is the only output location.

## Inspect results

```bash
ls -lah sample_out
cat sample_out/evaluation_report.txt
```

Expected output files:
- `evaluation_results.csv` — each saved model and seed
- `evaluation_summary.csv` — mean and standard deviation by agent
- `reference_final_table.csv` — checked-in project results for comparison
- `evaluation_report.txt` — readable summary

## Push to Docker Hub

```bash
docker login
docker push <dockerhub-user>/dsai402-2627-<team-name>:final
```

Keep the repository private and add all three professor/TA Docker Hub usernames
as read-only collaborators, as stated in the RL submission PDF.

## Critical verification
Pull and run the pushed image on a clean machine (or after removing the local
tag) and check that it completes in under 300 seconds and writes non-empty
files to `/out`. Do not submit until this passes.
