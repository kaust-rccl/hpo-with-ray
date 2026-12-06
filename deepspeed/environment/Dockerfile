# syntax=docker/dockerfile:1
# HPO (DeepSpeed + Ray Tune + MLflow) image, derived from environment/hpo-raytune.yml.
#
# Build & push both arches (BuildKit sets TARGETARCH; only the matching base is pulled):
#   docker buildx build --platform linux/amd64,linux/arm64 -t <repo>/hpo-raytune:mlflow --push deepspeed/
# Cluster:
#   singularity pull hpo-raytune-mlflow.sif docker://<repo>/hpo-raytune:mlflow
#
# ponytail: torch/CUDA/NCCL/MPI come from the base image. The yml's torch 2.5.1+cu121,
# nvidia-*-cu12, triton and conda mpich/mpi4py pins are deliberately not installed (they would
# replace the base's optimized stack). bitsandbytes dropped: no aarch64 wheel for 0.45.3, unused.
# NOTE: NGC >= 25.01 has no Volta (V100) kernels -> run on A100/H100/GH200.

ARG TARGETARCH
FROM nvcr.io/nvidia/pytorch:25.03-py3 AS base-amd64
FROM krccl/sh3-pytorch-gpu:25.03 AS base-arm64
FROM base-${TARGETARCH}

# PYTHONNOUSERSITE: Singularity binds $HOME, keep ~/.local packages from shadowing the image's.
ENV PYTHONNOUSERSITE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

# Pin the base's torch stack + numpy so no dependency can swap them out.
# Replaces NGC's broad /etc/pip/constraint.txt, which can clash with the HF/Ray pins below.
RUN python3 -m pip list --format=freeze \
      | grep -iE '^(torch|torchvision|torchaudio|triton|pytorch-triton|numpy)==' \
      > /opt/base-constraints.txt \
 && cat /opt/base-constraints.txt
ENV PIP_CONSTRAINT=/opt/base-constraints.txt

# ConfigSpace must stay < 1.0 (Ray 2.47 TuneBOHB passes `q=`), and 0.4.21 has no cp312 wheel:
# build it against the base numpy with Cython 0.29 (Cython 3 breaks the old .pyx sources).
RUN python3 -m pip install "Cython<3" wheel \
 && python3 -m pip install --no-build-isolation ConfigSpace==0.4.21

# DeepSpeed is sdist-only; build against the base torch. Ops are JIT-compiled at runtime (nvcc in base).
RUN python3 -m pip install --no-build-isolation deepspeed==0.16.5

RUN python3 -m pip install \
      accelerate==1.6.0 \
      datasets==3.4.1 \
      evaluate==0.4.3 \
      huggingface-hub==0.30.2 \
      tokenizers==0.21.1 \
      transformers==4.51.2 \
      peft==0.15.0 \
      "ray[default,tune]==2.47.1" \
      optuna==4.4.0 \
      hpbandster==0.7.4 \
      ConfigSpace==0.4.21 \
      tensorboardx==2.6.4 \
      pandas==2.2.3 \
      pyarrow==19.0.1 \
      mlflow==3.10.1

# Build-time smoke test: fail here, not on the cluster.
RUN python3 -c "import torch, deepspeed, transformers, datasets, ray, mlflow, optuna; \
from ray import tune; \
from ray.tune.search.bohb import TuneBOHB; \
from ray.tune.search.optuna import OptunaSearch; \
from ray.air.integrations.mlflow import MLflowLoggerCallback; \
TuneBOHB(space={'lr': tune.loguniform(1e-5, 1e-3), 'bs': tune.choice([1, 2])}, metric='l', mode='min'); \
print('torch', torch.__version__, '| deepspeed', deepspeed.__version__, '| ray', ray.__version__, '| mlflow', mlflow.__version__)"
