# Real2Sim A3's trainer: gsplat 1.5.3 (Apache-2.0) with its examples (simple_trainer.py) cloned at the release tag, on
# CUDA 12.4 and torch 2.4.1, the pair gsplat's prebuilt wheels are built for (Python 3.10, Ubuntu 22.04's own).
# fused-ssim is compiled here for the L4 and the L40S (sm_89), as no GPU is visible while an image builds.
#   docker build -t r2s-splat -f real2sim/splat/Dockerfile real2sim/splat
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ARG GSPLAT_VERSION=1.5.3
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_ROOT_USER_ACTION=ignore TORCH_CUDA_ARCH_LIST=8.9

RUN apt-get update -q && apt-get install -yq --no-install-recommends python3 python3-pip python3-dev git libgl1 \
        libglib2.0-0 && rm -rf /var/lib/apt/lists/* && pip3 install -q -U pip
RUN pip3 install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
RUN pip3 install -q "https://github.com/nerfstudio-project/gsplat/releases/download/v${GSPLAT_VERSION}/gsplat-${GSPLAT_VERSION}%2Bpt24cu124-cp310-cp310-linux_x86_64.whl"
RUN git clone -q --depth 1 --branch "v${GSPLAT_VERSION}" https://github.com/nerfstudio-project/gsplat.git /opt/gsplat

WORKDIR /opt/gsplat/examples
# The examples' requirements as pinned upstream, but fused-bilagrid (only for --use-fused-bilagrid, not used here).
RUN grep -v -e fused-bilagrid -e fused-ssim requirements.txt > /tmp/requirements.txt \
    && pip3 install -q -r /tmp/requirements.txt \
    && pip3 install -q --no-build-isolation "$(grep fused-ssim requirements.txt)"
# torchmetrics' LPIPS backbone (AlexNet), fetched once here.
RUN python3 -c "from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as L; L(net_type='alex', normalize=True)"
