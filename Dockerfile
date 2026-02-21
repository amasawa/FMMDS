FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0;12.0"
ENV CUDA_HOME=/usr/local/cuda

# System dependencies
RUN apt-get update && apt-get install -y \
    python3.10 python3.10-dev python3-pip \
    git wget ffmpeg libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

# PyTorch 2.7 with CUDA 12.8 (supports Blackwell sm_120)
RUN pip install --no-cache-dir \
    torch==2.7.0 torchvision==0.22.0 \
    --index-url https://download.pytorch.org/whl/cu128

RUN pip install --no-cache-dir \
    tqdm Pillow PyYAML safetensors accelerate triton plyfile==0.8.1 \
    diffusers==0.31.0 transformers==4.46.3 \
    huggingface_hub fire==0.5.0 \
    imageio==2.31.1 imageio-ffmpeg \
    xformers wandb

RUN pip install --no-cache-dir git+https://github.com/openai/point-e.git

# Copy and build CUDA submodules
COPY submodules/ /app/submodules/
RUN pip install --no-cache-dir /app/submodules/diff-gaussian-rasterization \
    && pip install --no-cache-dir /app/submodules/simple-knn

# Copy project
COPY . /app/

# Output directory
RUN mkdir -p /app/outputs

ENTRYPOINT ["python", "train.py"]
CMD ["--opt", "./configs/crown.yaml"]
