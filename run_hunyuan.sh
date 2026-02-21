#!/bin/bash
export LD_LIBRARY_PATH=/data/wzk/.local/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export HF_HOME=/data/wzk/hf_cache
export HUGGINGFACE_HUB_CACHE=/data/wzk/hf_cache
cd /data/wzk/PycharmProjects/LucidDreamer
/usr/bin/python3 train.py --opt configs/example_hunyuan.yaml 2>&1
