#!/bin/bash
set -e
sudo apt update
sudo apt install git -y
TOKEN=hf_XXXXXX
BUCKET=<YOURBUCKET>
git config --global credential.helper store
hf auth login --token $TOKEN --add-to-git-credential

pip install datasets psutil pandas

GCSFUSE_REPO=gcsfuse-`lsb_release -c -s`
echo "deb [signed-by=/usr/share/keyrings/cloud.google.asc] https://packages.cloud.google.com/apt $GCSFUSE_REPO main" | sudo tee /etc/apt/sources.list.d/gcsfuse.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo tee /usr/share/keyrings/cloud.google.asc
sudo apt-get update
sudo apt-get install gcsfuse nano -y
tee ~/gcsfuse.config << EOL
file-cache:
  enable-parallel-downloads: true
  max-size-mb: 50000
cache-dir: /tmp
EOL

sudo mkdir /models
sudo chmod 777 /models
gcsfuse --config-file ~/gcsfuse.config $BUCKET /models 
sh -c "echo always > /sys/kernel/mm/transparent_hugepage/enabled"

echo "Downloading vllm-bench from https://github.com/vllm-project/vllm-bench/releases/latest/download/vllm-bench-$(uname -m)-linux-musl , please check it is the latest on vLLM repo"
curl -fsSL https://github.com/vllm-project/vllm-bench/releases/latest/download/vllm-bench-$(uname -m)-linux-musl -o vllm-bench && chmod +x vllm-bench
