#!/usr/bin/env bash
# Phase 13 - one-time setup on a fresh Ubuntu EC2 t3.micro (free tier).
# Adds swap (so TensorFlow imports without OOM on 1 GB RAM), installs Python,
# clones the repo, and installs dependencies. Run as the 'ubuntu' user.
set -e

# 1) Add a 2 GB swapfile (critical on a 1 GB instance)
if [ ! -f /swapfile ]; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

# 2) System packages
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip git

# 3) Get the code (replace with your repo URL)
cd /home/ubuntu
git clone https://github.com/YOUR_USERNAME/sentiment_classification_system.git || true
cd sentiment_classification_system

# 4) Virtual environment + dependencies (tensorflow-cpu keeps it light)
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "Setup complete. Ensure models/sentiment_model.keras and models/tokenizer.pkl"
echo "are present (trained on Colab), then start the service."
