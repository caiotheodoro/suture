#!/usr/bin/env bash
# GCP spot L4 fallback. Data is gitignored — regenerate before train.
set -euo pipefail

PROJECT=${GCP_PROJECT:-your-gcp-project}
ZONE=${GCP_ZONE:-us-central1-a}
MACHINE=${GCP_MACHINE:-g2-standard-12}
NAME="suture-train-$(date +%m%d-%H%M)"

gcloud compute instances create "$NAME" \
  --project="$PROJECT" --zone="$ZONE" --machine-type="$MACHINE" \
  --accelerator=type=nvidia-l4,count=1 \
  --maintenance-policy=TERMINATE --preemptible \
  --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud \
  --boot-disk-size=100GB \
  --metadata=startup-script='#!/bin/bash
apt-get update && apt-get install -y python3-pip python3-venv git
pip3 install torch transformers peft trl accelerate datasets bitsandbytes pillow
cd /root && git clone https://github.com/caiotheodoro/suture.git && cd suture
export PYTHONPATH=/root/suture/model/src:/root/suture/forge/src
python3 -m suture_forge.cli pilot --seed 7 --n 400 --out forge/data/pilot.jsonl
python3 -m suture_forge.cli split --pilot forge/data/pilot.jsonl --out-train forge/data/train.jsonl --out-val forge/data/val.jsonl
python3 -m suture_model.train --data forge/data/train.jsonl --smoke 2>&1 | tee /root/train.log'

echo "started $NAME (spot L4) — gcloud compute ssh $NAME --zone=$ZONE"
