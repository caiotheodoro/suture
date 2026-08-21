#!/usr/bin/env bash
# Runs on the GPU instance. Pulled from S3 by user-data. Always shuts down.
set -euxo pipefail
exec > >(tee -a /var/log/suture-restem.log) 2>&1

BUCKET=${BUCKET:?}
PREFIX=${PREFIX:-restem}
GROUP_SIZE=${GROUP_SIZE:-8}
LIMIT=${LIMIT:-0}
SMOKE=${SMOKE:-0}
SFT_ONLY=${SFT_ONLY:-0}

export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}
export HF_HOME=/opt/hf-cache
export PYTHONUNBUFFERED=1
mkdir -p /opt/suture /opt/suture-ckpts /opt/suture/forge/data "$HF_HOME"

sync_logs() {
  aws s3 cp /var/log/suture-restem.log "s3://${BUCKET}/${PREFIX}/suture-restem.log" || true
  if [ -f /opt/suture/forge/data/restem.jsonl ]; then
    aws s3 cp /opt/suture/forge/data/restem.jsonl "s3://${BUCKET}/${PREFIX}/restem.jsonl" || true
  fi
}

finish() {
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo DONE > /tmp/suture-status
  else
    echo "FAILED rc=${rc}" > /tmp/suture-status
  fi
  aws s3 cp /tmp/suture-status "s3://${BUCKET}/${PREFIX}/STATUS" || true
  sync_logs
  shutdown -h now
}
trap finish EXIT

(while true; do sleep 120; sync_logs; done) &

for i in $(seq 1 60); do
  if command -v nvidia-smi >/dev/null && nvidia-smi; then
    break
  fi
  sleep 10
done
nvidia-smi

set +u
if [ -f /opt/pytorch/bin/activate ]; then
  # shellcheck disable=SC1091
  source /opt/pytorch/bin/activate
elif [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /opt/conda/etc/profile.d/conda.sh
  conda activate pytorch || true
fi
set -u

aws s3 cp "s3://${BUCKET}/${PREFIX}/suture-src.tgz" /tmp/suture-src.tgz
tar -C /opt/suture -xzf /tmp/suture-src.tgz
aws s3 cp "s3://${BUCKET}/${PREFIX}/train.jsonl" /opt/suture/forge/data/train.jsonl
aws s3 cp "s3://${BUCKET}/${PREFIX}/train_mix.jsonl" /opt/suture/forge/data/train_mix.jsonl
aws s3 cp "s3://${BUCKET}/${PREFIX}/val.jsonl" /opt/suture/forge/data/val.jsonl
aws s3 sync "s3://${BUCKET}/${PREFIX}/sft-distill/" /opt/suture-ckpts/sft-distill/

python3 -m pip install --upgrade pip
# Pin <5 / peft<0.18: peft 0.20 imports transformer_engine and needs libcudnn_graph.so.9
# which this DLAMI does not ship. Same pins as specula's SageMaker start script.
python3 -m pip install "transformers>=4.55,<5" "peft>=0.15,<0.18" "trl>=1.10,<1.11" \
  "accelerate>=1.0,<1.6" "datasets>=3.0" "pillow>=11" "huggingface_hub>=0.26" \
  "bitsandbytes>=0.44" "pydantic>=2.7" "click>=8.1" torchvision
python3 -c "import torch; assert torch.cuda.is_available(), torch.__version__; print(torch.__version__, torch.cuda.get_device_name(0))"

export PYTHONPATH=/opt/suture/model/src:/opt/suture/forge/src
cd /opt/suture

if [ "$SFT_ONLY" = "1" ]; then
  aws s3 cp "s3://${BUCKET}/${PREFIX}/restem.jsonl" /opt/suture/forge/data/restem.jsonl
else
  LIMIT_ARGS=()
  if [ "$LIMIT" != "0" ]; then LIMIT_ARGS+=(--limit "$LIMIT"); fi
  python3 -m suture_model.restem \
    --tasks-file /opt/suture/forge/data/train.jsonl \
    --hard-from /opt/suture/forge/data/train_mix.jsonl \
    --adapter /opt/suture-ckpts/sft-distill \
    --group-size "${GROUP_SIZE}" \
    --out /opt/suture/forge/data/restem.jsonl \
    "${LIMIT_ARGS[@]}"
  aws s3 cp /opt/suture/forge/data/restem.jsonl "s3://${BUCKET}/${PREFIX}/restem.jsonl"
fi

TRAIN_ARGS=(--data /opt/suture/forge/data/restem.jsonl
            --resume /opt/suture-ckpts/sft-distill
            --epochs 1
            --out /opt/suture-ckpts/sft-restem)
if [ "$SMOKE" = "1" ]; then TRAIN_ARGS+=(--smoke); fi
python3 -m suture_model.train "${TRAIN_ARGS[@]}"
aws s3 sync /opt/suture-ckpts/sft-restem/ "s3://${BUCKET}/${PREFIX}/sft-restem/"

python3 -c "from pathlib import Path; from suture_model.adapter_infer import AdapterProvider; from suture_model.benchmark_eval import run_benchmark; run_benchmark(Path(\"/opt/suture/forge/data/val.jsonl\"), AdapterProvider(\"/opt/suture-ckpts/sft-restem/final\"), 1, Path(\"/opt/suture-ckpts/eval-restem-val.jsonl\"))"
aws s3 cp /opt/suture-ckpts/eval-restem-val.jsonl "s3://${BUCKET}/${PREFIX}/eval-restem-val.jsonl"
