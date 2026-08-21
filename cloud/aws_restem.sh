#!/usr/bin/env bash
# On-demand g6.2xlarge (1x L4 24GB) ReST-EM from sft-distill.
# Needs G/VT On-Demand quota L-DB2E81BA >= 8. Adapter + JSONL go to S3.
# Instance self-terminates. Do not leave it running.
#
#   ./cloud/aws_restem.sh
#   SMOKE=1 ./cloud/aws_restem.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=${AWS_REGION:-us-east-1}
export AWS_DEFAULT_REGION=$REGION
BUCKET=${AWS_BUCKET:-suture-restem-${ACCOUNT}}
PREFIX=${AWS_PREFIX:-restem}
NAME=${AWS_NAME:-suture-restem-$(date +%m%d-%H%M)}
ITYPE=${AWS_INSTANCE:-g6.xlarge}
SMOKE=${SMOKE:-0}
SFT_ONLY=${SFT_ONLY:-0}
GROUP_SIZE=${GROUP_SIZE:-8}
ADAPTER_SRC=${ADAPTER_SRC:-/tmp/suture-aws/sft-distill/final}
ROLE_NAME=suture-restem-ec2
SG_NAME=suture-restem-ssm
AMI_NAME_GLOB='Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.*Ubuntu 22.04*'

quota=$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
  --query Quota.Value --output text)
NEED=4
case "$ITYPE" in *2xlarge) NEED=8 ;; *xlarge) NEED=4 ;; esac
if [ "${quota%.*}" -lt "$NEED" ]; then
  echo "G/VT On-Demand quota is ${quota} vCPU in ${REGION} (need ${NEED} for ${ITYPE})." >&2
  exit 2
fi

if [ "$SFT_ONLY" = "1" ]; then
  aws s3api head-object --bucket "$BUCKET" --key "${PREFIX}/restem.jsonl" >/dev/null
  aws s3api head-object --bucket "$BUCKET" --key "${PREFIX}/sft-distill/adapter_model.safetensors" >/dev/null
else
  if [ ! -f "${ADAPTER_SRC}/adapter_model.safetensors" ]; then
    echo "sft-distill adapter missing at ${ADAPTER_SRC}" >&2
    echo "modal volume get suture-checkpoints sft-distill/final /tmp/suture-aws/sft-distill" >&2
    exit 1
  fi
fi
for f in train.jsonl train_mix.jsonl val.jsonl; do
  if [ ! -s "${ROOT}/forge/data/${f}" ]; then
    echo "missing ${ROOT}/forge/data/${f}" >&2
    exit 1
  fi
done

if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  aws s3api create-bucket --bucket "$BUCKET" --region "$REGION"
  aws s3api put-bucket-encryption --bucket "$BUCKET" --server-side-encryption-configuration \
    '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
  aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi

if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document '{
    "Version":"2012-10-17",
    "Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]
  }'
  aws iam attach-role-policy --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name suture-s3 --policy-document "{
    \"Version\":\"2012-10-17\",
    \"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\",\"s3:ListBucket\",\"s3:DeleteObject\"],
      \"Resource\":[\"arn:aws:s3:::${BUCKET}\",\"arn:aws:s3:::${BUCKET}/*\"]}]
  }"
fi
if ! aws iam get-instance-profile --instance-profile-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$ROLE_NAME"
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE_NAME" --role-name "$ROLE_NAME"
  sleep 12
fi

VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$SG_NAME" Name=vpc-id,Values="$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
if [ "$SG" = "None" ] || [ -z "$SG" ]; then
  SG=$(aws ec2 create-security-group --group-name "$SG_NAME" --description "suture ReST-EM SSM-only" \
    --vpc-id "$VPC" --query GroupId --output text)
fi

AMI=$(aws ec2 describe-images --owners amazon \
  --filters "Name=name,Values=${AMI_NAME_GLOB}" "Name=state,Values=available" \
  --query 'sort_by(Images, &CreationDate)[-1].ImageId' --output text)
TAR=/tmp/suture-src.tgz
tar -C "$ROOT" --exclude .venv --exclude .git --exclude __pycache__ \
  --exclude '*.pyc' --exclude .pytest_cache --exclude .env --exclude '.env.*' \
  --exclude '*.jsonl' --exclude forge/data \
  -czf "$TAR" model/src forge/src cloud/aws_restem_start.sh
aws s3 cp "$TAR" "s3://${BUCKET}/${PREFIX}/suture-src.tgz"
aws s3 cp "${ROOT}/forge/data/train.jsonl" "s3://${BUCKET}/${PREFIX}/train.jsonl"
aws s3 cp "${ROOT}/forge/data/train_mix.jsonl" "s3://${BUCKET}/${PREFIX}/train_mix.jsonl"
aws s3 cp "${ROOT}/forge/data/val.jsonl" "s3://${BUCKET}/${PREFIX}/val.jsonl"
if [ "$SFT_ONLY" != "1" ]; then
  aws s3 sync "$ADAPTER_SRC" "s3://${BUCKET}/${PREFIX}/sft-distill/"
fi
aws s3 cp "${ROOT}/cloud/aws_restem_start.sh" "s3://${BUCKET}/${PREFIX}/aws_restem_start.sh"

GS_EFFECTIVE=$GROUP_SIZE
LIMIT_EFFECTIVE=0
if [ "$SMOKE" = "1" ]; then
  GS_EFFECTIVE=2
  LIMIT_EFFECTIVE=4
fi

UD=$(cat <<ENDUD
#!/bin/bash
set -euxo pipefail
export AWS_DEFAULT_REGION=${REGION}
export BUCKET=${BUCKET}
export PREFIX=${PREFIX}
export GROUP_SIZE=${GS_EFFECTIVE}
export LIMIT=${LIMIT_EFFECTIVE}
export SMOKE=${SMOKE}
export SFT_ONLY=${SFT_ONLY}
aws s3 cp s3://${BUCKET}/${PREFIX}/aws_restem_start.sh /tmp/aws_restem_start.sh
chmod +x /tmp/aws_restem_start.sh
bash /tmp/aws_restem_start.sh
ENDUD
)

IID=""
ERR=/tmp/suture-run-instances.err
run_one() {
  # extra args forwarded (e.g. --subnet-id)
  aws ec2 run-instances \
    --image-id "$AMI" \
    --instance-type "$ITYPE" \
    --security-group-ids "$SG" \
    --iam-instance-profile Name="$ROLE_NAME" \
    --instance-initiated-shutdown-behavior terminate \
    --associate-public-ip-address \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":200,"VolumeType":"gp3","Encrypted":true,"DeleteOnTermination":true}}]' \
    --metadata-options 'HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=2' \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=${NAME}},{Key=project,Value=suture}]" \
    --user-data "$UD" \
    --query 'Instances[0].InstanceId' --output text "$@" 2>"$ERR"
}
set +e
echo "trying ${ITYPE} with no AZ (AWS capacity scheduler)" >&2
IID=$(run_one)
if [ $? -eq 0 ] && [ -n "$IID" ] && [ "$IID" != "None" ]; then
  echo "landed ${IID} (no AZ pin)" >&2
else
  echo "  no-AZ failed: $(tr '\n' ' ' < "$ERR")" >&2
  IID=""
fi
for SUBNET in $(aws ec2 describe-subnets --filters Name=vpc-id,Values="$VPC" Name=default-for-az,Values=true \
  --query 'sort_by(Subnets, &AvailabilityZone)[].SubnetId' --output text); do
  if [ -n "$IID" ]; then break; fi
  AZ=$(aws ec2 describe-subnets --subnet-ids "$SUBNET" --query 'Subnets[0].AvailabilityZone' --output text)
  echo "trying ${ITYPE} in ${AZ} ${SUBNET}" >&2
  IID=$(run_one --subnet-id "$SUBNET")
  rc=$?
  if [ "$rc" -eq 0 ] && [ -n "$IID" ] && [ "$IID" != "None" ]; then
    echo "landed ${IID} in ${AZ}" >&2
    break
  fi
  echo "  failed ${AZ}: $(tr '\n' ' ' < "$ERR")" >&2
  IID=""
done
set -e
if [ -z "$IID" ]; then
  echo "no ${ITYPE} capacity in default subnets of ${REGION}" >&2
  cat "$ERR" >&2 || true
  exit 1
fi

echo "started ${IID} (${ITYPE} ${REGION})  s3://${BUCKET}/${PREFIX}/"
echo "logs: aws s3 cp s3://${BUCKET}/${PREFIX}/suture-restem.log -"
echo "ssm:  aws ssm start-session --target ${IID} --region ${REGION}"
echo "$IID"
