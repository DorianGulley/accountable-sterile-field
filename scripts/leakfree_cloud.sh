#!/bin/bash
# Leak-free benchmark: zero-shot C4 on our tracks, on a TEMPORARY Spot L4 VM booted from a snapshot
# of the qwen-full-v2 disk (same vLLM 0.31.0 + Qwen3-VL-8B weights as the original full run).
# The original VM and disk are never touched. Usage:
#   leakfree_cloud.sh snapshot | create ZONE | upload | start | status | fetch | delete | delete-snapshot
# LEAKFREE_VERSION=v2 uses pkg_v2/ and out_qwen_bf16_v2.jsonl (test sessions only).
set -euo pipefail
cd "$(dirname "$0")/.."
export CLOUDSDK_PYTHON="$PWD/.venv/bin/python"
P=accountable-sterile-field; VM=leakfree-c4; SNAP=leakfree-c4-src-20261126
if [ "${LEAKFREE_VERSION:-v1}" = v2 ]; then PKG=pkg_v2; OUT=out_qwen_bf16_v2.jsonl; SNAP=leakfree-c4-src-v2-20261127; else PKG=pkg; OUT=out_qwen_bf16.jsonl; fi
R=notebooks/qwen_benchmark_runs/leakfree-benchmark-001; KIT=notebooks/qwen_benchmark_runs/multiclass-physical-subset-006/kit
ZONE=$(cat $R/cloud_zone 2>/dev/null || true)
ssh_() { gcloud compute ssh $VM --zone "$ZONE" --project $P --quiet --command "$1"; }
case "$1" in
  snapshot)  # read-only copy of the original full-run disk; the qwen-full-v2 VM and disk are not modified
    gcloud compute snapshots create $SNAP --project $P --source-disk qwen-full-v2 --source-disk-zone us-west1-a ;;
  delete-snapshot)
    gcloud compute snapshots delete $SNAP --project $P --quiet ;;
  create)
    ZONE=$2
    gcloud compute instances create $VM --project $P --zone "$ZONE" --machine-type g2-standard-4 \
      --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE --provisioning-model SPOT \
      --instance-termination-action STOP --max-run-duration 5h \
      --create-disk boot=yes,source-snapshot=$SNAP,size=200,type=pd-balanced,auto-delete=yes \
      --scopes cloud-platform
    echo "$ZONE" > $R/cloud_zone ;;
  upload)  # streamed (no local tarball: the laptop disk is nearly full); verified by per-file SHA256 lists on both ends
    (cd $R && find $PKG/requests_qwen.jsonl $PKG/frames -type f -exec shasum -a 256 {} + | sort -k2) > $R/${PKG}_upload.sha256
    COPYFILE_DISABLE=1 tar -cz -C $R $PKG/requests_qwen.jsonl $PKG/frames -C "$PWD/$KIT" vm/run_units.py vm/start_server.sh |
      ssh_ "sudo mkdir -p /data/leakfree && sudo chown \$USER /data/leakfree && cd /data/leakfree && tar -xz"
    ssh_ "cd /data/leakfree && find $PKG/requests_qwen.jsonl $PKG/frames -type f -exec sha256sum {} + | sort -k2" > $R/${PKG}_remote.sha256
    diff <(awk '{print $1, $2}' $R/${PKG}_upload.sha256) <(awk '{print $1, $2}' $R/${PKG}_remote.sha256) && echo "upload verified: $(wc -l < $R/${PKG}_upload.sha256) files" ;;
  start)
    ssh_ "cd /data/leakfree && (curl -fsS localhost:8000/v1/models >/dev/null || bash vm/start_server.sh qwen) && for i in \$(seq 240); do curl -fsS localhost:8000/v1/models >/dev/null && break; sleep 5; done && curl -fsS localhost:8000/v1/models | head -c 300 && ~/venv/bin/python -c 'import importlib.metadata as m; print(m.version(\"vllm\"))' && MODEL_ID=Qwen/Qwen3-VL-8B-Instruct nohup ~/venv/bin/python vm/run_units.py $PKG/requests_qwen.jsonl $OUT 2 > run.log 2>&1 < /dev/null & sleep 2; echo started" ;;
  status)
    ssh_ "cd /data/leakfree && tail -2 run.log; wc -l $OUT; pgrep -f run_units.py >/dev/null && echo RUNNING || echo STOPPED" ;;
  fetch)
    gcloud compute scp $VM:/data/leakfree/$OUT $R/ --zone "$ZONE" --project $P --quiet && gcloud compute scp $VM:/data/leakfree/run.log $R/run_${LEAKFREE_VERSION:-v1}.log --zone "$ZONE" --project $P --quiet
    ssh_ "cd /data/leakfree && ~/venv/bin/pip freeze 2>/dev/null | grep -i -E '^(vllm|torch|transformers)==' ; ls ~/.cache/huggingface/hub" > $R/cloud_environment.txt || true
    wc -l $R/$OUT ;;
  delete)
    gcloud compute instances delete $VM --zone "$ZONE" --project $P --quiet ;;
esac
