#!/bin/bash
# Qwen trained-layer experiment: C4 with token probabilities + per-person probes on all 2,840 v2 windows,
# on a TEMPORARY Spot L4 booted from a read-only snapshot of the qwen-full-v2 disk (vLLM 0.31.0, Qwen3-VL-8B).
# qwen-full-v2 itself is never started or modified. Usage:
#   leakfree_cloud_lp.sh snapshot | create ZONE | upload | upload-session S | ready | smoke | start | status | fetch | delete | delete-snapshot
set -euo pipefail
cd "$(dirname "$0")/.."
export CLOUDSDK_PYTHON="$PWD/.venv/bin/python"
P=accountable-sterile-field; VM=leakfree-lp; SNAP=leakfree-lp-src-20261127
R=notebooks/qwen_benchmark_runs/leakfree-benchmark-001; KIT=notebooks/qwen_benchmark_runs/multiclass-physical-subset-006/kit
L=$R/qwen_layer; mkdir -p $L
ZONE=$(cat $L/cloud_zone 2>/dev/null || true)
ssh_() { gcloud compute ssh $VM --zone "$ZONE" --project $P --quiet --command "$1"; }
verify() {  # $1 = label, rest = paths relative to $R; compares local and remote SHA256 lists
  local lab=$1; shift
  (cd $R && find "$@" -type f -exec shasum -a 256 {} + | sort -k2) > $L/${lab}_local.sha256
  ssh_ "cd /data/leakfree && find $* -type f -exec sha256sum {} + | sort -k2" > $L/${lab}_remote.sha256
  diff <(awk '{print $1, $2}' $L/${lab}_local.sha256) <(awk '{print $1, $2}' $L/${lab}_remote.sha256) && echo "$lab verified: $(wc -l < $L/${lab}_local.sha256) files"
}
case "$1" in
  snapshot)
    gcloud compute snapshots create $SNAP --project $P --source-disk qwen-full-v2 --source-disk-zone us-west1-a ;;
  delete-snapshot)
    gcloud compute snapshots delete $SNAP --project $P --quiet ;;
  create)
    ZONE=$2
    gcloud compute instances create $VM --project $P --zone "$ZONE" --machine-type g2-standard-4 \
      --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE --provisioning-model SPOT \
      --instance-termination-action STOP --max-run-duration 12h \
      --create-disk boot=yes,source-snapshot=$SNAP,size=200,type=pd-balanced,auto-delete=yes \
      --scopes cloud-platform
    echo "$ZONE" > $L/cloud_zone ;;
  upload)  # existing packages (v1 sessions: pkg, test sessions: pkg_v2) + runner + driver, streamed, verified
    cp scripts/leakfree_run_lp.py $L/leakfree_run_lp.py; cp scripts/leakfree_run_lp_all.sh $L/run_lp_all.sh
    COPYFILE_DISABLE=1 tar -cz -C $R pkg/requests_qwen.jsonl pkg/frames pkg_v2/requests_qwen.jsonl pkg_v2/frames \
        -C "$PWD/$L" leakfree_run_lp.py run_lp_all.sh -C "$PWD/$KIT" vm/start_server.sh |
      ssh_ "sudo mkdir -p /data/leakfree && sudo chown \$USER /data/leakfree && cd /data/leakfree && tar -xz 2>/dev/null; mkdir -p vm pkg_t2 && mv leakfree_run_lp.py vm/ && chmod +x run_lp_all.sh"
    verify pkg pkg/requests_qwen.jsonl pkg/frames
    verify pkg_v2 pkg_v2/requests_qwen.jsonl pkg_v2/frames ;;
  upload-session)  # one training session's rebuilt package
    S=$2; Q=$(.venv/bin/python -c "import json,sys; print(' '.join('pkg_t2/frames/'+json.loads(l)['qid'] for l in open('$R/pkg_t2/requests_$S.jsonl')))")
    COPYFILE_DISABLE=1 tar -cz -C $R pkg_t2/requests_$S.jsonl $Q | ssh_ "cd /data/leakfree && tar -xz 2>/dev/null"
    verify pkg_t2_$S pkg_t2/requests_$S.jsonl $Q ;;
  ready)  # all training sessions uploaded: let the driver start on pkg_t2
    n=$(ls $R/pkg_t2/requests_S*.jsonl | wc -l | tr -d ' ')
    ssh_ "cd /data/leakfree && ls pkg_t2/requests_S*.jsonl | wc -l && cat \$(ls pkg_t2/requests_S*.jsonl | sort) > pkg_t2/requests_all.jsonl && wc -l pkg_t2/requests_all.jsonl && touch pkg_t2/READY"
    echo "local session files: $n" ;;
  smoke)  # 3 test windows into a scratch file; compares C4 text with the earlier zero-shot run
    ssh_ "cd /data/leakfree && (curl -fsS localhost:8000/v1/models >/dev/null || (bash vm/start_server.sh qwen; for i in \$(seq 240); do curl -fsS localhost:8000/v1/models >/dev/null && break; sleep 5; done)) && head -3 pkg_v2/requests_qwen.jsonl > smoke_req.jsonl && rm -f smoke_out.jsonl && MODEL_ID=Qwen/Qwen3-VL-8B-Instruct ~/venv/bin/python vm/leakfree_run_lp.py smoke_req.jsonl smoke_out.jsonl 2"
    gcloud compute scp $VM:/data/leakfree/smoke_out.jsonl $L/smoke_out.jsonl --zone "$ZONE" --project $P --quiet ;;
  start)
    ssh_ "cd /data/leakfree && (curl -fsS localhost:8000/v1/models >/dev/null || (nohup bash vm/start_server.sh qwen >/dev/null 2>&1 </dev/null)); ( ([ -f driver.pid ] && kill -0 \$(cat driver.pid) 2>/dev/null) || (nohup bash run_lp_all.sh >> driver.log 2>&1 < /dev/null & disown)); echo started" ;;
  status)
    ssh_ "cd /data/leakfree && tail -2 run_lp.log; wc -l out_lp_*.jsonl 2>/dev/null; ls LP_DONE 2>/dev/null; ([ -f driver.pid ] && kill -0 \$(cat driver.pid) 2>/dev/null) && echo RUNNING || echo STOPPED" ;;
  fetch)
    for f in out_lp_pkg.jsonl out_lp_pkg_v2.jsonl out_lp_pkg_t2.jsonl run_lp.log driver.log pkg_t2/requests_all.jsonl; do
      gcloud compute scp $VM:/data/leakfree/$f $L/$(basename $f) --zone "$ZONE" --project $P --quiet; done
    ssh_ "cd /data/leakfree && sha256sum out_lp_*.jsonl pkg_t2/requests_all.jsonl; ~/venv/bin/pip freeze 2>/dev/null | grep -i -E '^(vllm|torch|transformers)=='" > $L/remote_outputs.txt
    (cd $L && shasum -a 256 out_lp_*.jsonl requests_all.jsonl) ; cat $L/remote_outputs.txt ;;
  delete)
    gcloud compute instances delete $VM --zone "$ZONE" --project $P --quiet ;;
esac
