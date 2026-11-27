#!/bin/bash
# Watch the leak-free C4 run: restart after Spot preemption, resume (run_units.py is resumable), stop when every request has a row.
cd "$(dirname "$0")/.."
export CLOUDSDK_PYTHON="$PWD/.venv/bin/python"
P=accountable-sterile-field; VM=leakfree-c4; Z=$(cat notebooks/qwen_benchmark_runs/leakfree-benchmark-001/cloud_zone); MAX_RESTARTS=6; restarts=0
if [ "${LEAKFREE_VERSION:-v1}" = v2 ]; then PKG=pkg_v2; OUT=out_qwen_bf16_v2.jsonl; else PKG=pkg; OUT=out_qwen_bf16.jsonl; fi
EXPECTED=$(wc -l < notebooks/qwen_benchmark_runs/leakfree-benchmark-001/$PKG/requests_qwen.jsonl | tr -d ' ')
# No coreutils `timeout` on macOS; in the 2026-11-26 run its absence silently blanked every check (the run finished anyway).
ssh_() { gcloud compute ssh $VM --zone $Z --project $P --quiet --command "$1" 2>/dev/null; }
resume="$(cat <<EOS
for i in $(seq 240); do curl -fsS localhost:8000/v1/models >/dev/null && break; sleep 5; done; cd /data/leakfree && (ps -eo args | grep -q "[p]ython vm/run_units.py" || (MODEL_ID=Qwen/Qwen3-VL-8B-Instruct nohup ~/venv/bin/python vm/run_units.py $PKG/requests_qwen.jsonl $OUT 2 >> run.log 2>&1 < /dev/null & disown)); echo resumed
EOS
)"
while true; do
  st=$(gcloud compute instances describe $VM --zone $Z --project $P --format='value(status)' 2>/dev/null)
  if [ "$st" = "TERMINATED" ]; then
    [ $restarts -ge $MAX_RESTARTS ] && { echo "$(date +%H:%M) too many restarts; stopping watcher"; exit 1; }
    echo "$(date +%H:%M) preempted; restarting"; restarts=$((restarts+1))
    gcloud compute instances start $VM --zone $Z --project $P >/dev/null 2>&1 || { sleep 120; continue; }
    sleep 30
    ssh_ 'nohup bash /data/runs/full-v2-001/kit/vm/start_server.sh qwen >/dev/null 2>&1 </dev/null & disown; echo server'
    ssh_ "$resume"
  elif [ "$st" = "RUNNING" ]; then
    s=$(ssh_ "wc -l < /data/leakfree/$OUT;"' ps -eo args | grep -q "[p]ython vm/run_units.py" && echo RUNNING || echo STOPPED' | tr '\n' ' ')
    echo "$(date +%H:%M) $s"
    case "$s" in
      *STOPPED*) n=${s%% *}; [ "$n" -ge "$EXPECTED" ] && { echo DONE; exit 0; }; ssh_ "$resume" ;;
    esac
  fi
  sleep 300
done
