#!/bin/bash
# Watch the Qwen trained-layer run: restart after Spot preemption or the 12 h cap, resume the driver, stop at LP_DONE.
cd "$(dirname "$0")/.."
export CLOUDSDK_PYTHON="$PWD/.venv/bin/python"
P=accountable-sterile-field; VM=leakfree-lp; L=notebooks/qwen_benchmark_runs/leakfree-benchmark-001/qwen_layer
Z=$(cat $L/cloud_zone); MAX_RESTARTS=8; restarts=0
ssh_() { gcloud compute ssh $VM --zone $Z --project $P --quiet --command "$1" 2>/dev/null; }
while true; do
  st=$(gcloud compute instances describe $VM --zone $Z --project $P --format='value(status)' 2>/dev/null)
  if [ "$st" = "TERMINATED" ]; then
    [ $restarts -ge $MAX_RESTARTS ] && { echo "$(date +%H:%M) too many restarts; stopping watcher"; exit 1; }
    echo "$(date +%H:%M) stopped (preempted or cap); restarting"; restarts=$((restarts+1))
    gcloud compute instances start $VM --zone $Z --project $P >/dev/null 2>&1 || { sleep 120; continue; }
    sleep 45
    bash scripts/leakfree_cloud_lp.sh start >/dev/null 2>&1
  elif [ "$st" = "RUNNING" ]; then
    s=$(ssh_ 'cd /data/leakfree; cat out_lp_*.jsonl 2>/dev/null | wc -l; [ -f LP_DONE ] && echo DONE; ([ -f driver.pid ] && kill -0 $(cat driver.pid) 2>/dev/null) && echo RUNNING || echo STOPPED; tail -1 run_lp.log' | tr '\n' ' ')
    echo "$(date +%H:%M) $s"
    case "$s" in
      *DONE*) echo FINISHED; exit 0 ;;
      *STOPPED*) bash scripts/leakfree_cloud_lp.sh start >/dev/null 2>&1 ;;
    esac
  fi
  sleep 300
done
