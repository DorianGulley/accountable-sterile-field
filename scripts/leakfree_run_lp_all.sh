#!/bin/bash
# VM-side driver (copied to /data/leakfree/run_lp_all.sh). Resumable: leakfree_run_lp.py skips finished windows.
cd /data/leakfree
echo $$ > driver.pid  # liveness check for start/status/watcher (pgrep -f would match the ssh command line)
export MODEL_ID=Qwen/Qwen3-VL-8B-Instruct
for i in $(seq 240); do curl -fsS localhost:8000/v1/models >/dev/null && break; sleep 5; done
~/venv/bin/python vm/leakfree_run_lp.py pkg/requests_qwen.jsonl out_lp_pkg.jsonl 2 >> run_lp.log 2>&1
~/venv/bin/python vm/leakfree_run_lp.py pkg_v2/requests_qwen.jsonl out_lp_pkg_v2.jsonl 2 >> run_lp.log 2>&1
while [ ! -f pkg_t2/READY ]; do sleep 60; done
~/venv/bin/python vm/leakfree_run_lp.py pkg_t2/requests_all.jsonl out_lp_pkg_t2.jsonl 2 >> run_lp.log 2>&1
n=$(cat out_lp_pkg.jsonl out_lp_pkg_v2.jsonl out_lp_pkg_t2.jsonl | wc -l)
e=$(cat pkg/requests_qwen.jsonl pkg_v2/requests_qwen.jsonl pkg_t2/requests_all.jsonl | wc -l)
[ "$n" -ge "$e" ] && touch LP_DONE
echo "driver finished $n/$e"
