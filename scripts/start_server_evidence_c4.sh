#!/bin/bash
# Run ON the VM for evidence-c4 runs: the kit's `start_server.sh qwen` command unchanged, plus compact
# structured JSON. In the first pilot the model pretty-printed its JSON (~40% whitespace) and ran out of
# output room. vLLM accepts disable_any_whitespace only with an explicit xgrammar or guidance backend.
source ~/venv/bin/activate; mkdir -p ~/logs; pkill -f "[v]llm serve" || true; sleep 3
nohup vllm serve Qwen/Qwen3-VL-8B-Instruct --dtype bfloat16 --max-model-len 15000 --max-num-seqs 2 --gpu-memory-utilization 0.97 \
  --enforce-eager --limit-mm-per-prompt '{"image": 48, "video": 0}' --allowed-local-media-path /data --port 8000 \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' > ~/logs/vllm.log 2>&1 &
pid=$!
# Fail fast if vLLM rejects the arguments, instead of letting the launcher wait 20 minutes for readiness.
for _ in $(seq 1 60); do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "vLLM exited during startup; last log lines:" >&2; tail -20 ~/logs/vllm.log >&2; exit 1
  fi
  if curl -fsS http://localhost:8000/v1/models > /dev/null 2>&1; then exit 0; fi
  sleep 5
done
exit 0  # still loading the model; the launcher's readiness loop keeps waiting
