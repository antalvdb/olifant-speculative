#!/bin/bash
#SBATCH --job-name=olifant-serving-numa
#SBATCH --partition=fat_genoa
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=/projects/0/prjs1093/experiments/olifant-cpu/kit/logs/job2n-%j.out
# One llama-server per NUMA node (8 x 24 threads, numactl --cpunodebind=N --membind=N, --load-mode none (no mmap) so each
# server holds its own copy of the model in local memory). 8 unmodified clients run side by side, one per
# port, each with 1/8 of the total concurrency. Summed tok/s = sum of output tokens / longest client wall.
# Each total concurrency is one job step, so EAR gives energy per configuration.
export OLIFANT_ROOT=/projects/0/prjs1093/experiments/olifant-cpu/kit
export GGUF=/projects/0/prjs1093/experiments/olifant-cpu/models/mistral-7b-v0.1.Q4_K_M.gguf
module load 2023 GCC/12.3.0 Python/3.11.3-GCCcore-12.3.0
unset PYTHONPATH
set -u
cd $OLIFANT_ROOT
OUT=results/snellius-$SLURM_JOB_ID; mkdir -p $OUT
SERVER=llama.cpp/build/bin/llama-server
NN=$(numactl -H | awk '/^available:/ {print $2}')
TPN=$(( $(nproc) / NN ))
run_numa() {   # $1 = total concurrency
  local C=$1 per=$(( $1 / NN )) pids="" cpids="" n
  for n in $(seq 0 $((NN - 1))); do
    numactl --cpunodebind=$n --membind=$n $SERVER -m "$GGUF" --load-mode none -ngl 0 -t $TPN -tb $TPN \
      -c $((1024 * per)) --parallel $per --host 127.0.0.1 --port $((8200 + n)) --no-webui \
      > $OUT/server_C${C}_n$n.log 2>&1 &
    pids="$pids $!"
  done
  local arr=($pids)
  for n in $(seq 0 $((NN - 1))); do
    for i in $(seq 1 300); do
      curl -sf http://127.0.0.1:$((8200 + n))/health > /dev/null && break
      kill -0 ${arr[$n]} 2>/dev/null || { echo "server $n died:"; tail -3 $OUT/server_C${C}_n$n.log; kill $pids 2>/dev/null; exit 1; }
      sleep 2
    done
  done
  for n in $(seq 0 $((NN - 1))); do
    venv/bin/python benchmarks/run_llamacpp_concurrency.py --url http://127.0.0.1:$((8200 + n)) \
      --concurrency $per --requests $(( per < 2 ? 8 : 4 * per )) --label "C=$C node=$n threads=$TPN" \
      --prompts snellius/benchmark_prompts.json --task legal > $OUT/client_C${C}_n$n.json &
    cpids="$cpids $!"
  done
  wait $cpids          # clients only
  kill $pids; wait 2>/dev/null
  python3 - "$OUT" "$C" <<'PY' >> $OUT/serving_numa.jsonl
import json, sys, glob
out, C = sys.argv[1], sys.argv[2]
rows = [json.loads(open(f).read()) for f in sorted(glob.glob(f"{out}/client_C{C}_n*.json"))]
tok = sum(r["output_tokens"] for r in rows); wall = max(r["wall_seconds"] for r in rows)
print(json.dumps({"total_concurrency": int(C), "servers": len(rows), "output_tokens": tok,
                  "longest_wall_seconds": wall, "summed_output_tokens_per_second": round(tok / wall, 2),
                  "per_server_tok_s": [r["output_tokens_per_second"] for r in rows]}))
PY
}
export -f run_numa; export OUT SERVER GGUF NN TPN
for C in ${CONCS:-8 16 32 64 128}; do   # CONCS="256 512" via sbatch --export=ALL,CONCS=...
  srun --ntasks=1 --cpus-per-task=$SLURM_CPUS_ON_NODE --exclusive bash -c "run_numa $C"
done
cat $OUT/serving_numa.jsonl
