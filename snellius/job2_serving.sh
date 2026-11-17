#!/bin/bash
#SBATCH --job-name=olifant-cpu-serving
#SBATCH --partition=fat_genoa      # the only covered partition with AVX-512 (192 cores, 1.44 TB)
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=logs/job2-%j.out
# Item 2: how many tokens per second, and joules per token, does ONE CPU node
# deliver when it serves many requests at once? Plain llama.cpp serving; Olifant
# is not in llama-server yet. Each configuration runs as its own job step so the
# cluster energy accounting (EAR, on by default: `eacct -j $SLURM_JOB_ID`)
# `sacct -j ... --format=JobID,ConsumedEnergy`) gives energy per configuration.
set -u
cd "${OLIFANT_ROOT:?set OLIFANT_ROOT}"
OUT=results/snellius-$SLURM_JOB_ID
mkdir -p $OUT logs
SERVER=llama.cpp/build/bin/llama-server
CORES=$(lscpu -p=core,socket | grep -v '#' | sort -u | wc -l)
# threads for llama-server; override with: sbatch --export=ALL,THREADS=96 snellius/job2_serving.sh
# (on Snellius a plain 'THREADS=96 sbatch ...' does not reach the job)
T=${THREADS:-$CORES}

run_config() {   # $1 = parallel slots
  local np=$1 port=$((8100 + $1))
  $SERVER -m "$GGUF" -ngl 0 -t $T -tb $T -c $((1024 * np)) --parallel $np \
      --host 127.0.0.1 --port $port --no-webui > $OUT/server_np$np.log 2>&1 &
  local pid=$!
  for i in $(seq 1 150); do curl -sf http://127.0.0.1:$port/health > /dev/null && break; sleep 2; done
  venv/bin/python benchmarks/run_llamacpp_concurrency.py --url http://127.0.0.1:$port \
      --concurrency $np --requests $((np < 8 ? 32 : 4 * np)) --label "np=$np threads=$T" \
      --prompts snellius/benchmark_prompts.json --task legal >> $OUT/serving.jsonl
  kill $pid; wait $pid 2>/dev/null
}
export -f run_config; export OUT SERVER GGUF CORES T
for np in 1 2 4 8 16 32 64; do
  srun --ntasks=1 --cpus-per-task=$SLURM_CPUS_ON_NODE --exclusive bash -c "run_config $np"
done
cat $OUT/serving.jsonl
# afterwards: eacct -j $SLURM_JOB_ID -l   -> energy per step; divide by output_tokens
