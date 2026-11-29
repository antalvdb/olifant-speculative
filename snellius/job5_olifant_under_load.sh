#!/bin/bash
#SBATCH --job-name=olifant-under-load
#SBATCH --partition=fat_genoa
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=05:00:00
#SBATCH --output=/projects/0/prjs1093/experiments/olifant-cpu/kit/logs/job5-%j.out
# Does the 1.16x of gated Olifant drafting survive (a) on 24 threads bound to one NUMA node and
# (b) while the other 7 NUMA nodes each run a llama-server under steady load (8 parallel requests)?
# Phase A: NUMA node 0 benchmark, rest of the node idle.  Phase B: the same, with the 7 servers loaded.
# Each phase is its own job step, so EAR gives energy per phase.
export OLIFANT_ROOT=/projects/0/prjs1093/experiments/olifant-cpu/kit
export GGUF=/projects/0/prjs1093/experiments/olifant-cpu/models/mistral-7b-v0.1.Q4_K_M.gguf
export HF_HOME=/projects/0/prjs1093/experiments/olifant-cpu/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source /projects/0/prjs1093/experiments/olifant-cpu/env-timbl7.sh
module load Python/3.11.3-GCCcore-12.3.0
unset PYTHONPATH
set -u
cd $OLIFANT_ROOT
OUT=results/snellius-$SLURM_JOB_ID; mkdir -p $OUT
SERVER=llama.cpp/build/bin/llama-server
VARIANTS="merged:5:p0.8 merged:5:p0.8:c3"
bench() {   # $1 = phase label; Olifant benchmark (and its timblserver child) bound to NUMA node 0, 24 threads
  numactl --cpunodebind=0 --membind=0 venv/bin/python benchmarks/run_benchmark_cpu.py variants \
    --gguf "$GGUF" --threads 24 --prompts-file snellius/benchmark_prompts.json --n-prompts 100 --tasks legal \
    --dist-model models/olifant-eurlex --variants $VARIANTS --output $OUT/variants_$1.csv
  venv/bin/python scripts/summarize_cpu_variants.py $OUT/variants_$1.csv | tee $OUT/variants_summary_$1.txt
}
phase_load() {
  local spids="" cpids="" n
  for n in 1 2 3 4 5 6 7; do
    numactl --cpunodebind=$n --membind=$n $SERVER -m "$GGUF" --load-mode none -ngl 0 -t 24 -tb 24 \
      -c 8192 --parallel 8 --host 127.0.0.1 --port $((8300 + n)) --no-webui > $OUT/server_n$n.log 2>&1 &
    spids="$spids $!"
  done
  local arr=($spids)
  for n in 1 2 3 4 5 6 7; do
    for i in $(seq 1 300); do
      curl -sf http://127.0.0.1:$((8300 + n))/health > /dev/null && break
      kill -0 ${arr[$((n-1))]} 2>/dev/null || { echo "server $n died"; tail -3 $OUT/server_n$n.log; kill $spids; exit 1; }
      sleep 2
    done
  done
  # steady background load: 8 parallel requests per server, far more requests than the benchmark needs.
  # The load clients run on their server's own NUMA node, so node 0 is left to the benchmark.
  for n in 1 2 3 4 5 6 7; do
    numactl --cpunodebind=$n --membind=$n venv/bin/python benchmarks/run_llamacpp_concurrency.py \
      --url http://127.0.0.1:$((8300 + n)) --concurrency 8 --requests 100000 --label "load node=$n" \
      --prompts snellius/benchmark_prompts.json --task legal > $OUT/load_client_n$n.json 2>&1 &
    cpids="$cpids $!"
  done
  sleep 30
  date +"load started %T" ; uptime
  bench loaded
  uptime
  kill $cpids $spids 2>/dev/null; wait 2>/dev/null
  # served tokens during phase B, from the server logs
  grep -h "eval time" $OUT/server_n*.log | grep -v "prompt eval" | awk '{for(i=1;i<=NF;i++) if($i=="/") n+=$(i+1)} END {print "background output tokens generated during phase B:", n}'
}
export -f bench phase_load; export OUT SERVER GGUF VARIANTS
srun --ntasks=1 --cpus-per-task=$SLURM_CPUS_ON_NODE --exclusive bash -c "bench idle"
srun --ntasks=1 --cpus-per-task=$SLURM_CPUS_ON_NODE --exclusive bash -c "phase_load"
echo "=== idle ==="; cat $OUT/variants_summary_idle.txt
echo "=== loaded ==="; cat $OUT/variants_summary_loaded.txt
