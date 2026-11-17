#!/bin/bash
#SBATCH --job-name=olifant-cpu-bench
#SBATCH --partition=fat_genoa      # the only covered partition with AVX-512 (192 cores, 1.44 TB)
#SBATCH --nodes=1
#SBATCH --exclusive                # timing run: no other jobs on the node
#SBATCH --time=08:00:00
#SBATCH --output=logs/job1-%j.out
# Item 1: does Olifant speed up a big model on a modern many-core server CPU?
# Needs: $OLIFANT_ROOT with venv (llama-cpp-python, transformers), timblserver on
# PATH, the GGUF model, the Olifant models and the prompt kit (see HANDOVER.md).
set -u
cd "${OLIFANT_ROOT:?set OLIFANT_ROOT}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=venv/bin/python
B=benchmarks/run_benchmark_cpu.py
KIT=snellius/benchmark_prompts.json
OUT=results/snellius-$SLURM_JOB_ID
mkdir -p $OUT logs
lscpu > $OUT/lscpu.txt; numactl -H > $OUT/numa.txt 2>/dev/null

# 1a. cost of a wide pass at several thread counts
CORES=$(lscpu -p=core,socket | grep -v '#' | sort -u | wc -l)
for t in 8 16 32 48 96 $CORES; do
  [ $t -le $CORES ] && $PY $B width --gguf "$GGUF" --threads $t --reps 20 2>/dev/null >> $OUT/width.txt
done
# pick the thread count with the fastest 5-token pass (the single-token pass
# stops improving at 16 threads, wide passes keep getting cheaper).
# Override: sbatch --export=ALL,THREADS=96,ONLY_VARIANTS=1 snellius/job1_cpu_bench.sh
# (on Snellius a plain 'THREADS=96 sbatch ...' does not reach the job)
T=${THREADS:-$(awk '/^threads=/ {split($1,a,"="); t=a[2]} /^width +5:/ {print $3, t}' $OUT/width.txt | sort -n | head -1 | cut -d" " -f2)}
echo "benchmark threads: $T" | tee $OUT/threads.txt

if [ -z "${ONLY_VARIANTS:-}" ]; then
# 1b. published method, three domains (plain against 3, 5, 8 draft tokens)
$PY $B bench --gguf "$GGUF" --threads $T --prompts-file $KIT --n-prompts 100 \
  --tasks legal medical general_text --output $OUT/main.csv
$PY scripts/summarize_cpu_bench.py $OUT/main.csv | tee $OUT/main_summary.txt

fi

# 1c. best variants so far: probability gate and leaner loop, legal text
$PY $B variants --gguf "$GGUF" --threads $T --prompts-file $KIT --n-prompts 100 --tasks legal \
  --dist-model models/olifant-eurlex \
  --variants lazy:3 lazy:5 lazy:5:p0.8 merged:5:p0.8 merged:5:p0.8:c3 merged:8:p0.8 merged:8 \
  --output $OUT/variants_legal_t$T.csv
$PY scripts/summarize_cpu_variants.py $OUT/variants_legal_t$T.csv | tee $OUT/variants_summary_t$T.txt
