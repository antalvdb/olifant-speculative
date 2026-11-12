#!/bin/bash
# Follow-up tests on the x86 server, queued behind the main CPU benchmark.
cd /root/olifant-cpu || exit 1
export PATH=/root/olifant-cpu/local/bin:$PATH
export LD_LIBRARY_PATH=/root/olifant-cpu/local/lib
LOG=logs/followups.log
PY=venv/bin/python
B=benchmarks/run_benchmark_cpu.py
while pgrep -f "[r]un_bench_only.sh" > /dev/null; do sleep 60; done
echo "$(date) start follow-ups" >> $LOG

# 1. Thread count: pass width at 32 threads (16 cores, 2 threads each)
$PY $B width --threads 32 --reps 20 2>/dev/null >> logs/cpu_width.txt

# 2. Leaner loop and confidence gates, legal text, 100 prompts
$PY $B variants --tasks legal --n-prompts 100 --threads 16 \
  --output results/results_cpu_variants_x86.csv --dist-model models/olifant-eurlex \
  --variants lazy:2 merged:2 lazy:3 merged:3 \
             lazy:5:d2 merged:5:d2 lazy:5:d3 merged:5:d3 merged:5:d4 \
             lazy:5:p0.5 merged:5:p0.5 lazy:5:p0.8 merged:5:p0.8 merged:8:p0.8 merged:8:p0.9 \
  >> $LOG 2>&1
echo "$(date) variants done" >> $LOG

# 3. Larger models: pass width only (does a wide pass get relatively cheaper?)
get() { $PY -c "from huggingface_hub import hf_hub_download as d; print(d('$1','$2'))" 2>> $LOG | tail -1; }
for spec in "TheBloke/SOLAR-10.7B-v1.0-GGUF solar-10.7b-v1.0.Q4_K_M.gguf" \
            "bartowski/Qwen2.5-14B-Instruct-GGUF Qwen2.5-14B-Instruct-Q4_K_M.gguf" \
            "bartowski/Qwen2.5-32B-Instruct-GGUF Qwen2.5-32B-Instruct-Q4_K_M.gguf" \
            "TheBloke/Mixtral-8x7B-v0.1-GGUF mixtral-8x7b-v0.1.Q4_K_M.gguf"; do
  set -- $spec
  path=$(get $1 $2)
  echo "== $2" >> logs/cpu_width_large.txt
  $PY $B width --gguf "$path" --threads 16 --reps 10 2>/dev/null >> logs/cpu_width_large.txt
done
echo "$(date) large-model width done" >> $LOG

# 4. SOLAR-10.7B shares the Mistral tokenizer: a real larger-model run with Olifant
solar=$(get TheBloke/SOLAR-10.7B-v1.0-GGUF solar-10.7b-v1.0.Q4_K_M.gguf)
$PY $B variants --gguf "$solar" --tasks legal --n-prompts 50 --threads 16 \
  --output results/results_cpu_variants_solar_x86.csv --dist-model models/olifant-eurlex \
  --variants lazy:3 merged:3 lazy:5:p0.8 merged:5:p0.8 >> $LOG 2>&1
echo "$(date) all follow-ups done" >> $LOG
