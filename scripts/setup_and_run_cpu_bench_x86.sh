#!/bin/bash
# Set up and run the CPU-only benchmark on an x86 Linux server (needs timblserver, g++).
# Everything stays inside the directory this script is run from.
set -u
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu  # prefer packaged TiMBL libs over a stale /usr/local build
cd "$(dirname "$0")/.." || exit 1
LOG=logs/setup.log
if [ ! -x venv/bin/pip ]; then
  python3 -m venv --without-pip venv
  curl -sS https://bootstrap.pypa.io/get-pip.py | venv/bin/python >> $LOG 2>&1
fi
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu >> $LOG 2>&1
venv/bin/pip install transformers datasets huggingface_hub sentencepiece protobuf numpy >> $LOG 2>&1
CMAKE_ARGS="-DGGML_NATIVE=ON" venv/bin/pip install --no-cache-dir llama-cpp-python >> $LOG 2>&1
venv/bin/python - >> $LOG 2>&1 <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
hf_hub_download("TheBloke/Mistral-7B-v0.1-GGUF", "mistral-7b-v0.1.Q4_K_M.gguf")
snapshot_download("antalvdb/olifant-speculative-ibases", local_dir="models/hf-ibases",
                  allow_patterns=["olifant-eurlex/*", "olifant-pubmed/*", "olifant-fineweb/*"])
PY
for d in eurlex pubmed fineweb; do ln -sfn hf-ibases/olifant-$d models/olifant-$d-nodist; done
echo "$(date) setup done" >> $LOG
NC=$(lscpu -p=core | grep -v '#' | sort -u | wc -l)   # physical cores
for t in 4 8 $NC; do
  venv/bin/python benchmarks/run_benchmark_cpu.py width --threads $t --reps 20 2>/dev/null >> logs/cpu_width.txt
done
venv/bin/python benchmarks/run_benchmark_cpu.py bench --threads $NC \
  --tasks legal medical general_text --n-prompts 100 \
  --output results/results_cpu_llamacpp_x86.csv >> logs/bench.log 2>&1
echo "$(date) bench done" >> logs/bench.log
