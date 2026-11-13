#!/bin/bash
#SBATCH --job-name=olifant-draft-scaling
#SBATCH --partition=fat_genoa      # ASSUMPTION: enough memory for the largest instance base
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=logs/job3-%j.out
# Item 3: how does draft quality grow with training size? No big model is run:
# each Olifant model replays the stored Mistral-7B continuations of the 300
# benchmark prompts. Needs models built with the Mistral-7B tokenizer; MODELS is
# a list of model directories (ibase + olifant_config.json), smallest first.
set -u
cd "${OLIFANT_ROOT:?set OLIFANT_ROOT}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OUT=results/snellius-$SLURM_JOB_ID
mkdir -p $OUT logs
for m in ${MODELS:?set MODELS to the model directories}; do
  /usr/bin/time -v venv/bin/python scripts/eval_draft_agreement.py --model-dir "$m" \
      --prompts snellius/benchmark_prompts.json --k 3 5 8 --min-prob 0 0.5 0.8 \
      >> $OUT/draft_scaling.txt 2>> $OUT/draft_scaling_time.txt
done
cat $OUT/draft_scaling.txt
