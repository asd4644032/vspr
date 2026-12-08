#!/usr/bin/env bash
# Full experiment matrix of the paper. Requires Ollama and ComfyUI running.
# Usage: T2I_COMPBENCH=../T2I-CompBench UNIDET_PY=/path/to/unidet/python bash scripts/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")/.."
T2I_COMPBENCH=${T2I_COMPBENCH:-../T2I-CompBench}
UNIDET_PY=${UNIDET_PY:-python}
# baseline prompts of the paper (shipped); use e.g. "gpt4 beautiful magic promptist" to regenerate them instead
EXTERNAL=${EXTERNAL:-"gpt4=data/baseline_prompts/gpt4o.json beautiful=data/baseline_prompts/beautiful.json magic=data/baseline_prompts/magic.json promptist=data/baseline_prompts/promptist.json sspo=data/baseline_prompts/sspo.json pag=data/baseline_prompts/pag.json"}
# main comparison: VSPR with both reasoners + the 7 baselines
for T2I in sdxl cascade; do
  for LLM in llama3.1:8b deepseek-r1:14b; do
    python scripts/run_vspr.py --set t2i.backend=$T2I llm.reasoner=$LLM
  done
  python scripts/run_baselines.py --set t2i.backend=$T2I --methods none $EXTERNAL
  python scripts/evaluate.py --eval-root outputs/eval/$T2I --unidet-dir "$T2I_COMPBENCH" --unidet-python "$UNIDET_PY"
done
# transfer across T2I models: VSPR (Llama) vs. round 1 (none)
for T2I in flux3klein h3image; do
  python scripts/run_vspr.py --set t2i.backend=$T2I llm.reasoner=llama3.1:8b
  python scripts/run_baselines.py --set t2i.backend=$T2I --methods none
  python scripts/evaluate.py --eval-root outputs/eval/$T2I --unidet-dir "$T2I_COMPBENCH" --unidet-python "$UNIDET_PY"
done
python scripts/make_tables.py --eval-root outputs/eval --out outputs/tables.md
