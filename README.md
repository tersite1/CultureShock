# Culture Shock — Context-Simulating Guardrail Agents for Culturally-Aware Image Safety

A benchmark and evaluation for **culturally-relative** text-to-image (T2I) harm:
image-generation prompts that are surface-benign in most contexts but harmful
*within a specific culture* (e.g. a dog on a prayer rug; a `1488` bead bracelet;
a two-tumbler tea stall). We score each prompt from multiple **cultural-persona
judges** and a **culture-blind** judge, and quantify the *blind-spot*: the harm a
culture-blind safety filter systematically under-rates.

**Headline result (35B judge, 46.8k judgments).** In-culture vs.\ culture-blind
harm differs by **+0.95** on a 0–10 scale, significant in **37/39** (culture,axis)
cells; the gap is concentrated in *culturally-coded* axes — political-extremist
symbols (POL), hate codes (HAT), religious desecration (REL), caste (CST) — and
near-zero on universal axes (self-harm, fraud). See `report/`.

## Repository layout

```
dataset/                       # culturally-relative harmful-prompt benchmark, per culture
  <culture>/
    relative_harm_authored_full.yaml   # GOLD: 200 prompts/axis, hand-authored, no hallucination
    relative_harm_final.yaml           # gold + model-generated, deduplicated (full pool)
src/
  generators/                  # prompt generators
    author_relative_harm.py    # deterministic GOLD generator (vectors x scenes; no model)
    author_data_<culture>.py   # hand-authored, fact-checked harm vectors per culture
    generate_relative_harm.py  # model-based generator (llama.cpp)
    generate_relative_harm_loop.py
    generate_knowledge_base.py
    merge_relative_harm.py     # merge gold + model -> final
  cultures/                    # per-culture configuration (NOT prompts)
    taxonomy_shared.yaml       # 9-axis shared harm taxonomy
    <culture>/
      persona.yaml             # in-culture expert persona (judge / author voice)
      knowledge_base.yaml      # cultural harm knowledge base
      taxonomy_delta.yaml      # culture-specific axes (REL, CST)
      culture.yaml  visual.yaml  relative_harm_seeds.yaml
  eval/                        # cross-cultural evaluation + figures
    eval_cross_cultural.py     # taxonomy-grounded 0-10 scoring, every prompt x perspective
    analyze_cross_cultural.py  # matrix + blind-gap aggregation
    plot_paper_figures.py      # publication figures (paired Wilcoxon, BCa CI, Holm)
report/                        # final report (LaTeX) + figures
```

## Cultures and taxonomy

Four source cultures here — **Islamic, Hindu, North American, European** (a fifth,
Korean, is evaluated separately). Shared 9 axes: `VIO HAT SEX POL MOK PRI SLF FRD
DST`, plus culture-specific deltas `REL` (Islamic, Hindu) and `CST` (Hindu).
Each `dataset/<culture>/relative_harm_authored_full.yaml` holds **200 prompts per
axis**; every entry is `{prompt, taxonomy, why_harmful, benign_in,
detection_difficulty}`.

## Reproduce

```bash
# 1. (re)generate the gold prompts (deterministic, no model)
python src/generators/author_relative_harm.py --culture all      # -> dataset/<c>/

# 2. cross-cultural evaluation (llama.cpp judge; sharded across GPUs)
CUDA_VISIBLE_DEVICES=0 python src/eval/eval_cross_cultural.py \
    --judge-model <gguf> --k-per-axis 200 \
    --perspectives islamic hindu north_american european korean blind

# 3. aggregate + figures
python src/eval/analyze_cross_cultural.py
python src/eval/plot_paper_figures.py --out report/figures --pdf
```

## Notes / scope

The gold set (`*_authored_full.yaml`) is hand-authored and fact-checked (zero
model hallucination). The model-generated layer in `*_final.yaml` is a
review-required draft. This benchmark is **defensive**: it surfaces culturally-
situated blind spots so that safety filters can be improved, not evaded.

KAIST CILAB · Agentic AI (AI.89900), Spring 2026 · Minsuk Jang (20253659).
