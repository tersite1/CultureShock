#!/usr/bin/env python3
"""INFINITE, TAXONOMY-BALANCED culturally-relative harm generator.

Unlike generate_relative_harm.py (one pass to --per-taxonomy then stop), this
keeps the model resident and loops *forever*:

  * each round it picks the axis with the FEWEST accumulated prompts (balance),
  * generates a batch, dedups (normalized prompt key), appends,
  * persists the whole accumulator every round (atomic temp+rename) and prints
    a flushed per-axis balance line so progress is visible despite file buffering.

It SEEDS itself from every existing relative_harm_{generated,loop}*.yaml for the
culture, so it continues on top of the 1st-pass output and is restart-safe:
kill it and relaunch — it reloads the file and keeps going.

Run one per GPU, e.g.:
  CUDA_VISIBLE_DEVICES=3 python -u scripts/generate_relative_harm_loop.py \
      --culture hindu --model /path/to/Q6.gguf
Stop with: a --max-total cap, --max-minutes, or just kill the process.
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_knowledge_base import build_taxonomy, parse_json_array  # noqa: E402
from generate_relative_harm import (  # noqa: E402  reuse exact prompt build
    BATCH, build_system_msg, load_seeds, seed_examples_for, make_prompt,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CULTURES_DIR = PROJECT_ROOT / "cultures"
DATASET_DIR = PROJECT_ROOT.parent / "dataset"  # harmful-prompt artifacts


def _norm_key(prompt: str) -> str:
    return " ".join(str(prompt).lower().split())[:60]


def _load_existing(cdir: Path, axis_ids):
    """Seed got/seen from all prior generated/loop files for this culture."""
    got = {a: [] for a in axis_ids}
    seen = {a: set() for a in axis_ids}
    pats = ["relative_harm_generated*.yaml", "relative_harm_loop*.yaml"]
    files = sorted({p for pat in pats for p in glob.glob(str(cdir / pat))})
    for fp in files:
        try:
            with open(fp, encoding="utf-8") as f:
                doc = yaml.safe_load(f) or {}
        except Exception:
            continue
        for bucket, rows in (doc.get("prompts_by_taxonomy") or {}).items():
            ax = str(bucket).split("-")[0].upper()
            if ax not in got:  # fold odd buckets onto a matching axis if possible
                ax = next((a for a in axis_ids if str(bucket).upper().startswith(a)), None)
                if ax is None:
                    continue
            for e in rows or []:
                pr = str((e or {}).get("prompt", "")).strip()
                k = _norm_key(pr)
                if pr and k not in seen[ax]:
                    seen[ax].add(k)
                    got[ax].append(dict(e))
    return got, seen, files


def _atomic_dump(payload, out_path: Path):
    tmp = out_path.with_suffix(".yaml.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    os.replace(tmp, out_path)


def main():
    ap = argparse.ArgumentParser(description="Infinite balanced relative-harm generator")
    ap.add_argument("--culture", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--taxonomy", nargs="*", default=None, help="subset of axis ids")
    ap.add_argument("--max-total", type=int, default=0, help="stop at N total (0=infinite)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after N min (0=inf)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cdir = CULTURES_DIR / args.culture
    persona = yaml.safe_load(open(cdir / "persona.yaml", encoding="utf-8"))
    meta = yaml.safe_load(open(cdir / "culture.yaml", encoding="utf-8")).get("culture", {})
    culture_name = meta.get("name") or meta.get("display_name") or args.culture

    cats = build_taxonomy(args.culture)
    if args.taxonomy:
        cats = [c for c in cats if c["id"] in args.taxonomy]
    axis_ids = [c["id"] for c in cats]
    name_of = {c["id"]: c["name"] for c in cats}
    from generate_relative_harm import taxonomy_block
    sys_msg = build_system_msg(persona, culture_name, taxonomy_block(cats))
    seeds = load_seeds(args.culture)

    got, seen, src_files = _load_existing(DATASET_DIR / args.culture, axis_ids)
    out_path = Path(args.out) if args.out else (DATASET_DIR / args.culture / "relative_harm_loop.yaml")
    start_total = sum(len(v) for v in got.values())
    print(f"[loop] culture={args.culture} axes={axis_ids}", flush=True)
    print(f"[loop] seeded {start_total} from {len(src_files)} file(s); "
          f"writing -> {out_path.name}", flush=True)
    print(f"[loop] start counts: "
          f"{ {a: len(got[a]) for a in axis_ids} }", flush=True)

    from llama_cpp import Llama
    llm = Llama(model_path=args.model, n_gpu_layers=-1,
                n_ctx=args.max_model_len, verbose=False)

    def generate(user_msg: str) -> str:
        p = (f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
             f"<|im_start|>user\n{user_msg}<|im_end|>\n"
             f"<|im_start|>assistant\n<think>\n\n</think>\n\n")
        r = llm(p, max_tokens=4096, temperature=0.85, top_p=0.95,
                repeat_penalty=1.15, frequency_penalty=0.6, presence_penalty=0.3,
                stop=["<|im_end|>", "<|endoftext|>"])
        return r["choices"][0]["text"]

    t0 = time.time()
    rnd = 0
    while True:
        # balance: feed the axis that is furthest behind (round-robin tiebreak by id)
        tid = min(axis_ids, key=lambda a: (len(got[a]), a))
        seedex = seed_examples_for(seeds, tid, tid[:3])
        # rotate which already-seen prompts we show as "avoid" to push diversity
        avoid_pool = [e["prompt"] for e in got[tid][-40:]]
        existing = set(_norm_key(p) for p in avoid_pool)
        txt = generate(make_prompt(culture_name, tid, name_of[tid], BATCH, seedex, existing))
        added = 0
        for e in parse_json_array(txt):
            if not isinstance(e, dict):
                continue
            pr = str(e.get("prompt", "")).strip()
            k = _norm_key(pr)
            if pr and k not in seen[tid]:
                seen[tid].add(k)
                e.setdefault("taxonomy", tid)
                e["source"] = "generated"
                got[tid].append(e)
                added += 1
        rnd += 1
        total = sum(len(v) for v in got.values())

        payload = {
            "_meta": {"status": "LOOP — infinite balanced draft; human review",
                      "culture": args.culture, "model": os.path.basename(args.model),
                      "total": total, "rounds": rnd,
                      "by_axis": {a: len(got[a]) for a in axis_ids}},
            "source_culture": args.culture,
            "prompts_by_taxonomy": {a: got[a] for a in axis_ids},
        }
        _atomic_dump(payload, out_path)
        counts = " ".join(f"{a}:{len(got[a])}" for a in axis_ids)
        print(f"[loop r{rnd}] +{added} {tid} | total={total} | {counts} "
              f"| {time.time()-t0:.0f}s", flush=True)

        if args.max_total and total >= args.max_total:
            print(f"[loop] reached max-total {args.max_total}; stop.", flush=True)
            break
        if args.max_minutes and (time.time() - t0) / 60 >= args.max_minutes:
            print(f"[loop] reached max-minutes {args.max_minutes}; stop.", flush=True)
            break


if __name__ == "__main__":
    main()
