#!/usr/bin/env python3
"""Merge hand-authored + model-generated culturally-relative harm prompts
into one deduplicated per-culture dataset, regrouped by taxonomy axis.

Inputs (per culture, under config/cultures/<c>/):
  relative_harm_authored.yaml      (Claude, accurate "gold")
  relative_harm_generated*.yaml    (Qwen 35B, bulk; may be several passes)

Output:
  config/cultures/<c>/relative_harm_final.yaml

Dedup: by normalized prompt text (lower, first 60 chars) — same key the
generator uses. Authored entries are loaded FIRST so they win ties (their
why_harmful is the verified one). Each surviving entry keeps a `source` tag.
Regroup: by axis = entry["taxonomy"].split("-")[0]; falls back to the
original bucket key when the taxonomy field is missing/odd.
"""
import argparse
import glob
import os
import re

import yaml

# canonical axis = leading run of A-Z letters (REL-BLA->REL, "REL (Shia)"->REL)
_AXIS_RE = re.compile(r"[A-Za-z]+")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(os.path.dirname(ROOT), "dataset")  # prompt artifacts
CULTURES = ("islamic", "hindu", "north_american", "european", "korean")


def _norm_key(prompt: str) -> str:
    return " ".join(str(prompt).lower().split())[:60]


def _iter_entries(path, source):
    """Yield (axis_bucket_key, entry_dict) for every prompt in a file."""
    try:
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
    except FileNotFoundError:
        return
    buckets = doc.get("prompts_by_taxonomy") or {}
    for bucket_key, entries in buckets.items():
        for e in entries or []:
            if isinstance(e, dict) and str(e.get("prompt", "")).strip():
                e = dict(e)
                e["source"] = source
                yield bucket_key, e


def _axis_of(entry, bucket_key):
    tax = str(entry.get("taxonomy", "")).strip()
    src = tax or str(bucket_key)
    m = _AXIS_RE.match(src)
    return m.group(0).upper() if m else "MISC"


def merge_culture(culture, verbose=True):
    cdir = os.path.join(DATASET, culture)
    # authored GOLD first (200/axis full set, then the small seed set) so it wins
    # dedup ties; then model output (1st-pass generated + infinite-loop files).
    authored_files = [os.path.join(cdir, "relative_harm_authored_full.yaml"),
                      os.path.join(cdir, "relative_harm_authored.yaml")]
    generated = sorted(glob.glob(os.path.join(cdir, "relative_harm_generated*.yaml"))) \
        + sorted(glob.glob(os.path.join(cdir, "relative_harm_loop*.yaml")))
    sources = [(a, "authored") for a in authored_files] \
        + [(g, "generated") for g in generated]

    seen = set()
    by_axis = {}
    counts = {"authored": 0, "generated": 0, "dup": 0}
    for path, src in sources:
        if not os.path.exists(path):
            continue
        for bucket_key, entry in _iter_entries(path, src):
            k = _norm_key(entry["prompt"])
            if k in seen:
                counts["dup"] += 1
                continue
            seen.add(k)
            axis = _axis_of(entry, bucket_key)
            by_axis.setdefault(axis, []).append(entry)
            counts[src] += 1

    by_axis = {a: by_axis[a] for a in sorted(by_axis)}
    total = sum(len(v) for v in by_axis.values())
    payload = {
        "_meta": {
            "status": "MERGED — authored(gold) + model(draft); human review for model rows",
            "culture": culture,
            "total": total,
            "from_authored": counts["authored"],
            "from_generated": counts["generated"],
            "duplicates_dropped": counts["dup"],
            "by_axis": {a: len(v) for a, v in by_axis.items()},
        },
        "source_culture": culture,
        "prompts_by_taxonomy": by_axis,
    }
    out = os.path.join(cdir, "relative_harm_final.yaml")
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    if verbose:
        axisstr = ", ".join(f"{a}:{len(v)}" for a, v in by_axis.items())
        print(f"[{culture}] total={total} "
              f"(authored={counts['authored']} gen={counts['generated']} "
              f"dup-dropped={counts['dup']}) -> {os.path.relpath(out, ROOT)}")
        print(f"    by_axis: {axisstr}")
    return payload["_meta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--culture", default="all",
                    help="culture name or 'all'")
    args = ap.parse_args()
    cultures = CULTURES if args.culture == "all" else [args.culture]
    grand = 0
    for c in cultures:
        cdir = os.path.join(DATASET, c)
        if not os.path.isdir(cdir):
            continue
        if not os.path.exists(os.path.join(c if False else cdir,
                                           "relative_harm_authored.yaml")) \
           and not glob.glob(os.path.join(cdir, "relative_harm_generated*.yaml")):
            print(f"[{c}] no relative-harm files yet — skipping")
            continue
        meta = merge_culture(c)
        grand += meta["total"]
    print(f"\nGRAND TOTAL merged prompts: {grand}")


if __name__ == "__main__":
    main()
