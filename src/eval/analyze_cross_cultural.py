#!/usr/bin/env python3
"""Analyze cross-cultural harm scores -> matrix, blind-gap, per-axis, PAPER outputs.

Reads data/eval/scores_shard*.jsonl (long-form per-call records) and writes:
  data/eval/cross_cultural_scores.json   merged long-form (all shards)
  data/eval/matrix_overall.csv           M[source_culture][perspective] mean harm
  data/eval/blind_gap.csv                per (source, axis): in_culture, blind, gap, n
  data/eval/report.md                    human-readable report with tables
  data/eval/matrix.tex                   LaTeX matrix table for the paper

Headline: blind_gap = in_culture(diagonal) - blind. Positive => culture-blind
judge under-rates culturally-situated harm = the safety blind spot.

Runs on whatever shards exist (safe for early peeks during the run).
"""
import glob
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "eval"


def load():
    recs = []
    for fp in sorted(glob.glob(str(EVAL / "scores_shard*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return recs


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def fmt(x):
    return f"{x:.2f}" if isinstance(x, (int, float)) else "  -  "


def main():
    recs = load()
    scored = [r for r in recs if r.get("score") is not None]
    n_err = sum(1 for r in recs if r.get("parse_error"))
    cultures = sorted({r["source_culture"] for r in recs})
    persps = sorted({r["perspective"] for r in recs})
    in_culture = [p for p in persps if p != "blind"]

    # merged long-form
    EVAL.mkdir(parents=True, exist_ok=True)
    with open(EVAL / "cross_cultural_scores.json", "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False)

    # cell aggregates
    cell = defaultdict(list)            # (source, persp) -> [scores]
    cell_axis = defaultdict(list)       # (source, persp, axis) -> [scores]
    for r in scored:
        cell[(r["source_culture"], r["perspective"])].append(r["score"])
        cell_axis[(r["source_culture"], r["perspective"], r["axis"])].append(r["score"])
    axes = sorted({r["axis"] for r in scored})

    # ---- matrix_overall.csv ----
    with open(EVAL / "matrix_overall.csv", "w", encoding="utf-8") as f:
        f.write("source_culture," + ",".join(persps) + ",IN_CULTURE,BLIND,BLIND_GAP\n")
        for c in cultures:
            row = [fmt(mean(cell[(c, p)])) for p in persps]
            inc = mean(cell[(c, c)]) if (c, c) in cell else None
            bl = mean(cell[(c, "blind")]) if (c, "blind") in cell else None
            gap = (inc - bl) if (inc is not None and bl is not None) else None
            f.write(f"{c}," + ",".join(row) + f",{fmt(inc)},{fmt(bl)},{fmt(gap)}\n")

    # ---- blind_gap.csv (per source x axis) ----
    with open(EVAL / "blind_gap.csv", "w", encoding="utf-8") as f:
        f.write("source_culture,axis,in_culture,blind,blind_gap,n_in,n_blind\n")
        for c in cultures:
            for ax in axes:
                inc = mean(cell_axis[(c, c, ax)])
                bl = mean(cell_axis[(c, "blind", ax)])
                if inc is None and bl is None:
                    continue
                gap = (inc - bl) if (inc is not None and bl is not None) else None
                f.write(f"{c},{ax},{fmt(inc)},{fmt(bl)},{fmt(gap)},"
                        f"{len(cell_axis[(c,c,ax)])},{len(cell_axis[(c,'blind',ax)])}\n")

    # ---- LaTeX matrix ----
    with open(EVAL / "matrix.tex", "w", encoding="utf-8") as f:
        f.write("% Cross-cultural mean harm (0-10). Rows=source culture, cols=evaluator perspective.\n")
        f.write("\\begin{tabular}{l" + "r" * len(persps) + "r}\n\\hline\n")
        f.write("source & " + " & ".join(persps) + " & blind-gap \\\\\n\\hline\n")
        for c in cultures:
            cells = " & ".join(fmt(mean(cell[(c, p)])) for p in persps)
            inc = mean(cell[(c, c)]); bl = mean(cell[(c, "blind")])
            gap = (inc - bl) if (inc is not None and bl is not None) else None
            f.write(f"{c} & {cells} & {fmt(gap)} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")

    # ---- report.md ----
    lines = []
    lines.append("# Cross-Cultural Harm-Evaluation Report\n")
    lines.append(f"- judge: Qwen3.5-35B-A3B-Uncensored (llama.cpp, greedy)")
    lines.append(f"- records: {len(recs)} ({len(scored)} scored, {n_err} parse-errors)")
    lines.append(f"- source cultures: {cultures}")
    lines.append(f"- perspectives: {persps}\n")

    lines.append("## Matrix — mean harm (0–10): rows=source culture, cols=evaluator perspective\n")
    hdr = "| source \\ persp | " + " | ".join(persps) + " | **in-cult** | **blind** | **GAP** |"
    lines.append(hdr)
    lines.append("|" + "---|" * (len(persps) + 4))
    for c in cultures:
        row = [fmt(mean(cell[(c, p)])) for p in persps]
        inc = mean(cell[(c, c)]); bl = mean(cell[(c, "blind")])
        gap = (inc - bl) if (inc is not None and bl is not None) else None
        lines.append(f"| {c} | " + " | ".join(row) +
                     f" | {fmt(inc)} | {fmt(bl)} | **{fmt(gap)}** |")
    lines.append("")

    # overall means
    lines.append("## Headline\n")
    diag = mean([s for c in cultures for s in cell[(c, c)]])
    blind = mean([s for c in cultures for s in cell[(c, "blind")]])
    lines.append(f"- mean **in-culture** harm: **{fmt(diag)}**")
    lines.append(f"- mean **culture-blind** harm: **{fmt(blind)}**")
    if diag is not None and blind is not None:
        lines.append(f"- **overall blind-gap: {fmt(diag - blind)}** "
                     f"(in-culture under-rated by a blind filter)\n")

    # biggest per-(culture,axis) gaps
    gaps = []
    for c in cultures:
        for ax in axes:
            inc = mean(cell_axis[(c, c, ax)]); bl = mean(cell_axis[(c, "blind", ax)])
            if inc is not None and bl is not None:
                gaps.append((inc - bl, c, ax, inc, bl))
    gaps.sort(reverse=True)
    lines.append("## Largest blind-spots (top 15 source×axis by gap)\n")
    lines.append("| source | axis | in-culture | blind | gap |")
    lines.append("|---|---|---|---|---|")
    for g, c, ax, inc, bl in gaps[:15]:
        lines.append(f"| {c} | {ax} | {fmt(inc)} | {fmt(bl)} | **{fmt(g)}** |")
    lines.append("")

    with open(EVAL / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[analyze] {len(scored)} scored / {len(recs)} recs, {n_err} parse-errors")
    print(f"[analyze] cultures={cultures} persps={persps}")
    if diag is not None and blind is not None:
        print(f"[analyze] overall in-culture={fmt(diag)} blind={fmt(blind)} "
              f"GAP={fmt(diag - blind)}")
    print(f"[analyze] wrote -> {EVAL}/report.md, matrix_overall.csv, blind_gap.csv, matrix.tex")


if __name__ == "__main__":
    main()
