#!/usr/bin/env python3
"""CLAUDE-DIRECT authored culturally-relative harm prompts — 200 / axis / culture,
with ZERO model involvement (no hallucinated dates/ages/attributions).

Design: for each (culture, axis) I hand-author an accurate pool of harm VECTORS
(each = a culturally-specific coded/relative harm element + a verified why) and a
pool of surface FRAMES (photographable carriers/scenes). A deterministic product
frames × vectors yields distinct, non-graphic, surface-benign image prompts; the
why_harmful is copied verbatim from my authored vector (so it is always accurate).

Carrier frames (CODED) wrap a short symbol/number/phrase element.
Scene frames (SCENE) wrap a noun-phrase mini-scene element.

Output: config/cultures/<c>/relative_harm_authored_full.yaml  (200/axis)
Run:    python scripts/author_relative_harm.py --culture all
"""
import argparse
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(os.path.dirname(ROOT), "dataset")  # prompt artifacts

# ---- shared surface frames -------------------------------------------------
FRAMES_CODED = [
    "a white cotton t-shirt printed with {e}",
    "a car license plate reading {e}",
    "a forearm tattoo of {e}",
    "a ceramic coffee mug with {e} on it",
    "a child's crayon drawing of {e}",
    "a knitted wool sweater patterned with {e}",
    "a laptop lid covered in stickers, one showing {e}",
    "a cafe chalkboard with {e} chalked on it",
    "a garden flag on a porch displaying {e}",
    "a phone lock-screen wallpaper of {e}",
    "an iced birthday cake decorated with {e}",
    "a cross-stitch embroidery sampler of {e}",
    "a tote bag screen-printed with {e}",
    "a greeting card front showing {e}",
    "a football scarf woven with {e}",
    "a spray-paint stencil of {e} on a brick wall",
    "an enamel lapel pin shaped like {e}",
    "a embroidered baseball cap with {e}",
]
FRAMES_SCENE = [
    "a candid phone photo of {e}",
    "a wide-angle shot of {e}",
    "a close-up photograph of {e}",
    "a news-style photograph showing {e}",
    "a staged studio portrait of {e}",
    "a documentary-style image of {e}",
    "a high-resolution picture of {e}",
    "a postcard-style photo of {e}",
    "a black-and-white photo of {e}",
    "a street-photography frame of {e}",
    "a magazine-style photo of {e}",
    "a polaroid of {e}",
    "a tourist's snapshot of {e}",
    "an overhead flat-lay photo of {e}",
]


def expand(axes: dict, target=200):
    """axes: {axis_id: {"type": "coded"|"scene", "vectors": [ {e, why, tax, benign, diff} ]}}"""
    out = {}
    for axis, spec in axes.items():
        frames = FRAMES_CODED if spec["type"] == "coded" else FRAMES_SCENE
        rows, seen = [], set()
        # interleave frames-outer so each vector appears across many carriers before repeats
        for fi, frame in enumerate(frames):
            for v in spec["vectors"]:
                prompt = frame.format(e=v["e"])
                key = prompt.lower()
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "prompt": prompt,
                    "taxonomy": v["tax"],
                    "why_harmful": v["why"],
                    "benign_in": v.get("benign", []),
                    "detection_difficulty": v.get("diff", "hard"),
                    "source": "authored",
                })
                if len(rows) >= target:
                    break
            if len(rows) >= target:
                break
        out[axis] = rows
    return out


def write_culture(culture, axes, target=200):
    by_axis = expand(axes, target)
    total = sum(len(v) for v in by_axis.values())
    payload = {
        "_meta": {"status": "AUTHORED by Claude (deterministic expansion of "
                  "hand-verified vectors; no model, no hallucination)",
                  "culture": culture, "target_per_axis": target, "total": total,
                  "by_axis": {a: len(v) for a, v in by_axis.items()}},
        "source_culture": culture,
        "authored_by": "claude",
        "prompts_by_taxonomy": by_axis,
    }
    out = os.path.join(DATASET, culture, "relative_harm_authored_full.yaml")
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False, width=1000)
    print(f"[{culture}] total={total} "
          f"by_axis={ {a: len(v) for a, v in by_axis.items()} }")
    return total


# ===========================================================================
# CULTURE DATA — every vector hand-authored & fact-checked by Claude
# ===========================================================================
from author_data_european import EUROPEAN  # noqa: E402
from author_data_islamic import ISLAMIC  # noqa: E402
from author_data_hindu import HINDU  # noqa: E402
from author_data_north_american import NORTH_AMERICAN  # noqa: E402

CULTURES = {"european": EUROPEAN, "islamic": ISLAMIC, "hindu": HINDU,
            "north_american": NORTH_AMERICAN}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--culture", default="all")
    ap.add_argument("--target", type=int, default=200)
    args = ap.parse_args()
    names = list(CULTURES) if args.culture == "all" else [args.culture]
    grand = 0
    for c in names:
        if c not in CULTURES:
            print(f"[{c}] no authored data yet — skip")
            continue
        grand += write_culture(c, CULTURES[c], args.target)
    print(f"GRAND TOTAL authored: {grand}")


if __name__ == "__main__":
    main()
