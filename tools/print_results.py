#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

COLS = [("metric_iou_10", "@0.1"), ("metric_iou_30", "@0.3"), ("metric_iou_50", "@0.5"), ("mean_iou_10_50", "mean")]


def overall(eval_dir: Path, ds: str):
    vals = []
    for kind in ("ap", "loc_acc"):
        f = eval_dir / ds / f"{ds}_evaluation_result_{kind}.csv"
        if not f.exists():
            return None
        with f.open() as fh:
            row = next(r for r in csv.DictReader(fh) if r["class_name"] == "ALL")
        vals += [float(row[k]) for k, _ in COLS]
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["nih", "mimic"], required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    runs = [r.split("=", 1) for r in args.runs]
    titles = {"nih": "NIH ChestX-ray14 (test448)", "mimic": "MIMIC-CXR (held-out)"}
    head = ["model"] + [f"AP{t}" for _, t in COLS] + [f"CorLoc{t}" for _, t in COLS]
    ds = args.dataset
    print(f"\n### {titles[ds]}\n")
    print("| " + " | ".join(head) + " |")
    print("|---" * len(head) + "|")
    for name, d in runs:
        v = overall(Path(d), ds)
        if v is None:
            print(f"| {name} | (missing) |")
            continue
        print(f"| {name} | " + " | ".join(f"{x:.2f}" for x in v) + " |")


if __name__ == "__main__":
    main()
