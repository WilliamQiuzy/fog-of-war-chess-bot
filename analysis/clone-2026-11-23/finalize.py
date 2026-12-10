#!/usr/bin/env python3
"""Pick the clone by its validation number, copy it into place, and gather every reported number.

    CLONE_TEAM=kv finalize.py select   # runs/<team>-clone/ckpt-best.pt + selection.json (validation only)
    CLONE_TEAM=kv finalize.py merge    # runs/<team>-clone/metrics.json from the pieces the other scripts wrote

A run's checkpoints are compared on ``select`` in its validation rows: top-1 on the focus version's
decisions when the run was given ``--focus-version``, else top-1 on all validation decisions.
"""
from __future__ import annotations

import json
import shutil
import sys
from typing import Any

import torch

import gglib

PIECES = {"test": "eval-test.json", "validation": "eval-val.json", "ceiling": "ceiling.json",
          "determinism": "determinism.json", "base_insample": "base-insample.json", "live_check": "live-check.json",
          "versions": "versions.json", "archive_check": "archive-check.json", "extras": "extras.json"}
CURVE_KEYS = ("step", "minutes", "top1", "top3", "loss_policy", "select", "top1_focus", "top3_focus", "n_focus",
              "focus_version", "top1_focus_ply20plus", "top1_v27plus", "value_acc", "risk_recall", "belief_enemy_recall", "n")
TEAM_NAMES = {"gg": "Greek Gift", "kv": "Knight Vision"}


def runs() -> dict[str, dict[str, Any]]:
    """Every run's settings and validation curve, read from its metrics log (so a stopped run counts too)."""
    found = {}
    for path in sorted(gglib.RUNS.glob("*/metrics.jsonl")):
        folder = path.parent
        curve = [json.loads(line) for line in path.read_text().splitlines()]
        val = [{key: row[key] for key in CURVE_KEYS if key in row} for row in curve if row["split"] == "val"]
        best = max(val, key=lambda row: (row.get("select", row["top1"]), -row["loss_policy"]))
        settings = json.loads((folder / "config.json").read_text())["finetune"]
        saved = torch.load(folder / "ckpt-best.pt", map_location="cpu", weights_only=True)
        if saved["step"] != best["step"]:
            raise SystemExit(f"{folder.name}: saved checkpoint is step {saved['step']}, best validation row is step {best['step']}")
        last = max(row["step"] for row in curve)
        found[folder.name] = {
            "best_step": best["step"], "best_val_select": best.get("select", best["top1"]), "best_val_top1": best["top1"],
            "best_val_top3": best["top3"], "best_val_ce": best["loss_policy"], "steps_done": last,
            "steps_planned": settings["total_steps"], "finished": (folder / "result.json").exists(),
            "minutes": max(row["minutes"] for row in curve), "settings": settings, "val_curve": val,
        }
    return found


def select() -> None:
    found = runs()
    name = max(found, key=lambda run: (found[run]["best_val_select"], -found[run]["best_val_ce"]))
    shutil.copyfile(gglib.RUNS / name / "ckpt-best.pt", gglib.RUNS / "ckpt-best.pt")
    shutil.copyfile(gglib.RUNS / name / "config.json", gglib.RUNS / "config.json")
    choice = {"selected": name,
              "rule": "highest validation selection number over all evaluated checkpoints of all runs (ties: lower policy "
                      "loss); the selection number is validation top-1, on the focus version's decisions when a run has one",
              "candidates": {run: {key: result[key] for key in ("best_val_select", "best_val_top1", "best_val_ce", "best_step",
                                                                "steps_done", "steps_planned", "finished", "minutes")}
                             for run, result in found.items()}}
    (gglib.RUNS / "selection.json").write_text(json.dumps(choice, indent=1) + "\n")
    print(json.dumps(choice, indent=1))


def merge() -> None:
    team = TEAM_NAMES[gglib.TEAM]
    report: dict[str, Any] = {
        "question": f"Does a FogNet fine-tuned on {team}'s own decisions predict its held-out moves better than the base network?",
        "base_checkpoint": str(gglib.BASE_CHECKPOINT),
        "clone_checkpoint": str(gglib.RUNS / "ckpt-best.pt"),
        "split": {key: value for key, value in json.loads((gglib.DATA / "split.json").read_text()).items() if key != "games"},
        "split_counts": json.loads((gglib.DATA / "build-summary.json").read_text()),
        "selection": json.loads((gglib.RUNS / "selection.json").read_text()),
        "runs": runs(),
    }
    for key, name in PIECES.items():
        path = gglib.RUNS / name
        if path.exists():
            report[key] = json.loads(path.read_text())
    (gglib.RUNS / "metrics.json").write_text(json.dumps(report, indent=1) + "\n")
    print("wrote", gglib.RUNS / "metrics.json")


if __name__ == "__main__":
    {"select": select, "merge": merge}[sys.argv[1]]()
