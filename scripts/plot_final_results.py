#!/usr/bin/env python3
"""Generate separate summary plots from results/curated_results.csv.

Requires matplotlib. Each figure compares only matched variants within one
experiment family. Do not combine cycle values across different trace models.
"""

from __future__ import annotations

import csv
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "curated_results.csv"
OUT = ROOT / "results" / "figures"


def read_rows():
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["sequence_tokens"] = int(row["sequence_tokens"])
        row["ranks"] = int(row["ranks"])
        row["makespan_cycles"] = int(row["makespan_cycles"])
    return rows


def finish(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_three_way(rows):
    selected = [r for r in rows if r["experiment_id"] in {"three_way_8k", "three_way_16k"}]
    labels = ["CP serialized", "CP overlap", "BP", "CSBP serialized", "CSBP overlap"]
    keys = [
        ("CP", "serialized"), ("CP", "overlap"), ("BP", "BP baseline"),
        ("CSBP", "serialized"), ("CSBP", "overlap")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, seq in zip(axes, (8192, 16384)):
        group = [r for r in selected if r["sequence_tokens"] == seq]
        values = []
        for family, schedule in keys:
            if family == "CP":
                row = next(r for r in group if r["notes"] == f"CP {schedule}")
            elif family == "BP":
                row = next(r for r in group if r["placement"] == "dual_end" and r["schedule"] == "BP baseline")
            else:
                row = next(r for r in group if r["schedule"] == schedule and r["notes"] == f"CSBP {schedule}")
            values.append(row["makespan_cycles"])
        ax.bar(labels, values)
        ax.set_title(f"{seq // 1024}K sequence")
        ax.set_ylabel("ASTRA-Sim cycles (makespan)")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
    finish(fig, "three_way_8k_16k.png")


def plot_collective_scaling(rows):
    selected = [r for r in rows if r["experiment_id"] == "collective_scaling_16k_16block"]
    variants = [
        ("Ring", "Ring", "Ring + Ring"),
        ("Halving-Doubling", "Ring", "HD AllGather + Ring ReduceScatter"),
        ("Ring", "Halving-Doubling", "Ring AllGather + HD ReduceScatter"),
        ("Halving-Doubling", "Halving-Doubling", "HD + HD")
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = list(range(len(variants)))
    width = 0.36
    for offset, ranks in enumerate((4, 8)):
        values=[]
        for ag, rs, _label in variants:
            row=next(r for r in selected if r["ranks"]==ranks and r["allgather"]==ag and r["reduce_scatter"]==rs)
            values.append(row["makespan_cycles"])
        ax.bar([p + (offset - 0.5) * width for p in positions], values, width, label=f"{ranks} ranks")
    ax.set_xticks(positions, [v[2] for v in variants], rotation=20, ha="right")
    ax.set_ylabel("ASTRA-Sim cycles (makespan)")
    ax.set_title("Collective algorithm scaling: 16K sequence, 16 blocks")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    finish(fig, "collective_rank_scaling_4_vs_8.png")


def plot_topology(rows):
    selected=[r for r in rows if r["experiment_id"]=="topology_16k_4rank"]
    order=["Ring","FullyConnected","Switch"]
    values=[next(r["makespan_cycles"] for r in selected if r["topology"]==name) for name in order]
    fig,ax=plt.subplots(figsize=(7,5))
    ax.bar(order,values)
    ax.set_ylabel("ASTRA-Sim cycles (makespan)")
    ax.set_title("Physical topology sensitivity: 16K CSBP")
    ax.grid(axis="y",alpha=0.25)
    finish(fig,"topology_sensitivity.png")


def plot_p2p_schedule(rows):
    selected=[r for r in rows if r["experiment_id"]=="p2p_scheduling_16k_16block"]
    labels=["Grouped serialized","Grouped overlap","Interleaved serialized","Interleaved overlap"]
    keys=[("dual_end_grouped","serialized"),("dual_end_grouped","overlap"),
          ("dual_end_interleaved","serialized"),("dual_end_interleaved","overlap")]
    values=[]
    for placement,schedule in keys:
        row=next(r for r in selected if r["placement"]==placement and r["schedule"]==schedule)
        values.append(row["makespan_cycles"])
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(labels,values)
    ax.set_ylabel("ASTRA-Sim cycles (makespan)")
    ax.set_title("Point-to-point placement and scheduling comparison")
    ax.tick_params(axis="x",rotation=18)
    ax.grid(axis="y",alpha=0.25)
    finish(fig,"p2p_placement_scheduling.png")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read_rows()
    plot_three_way(rows)
    plot_collective_scaling(rows)
    plot_topology(rows)
    plot_p2p_schedule(rows)
    print(f"Generated 4 figures in {OUT}")


if __name__ == "__main__":
    main()
