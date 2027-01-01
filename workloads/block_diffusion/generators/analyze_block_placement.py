#!/usr/bin/env python3
"""Compare block-to-rank placements for block-diffusion attention.

The work model follows the equal-block attention-pair formulas in Appendix B
of arXiv:2609.19242. Results are estimates for placement analysis; no Chakra
traces or GPU timing measurements are produced by this script.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


MIB = 1024 * 1024
MILLION = 1_000_000


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    required = (
        "ranks",
        "blocks",
        "sequence_tokens",
        "kv_projection_width",
        "bytes_per_element",
        "compute_us_per_million_attention_pairs",
        "backward_attention_multiplier",
    )
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(missing)}")

    ranks = int(cfg["ranks"])
    blocks = int(cfg["blocks"])
    tokens = int(cfg["sequence_tokens"])
    if ranks < 2:
        raise ValueError("ranks must be at least 2")
    if blocks < ranks or blocks % ranks:
        raise ValueError("blocks must be divisible by ranks for equal-count baselines")
    if tokens <= 0 or tokens % blocks:
        raise ValueError("sequence_tokens must be positive and divisible by blocks")
    if int(cfg["kv_projection_width"]) <= 0:
        raise ValueError("kv_projection_width must be positive")
    if int(cfg["bytes_per_element"]) <= 0:
        raise ValueError("bytes_per_element must be positive")
    if float(cfg["compute_us_per_million_attention_pairs"]) <= 0:
        raise ValueError("compute_us_per_million_attention_pairs must be positive")
    if float(cfg["backward_attention_multiplier"]) <= 0:
        raise ValueError("backward_attention_multiplier must be positive")
    if blocks % 2:
        raise ValueError("dual-end placements require an even number of blocks")
    if (blocks // 2) % ranks:
        raise ValueError("this study requires blocks/2 to be divisible by ranks")
    return cfg


def target_work(block: int, m: int) -> int:
    # Corrupted queries in block b attend to b*M visible keys.
    return block * m * m


def clean_work(block: int, m: int) -> int:
    # Clean queries attend to preceding clean blocks and causal positions
    # within their own block.
    return (block - 1) * m * m + (m * (m + 1)) // 2


def clean_prefix_work(block: int, m: int) -> int:
    # Corrupted queries in block b attend to (b-1)*M clean-prefix keys.
    return (block - 1) * m * m


def duration_us(pair_count: int, cfg: dict[str, Any]) -> int:
    """Estimate forward + backward attention compute from synthetic scaling."""
    if pair_count == 0:
        return 0
    scale = float(cfg["compute_us_per_million_attention_pairs"])
    backward_multiplier = float(cfg["backward_attention_multiplier"])
    forward_us = pair_count * scale / MILLION
    total_attention_us = forward_us * (1.0 + backward_multiplier)
    return max(1, math.ceil(total_attention_us))


def contiguous_assignment(blocks: int, ranks: int) -> dict[str, list[int]]:
    per_rank = blocks // ranks
    return {
        str(rank): list(range(rank * per_rank + 1, (rank + 1) * per_rank + 1))
        for rank in range(ranks)
    }


def round_robin_assignment(blocks: int, ranks: int) -> dict[str, list[int]]:
    return {
        str(rank): list(range(rank + 1, blocks + 1, ranks))
        for rank in range(ranks)
    }


def dual_end_assignment(blocks: int, ranks: int, interleaved: bool) -> dict[str, list[int]]:
    pair_count = blocks // 2
    pairs_per_rank = pair_count // ranks
    result: dict[str, list[int]] = {str(rank): [] for rank in range(ranks)}

    for rank in range(ranks):
        for offset in range(pairs_per_rank):
            if interleaved:
                pair_index = rank + offset * ranks
            else:
                pair_index = rank * pairs_per_rank + offset
            early = pair_index + 1
            late = blocks - pair_index
            result[str(rank)].extend([early, late])

    return {rank: sorted(owned) for rank, owned in result.items()}


def csbp_lpt_assignment(blocks: int, ranks: int, m: int) -> dict[str, list[int]]:
    """Largest-work-first placement for CSBP; tie-break by block count and rank."""
    result: dict[str, list[int]] = {str(rank): [] for rank in range(ranks)}
    ordered = sorted(
        range(1, blocks + 1),
        key=lambda b: target_work(b, m) + clean_work(b, m),
        reverse=True,
    )
    loads = [0] * ranks

    for block in ordered:
        rank = min(
            range(ranks),
            key=lambda r: (loads[r], len(result[str(r)]), r),
        )
        result[str(rank)].append(block)
        loads[rank] += target_work(block, m) + clean_work(block, m)

    return {rank: sorted(owned) for rank, owned in result.items()}


def bp_rank_metrics(
    owned: list[int],
    blocks: int,
    m: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    if not owned:
        return {
            "owned_blocks": [],
            "max_owned_block": 0,
            "clean_prefix_query_pairs": 0,
            "corrupted_queries_to_clean_prefix_pairs": 0,
            "local_corrupted_attention_pairs": 0,
            "total_attention_pairs": 0,
            "estimated_compute_us": 0,
            "kv_storage_bytes": 0,
            "kv_storage_mib": 0.0,
        }

    max_block = max(owned)
    clean_prefix_pairs = sum(clean_work(b, m) for b in range(1, max_block))
    target_prefix_pairs = sum(clean_prefix_work(b, m) for b in owned)
    local_corrupted_pairs = len(owned) * m * m
    total_pairs = clean_prefix_pairs + target_prefix_pairs + local_corrupted_pairs

    kv_bytes_per_token = (
        2 * int(cfg["kv_projection_width"]) * int(cfg["bytes_per_element"])
    )
    clean_prefix_tokens = (max_block - 1) * m
    local_corrupted_tokens = len(owned) * m
    kv_bytes = (clean_prefix_tokens + local_corrupted_tokens) * kv_bytes_per_token

    return {
        "owned_blocks": sorted(owned),
        "max_owned_block": max_block,
        "clean_prefix_query_pairs": clean_prefix_pairs,
        "corrupted_queries_to_clean_prefix_pairs": target_prefix_pairs,
        "local_corrupted_attention_pairs": local_corrupted_pairs,
        "total_attention_pairs": total_pairs,
        "estimated_compute_us": duration_us(total_pairs, cfg),
        "kv_storage_bytes": kv_bytes,
        "kv_storage_mib": round(kv_bytes / MIB, 3),
    }


def csbp_rank_metrics(
    owned: list[int],
    ranks: int,
    m: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    clean_query_pairs = sum(clean_work(b, m) for b in owned)
    target_prefix_pairs = sum(clean_prefix_work(b, m) for b in owned)
    local_corrupted_pairs = len(owned) * m * m
    total_pairs = clean_query_pairs + target_prefix_pairs + local_corrupted_pairs

    sequence_tokens = int(cfg["sequence_tokens"])
    kv_bytes_per_token = (
        2 * int(cfg["kv_projection_width"]) * int(cfg["bytes_per_element"])
    )
    clean_shard_tokens = sequence_tokens // ranks
    local_corrupted_tokens = len(owned) * m
    kv_bytes = (clean_shard_tokens + local_corrupted_tokens) * kv_bytes_per_token

    return {
        "owned_blocks": sorted(owned),
        "clean_query_pairs": clean_query_pairs,
        "corrupted_queries_to_clean_prefix_pairs": target_prefix_pairs,
        "local_corrupted_attention_pairs": local_corrupted_pairs,
        "total_attention_pairs": total_pairs,
        "estimated_compute_us": duration_us(total_pairs, cfg),
        "clean_shard_tokens": clean_shard_tokens,
        "kv_storage_bytes": kv_bytes,
        "kv_storage_mib": round(kv_bytes / MIB, 3),
    }


def greedy_bp_minimax_assignment(
    blocks: int,
    ranks: int,
    m: int,
    cfg: dict[str, Any],
) -> dict[str, list[int]]:
    """Assign expensive later blocks first, minimizing projected BP makespan.

    The deterministic greedy score is lexicographic:
    1. projected maximum per-rank attention work;
    2. projected maximum per-rank K/V storage;
    3. total replicated attention work.
    """
    result: dict[str, list[int]] = {str(rank): [] for rank in range(ranks)}
    ordered = sorted(range(1, blocks + 1), reverse=True)

    for block in ordered:
        best_rank: int | None = None
        best_score: tuple[int, int, int, int] | None = None

        for candidate_rank in range(ranks):
            trial = {rank: owned[:] for rank, owned in result.items()}
            trial[str(candidate_rank)].append(block)

            metrics = [
                bp_rank_metrics(trial[str(rank)], blocks, m, cfg)
                for rank in range(ranks)
            ]
            compute = [item["total_attention_pairs"] for item in metrics]
            memory = [item["kv_storage_bytes"] for item in metrics]
            score = (
                max(compute),
                max(memory),
                sum(compute),
                candidate_rank,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_rank = candidate_rank

        assert best_rank is not None
        result[str(best_rank)].append(block)

    return {rank: sorted(owned) for rank, owned in result.items()}


def summarize(
    assignment: dict[str, list[int]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    ranks = int(cfg["ranks"])
    m = int(cfg["sequence_tokens"]) // int(cfg["blocks"])
    bp = {
        rank: bp_rank_metrics(assignment[rank], int(cfg["blocks"]), m, cfg)
        for rank in assignment
    }
    csbp = {
        rank: csbp_rank_metrics(assignment[rank], ranks, m, cfg)
        for rank in assignment
    }

    def strategy_summary(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
        compute = [item["estimated_compute_us"] for item in metrics.values()]
        memory = [item["kv_storage_mib"] for item in metrics.values()]
        nonzero = [value for value in compute if value > 0]
        imbalance = (max(nonzero) / min(nonzero)) if nonzero else 0.0
        return {
            "estimated_makespan_compute_us": max(compute, default=0),
            "mean_rank_compute_us": round(sum(compute) / len(compute), 3),
            "compute_imbalance_ratio": round(imbalance, 3),
            "max_rank_kv_storage_mib": max(memory, default=0.0),
            "total_rank_kv_storage_mib": round(sum(memory), 3),
        }

    return {
        "assignment": assignment,
        "block_counts_per_rank": {
            rank: len(owned) for rank, owned in assignment.items()
        },
        "block_parallelism": {
            "per_rank": bp,
            "summary": strategy_summary(bp),
        },
        "context_sharded_block_parallelism": {
            "per_rank": csbp,
            "summary": strategy_summary(csbp),
        },
    }


def build_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    ranks = int(cfg["ranks"])
    blocks = int(cfg["blocks"])
    m = int(cfg["sequence_tokens"]) // blocks

    placements = {
        "contiguous": contiguous_assignment(blocks, ranks),
        "round_robin": round_robin_assignment(blocks, ranks),
        "dual_end_grouped": dual_end_assignment(blocks, ranks, interleaved=False),
        "dual_end_interleaved": dual_end_assignment(blocks, ranks, interleaved=True),
        "csbp_greedy_lpt": csbp_lpt_assignment(blocks, ranks, m),
        "bp_greedy_minimax": greedy_bp_minimax_assignment(blocks, ranks, m, cfg),
    }

    results = {
        name: summarize(assignment, cfg)
        for name, assignment in placements.items()
    }

    best_bp = min(
        results,
        key=lambda name: (
            results[name]["block_parallelism"]["summary"]["estimated_makespan_compute_us"],
            results[name]["block_parallelism"]["summary"]["max_rank_kv_storage_mib"],
            results[name]["block_parallelism"]["summary"]["total_rank_kv_storage_mib"],
        ),
    )
    best_csbp = min(
        results,
        key=lambda name: (
            results[name]["context_sharded_block_parallelism"]["summary"]["estimated_makespan_compute_us"],
            results[name]["context_sharded_block_parallelism"]["summary"]["compute_imbalance_ratio"],
            results[name]["context_sharded_block_parallelism"]["summary"]["total_rank_kv_storage_mib"],
        ),
    )

    clean_kv_total = (
        2 * int(cfg["sequence_tokens"])
        * int(cfg["kv_projection_width"])
        * int(cfg["bytes_per_element"])
    )
    return {
        "model": "block_diffusion_block_placement_analysis",
        "version": 1,
        "status": "placement estimate only; no ASTRA-Sim traces generated",
        "config": cfg,
        "derived": {
            "tokens_per_block": m,
            "clean_kv_total_mib": round(clean_kv_total / MIB, 3),
            "csbp_allgather_input_per_rank_mib": round(clean_kv_total / ranks / MIB, 3),
            "csbp_reduce_scatter_input_buffer_per_rank_mib": round(clean_kv_total / MIB, 3),
            "target_work_formula": "W_target(b) = b * M^2",
            "clean_work_formula": "W_clean(b) = (b-1) * M^2 + M*(M+1)/2",
        },
        "placements": results,
        "best_placement_by_modelled_objective": {
            "block_parallelism": best_bp,
            "context_sharded_block_parallelism": best_csbp,
        },
        "limitations": [
            "Compute time is a synthetic estimate from attention-pair counts, not measured GPU kernel time.",
            "K/V storage is a proxy and excludes Q, hidden activations, residuals, workspaces, optimizer state and allocator overhead.",
            "BP clean-prefix K/V and clean-query work are replicated through the highest block assigned to each rank.",
            "CSBP assumes the clean query/context shard follows the same block-to-rank ownership used in this placement candidate.",
            "This analysis does not model physical network routes or rank-to-device link heterogeneity.",
            "The next ASTRA-Sim step is to generate and simulate matched traces for selected placements.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyse candidate block-to-rank placements for BDLM attention."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        plan = build_plan(cfg)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / "placement_analysis.json"
        output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

        print(f"Placement analysis: {output}")
        print(f"Ranks: {cfg['ranks']} | Blocks: {cfg['blocks']} | Tokens/block: "
              f"{cfg['sequence_tokens'] // cfg['blocks']}")
        print("\nPLACEMENT SUMMARY")
        print(
            f"{'Placement':<24} {'BP max us':>10} {'BP max MiB':>11} "
            f"{'CSBP max us':>12} {'CSBP imbalance':>15}"
        )
        print("-" * 78)
        for name, result in plan["placements"].items():
            bp = result["block_parallelism"]["summary"]
            csbp = result["context_sharded_block_parallelism"]["summary"]
            print(
                f"{name:<24} {bp['estimated_makespan_compute_us']:>10} "
                f"{bp['max_rank_kv_storage_mib']:>11.2f} "
                f"{csbp['estimated_makespan_compute_us']:>12} "
                f"{csbp['compute_imbalance_ratio']:>15.3f}"
            )

        print("\nSELECTED CANDIDATES")
        print("BP:", plan["best_placement_by_modelled_objective"]["block_parallelism"])
        print("CSBP:", plan["best_placement_by_modelled_objective"]["context_sharded_block_parallelism"])
        print("\nSynthetic estimates only. No ASTRA-Sim traces were generated.")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
