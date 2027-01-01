#!/usr/bin/env python3
"""Search communication-aware mappings of complementary block pairs to Ring ranks.

This is a placement planner, not an ASTRA-Sim simulator. It:
- keeps the paper's complementary early/late block pairs together;
- enumerates balanced assignments of those pairs to physical Ring ranks;
- estimates clean K/V transfers required by later target blocks;
- accounts for forward K/V and reverse aggregated K/V-gradient traffic;
- scores compute, rank communication service, and directional Ring-link load.

The block-level traffic model assumes each destination rank transfers each
distinct clean K/V block once and caches it for its assigned later target blocks.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any


MIB = 1024 * 1024


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    required = (
        "ranks",
        "blocks",
        "sequence_tokens",
        "kv_projection_width",
        "bytes_per_element",
        "bandwidth_gbps",
        "latency_ns",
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
    if blocks < 2 * ranks or blocks % (2 * ranks):
        raise ValueError("blocks must be divisible by 2*ranks for balanced pair placement")
    if tokens <= 0 or tokens % blocks:
        raise ValueError("sequence_tokens must be positive and divisible by blocks")
    if int(cfg["kv_projection_width"]) <= 0 or int(cfg["bytes_per_element"]) <= 0:
        raise ValueError("K/V width and element size must be positive")
    if float(cfg["bandwidth_gbps"]) <= 0 or float(cfg["latency_ns"]) < 0:
        raise ValueError("bandwidth must be positive and latency non-negative")
    if float(cfg["compute_us_per_million_attention_pairs"]) <= 0:
        raise ValueError("compute scaling must be positive")
    if float(cfg["backward_attention_multiplier"]) <= 0:
        raise ValueError("backward multiplier must be positive")
    if cfg.get("topology", "bidirectional_ring") != "bidirectional_ring":
        raise ValueError("This first planner version supports bidirectional_ring only")
    return cfg


def target_work(block: int, block_tokens: int) -> int:
    return block * block_tokens * block_tokens


def clean_work(block: int, block_tokens: int) -> int:
    m = block_tokens
    return (block - 1) * m * m + (m * (m + 1)) // 2


def ring_route(src: int, dst: int, ranks: int) -> list[tuple[int, int]]:
    """Return deterministic shortest directed edges; ties use clockwise."""
    clockwise_hops = (dst - src) % ranks
    counter_hops = (src - dst) % ranks
    if clockwise_hops <= counter_hops:
        route = []
        current = src
        for _ in range(clockwise_hops):
            nxt = (current + 1) % ranks
            route.append((current, nxt))
            current = nxt
        return route

    route = []
    current = src
    for _ in range(counter_hops):
        nxt = (current - 1) % ranks
        route.append((current, nxt))
        current = nxt
    return route


def route_cost_us(byte_count: int, hops: int, cfg: dict[str, Any]) -> float:
    latency_us = float(cfg["latency_ns"]) / 1000.0
    bandwidth_gbps = float(cfg["bandwidth_gbps"])
    transfer_us = byte_count / (bandwidth_gbps * 1000.0)
    return hops * latency_us + hops * transfer_us


def assignment_from_pair_groups(
    pair_groups: list[list[int]], blocks: int
) -> dict[str, list[int]]:
    assignment: dict[str, list[int]] = {}
    for rank, pair_ids in enumerate(pair_groups):
        owned: list[int] = []
        for pair_id in pair_ids:
            early = pair_id + 1
            late = blocks - pair_id
            owned.extend((early, late))
        assignment[str(rank)] = sorted(owned)
    return assignment


def pair_groups_from_assignment(
    assignment: dict[str, list[int]], blocks: int
) -> list[list[int]]:
    owner: dict[int, int] = {}
    for rank_text, owned in assignment.items():
        for block in owned:
            owner[int(block)] = int(rank_text)

    groups: list[list[int]] = [[] for _ in range(len(assignment))]
    for pair_id in range(blocks // 2):
        early = pair_id + 1
        late = blocks - pair_id
        if owner[early] != owner[late]:
            raise ValueError("Placement must keep complementary early/late blocks together")
        groups[owner[early]].append(pair_id)
    return groups


def enumerate_pair_groups(
    pair_count: int, ranks: int, pairs_per_rank: int
):
    """Enumerate all labelled balanced allocations of pair IDs to ranks."""
    def recurse(remaining: list[int], groups: list[list[int]]):
        if len(groups) == ranks - 1:
            if len(remaining) == pairs_per_rank:
                yield groups + [remaining]
            return

        for chosen in itertools.combinations(remaining, pairs_per_rank):
            chosen_set = set(chosen)
            rest = [item for item in remaining if item not in chosen_set]
            yield from recurse(rest, groups + [list(chosen)])

    yield from recurse(list(range(pair_count)), [])


def evaluate_assignment(
    assignment: dict[str, list[int]], cfg: dict[str, Any]
) -> dict[str, Any]:
    ranks = int(cfg["ranks"])
    blocks = int(cfg["blocks"])
    block_tokens = int(cfg["sequence_tokens"]) // blocks
    block_kv_bytes = (
        2 * block_tokens * int(cfg["kv_projection_width"])
        * int(cfg["bytes_per_element"])
    )
    kv_bytes_per_token = (
        2 * int(cfg["kv_projection_width"]) * int(cfg["bytes_per_element"])
    )

    # Compute estimate per rank: each block contributes target and clean attention.
    compute_pairs: dict[str, int] = {}
    compute_us: dict[str, int] = {}
    kv_storage: dict[str, int] = {}
    owner: dict[int, int] = {}

    for rank_text, owned in assignment.items():
        rank = int(rank_text)
        for block in owned:
            owner[block] = rank

        pair_count = sum(
            target_work(block, block_tokens) + clean_work(block, block_tokens)
            for block in owned
        )
        compute_pairs[rank_text] = pair_count
        scale = float(cfg["compute_us_per_million_attention_pairs"])
        backward = float(cfg["backward_attention_multiplier"])
        compute_us[rank_text] = math.ceil(pair_count * scale * (1.0 + backward) / 1_000_000)

        # K/V proxy: the rank stores clean K/V for its owned blocks and local
        # corrupted K/V for the same target blocks.
        local_tokens = len(owned) * block_tokens * 2
        kv_storage[rank_text] = local_tokens * kv_bytes_per_token

    # For each source/destination pair, transfer each distinct clean block
    # needed by any target block on the destination rank only once.
    forward_flows: list[dict[str, Any]] = []
    for dst in range(ranks):
        target_blocks = assignment[str(dst)]
        for src in range(ranks):
            if src == dst:
                continue
            needed_clean_blocks = sorted(
                clean_block
                for clean_block in assignment[str(src)]
                if any(clean_block < target_block for target_block in target_blocks)
            )
            if needed_clean_blocks:
                forward_flows.append({
                    "src": src,
                    "dst": dst,
                    "clean_blocks": needed_clean_blocks,
                    "bytes": len(needed_clean_blocks) * block_kv_bytes,
                })

    # Reverse traffic aggregates K/V gradients from each consumer rank to
    # the clean-K/V owner. Same payload size as the corresponding forward flow.
    backward_flows = [
        {
            "src": flow["dst"],
            "dst": flow["src"],
            "clean_blocks": flow["clean_blocks"],
            "bytes": flow["bytes"],
        }
        for flow in forward_flows
    ]

    edge_bytes: dict[str, int] = {}
    rank_comm_us = {str(rank): 0.0 for rank in range(ranks)}
    flow_records: list[dict[str, Any]] = []
    total_bytes = 0
    total_byte_hops = 0

    for phase, flows in (
        ("forward_clean_kv", forward_flows),
        ("backward_clean_kv_gradient", backward_flows),
    ):
        for flow in flows:
            src = int(flow["src"])
            dst = int(flow["dst"])
            byte_count = int(flow["bytes"])
            route = ring_route(src, dst, ranks)
            hops = len(route)
            flow_us = route_cost_us(byte_count, hops, cfg)

            for edge_src, edge_dst in route:
                edge_key = f"{edge_src}->{edge_dst}"
                edge_bytes[edge_key] = edge_bytes.get(edge_key, 0) + byte_count

            rank_comm_us[str(src)] += flow_us
            rank_comm_us[str(dst)] += flow_us
            total_bytes += byte_count
            total_byte_hops += byte_count * hops

            flow_records.append({
                "phase": phase,
                "src": src,
                "dst": dst,
                "clean_blocks": flow["clean_blocks"],
                "bytes": byte_count,
                "hops": hops,
                "estimated_route_service_us": round(flow_us, 6),
            })

    rank_total_us = {
        rank: compute_us[rank] + rank_comm_us[rank]
        for rank in compute_us
    }
    max_rank = max(rank_total_us, key=rank_total_us.get)
    max_link_key = max(edge_bytes, key=edge_bytes.get) if edge_bytes else None

    return {
        "assignment": assignment,
        "pair_groups": pair_groups_from_assignment(assignment, blocks),
        "per_rank": {
            rank: {
                "blocks": assignment[rank],
                "attention_pairs": compute_pairs[rank],
                "estimated_compute_us": compute_us[rank],
                "estimated_communication_service_us": round(rank_comm_us[rank], 6),
                "estimated_compute_plus_communication_us": round(rank_total_us[rank], 6),
                "kv_storage_bytes": kv_storage[rank],
                "kv_storage_mib": round(kv_storage[rank] / MIB, 3),
            }
            for rank in assignment
        },
        "communication": {
            "forward_flows": forward_flows,
            "backward_flows": backward_flows,
            "all_flows": flow_records,
            "total_bytes_both_directions": total_bytes,
            "total_byte_hops": total_byte_hops,
            "directional_ring_link_bytes": edge_bytes,
            "max_directional_link_bytes": max(edge_bytes.values(), default=0),
            "max_directional_link": max_link_key,
        },
        "summary": {
            "estimated_makespan_us": round(max(rank_total_us.values()), 6),
            "max_rank_compute_us": max(compute_us.values()),
            "max_rank_communication_service_us": round(max(rank_comm_us.values()), 6),
            "max_rank_kv_storage_mib": round(max(kv_storage.values()) / MIB, 3),
            "max_directional_link_bytes": max(edge_bytes.values(), default=0),
            "total_bytes_both_directions": total_bytes,
            "total_byte_hops": total_byte_hops,
            "slowest_rank": int(max_rank),
        },
    }


def grouped_baseline(blocks: int, ranks: int) -> dict[str, list[int]]:
    pairs_per_rank = (blocks // 2) // ranks
    groups = [
        list(range(rank * pairs_per_rank, (rank + 1) * pairs_per_rank))
        for rank in range(ranks)
    ]
    return assignment_from_pair_groups(groups, blocks)


def interleaved_baseline(blocks: int, ranks: int) -> dict[str, list[int]]:
    pairs_per_rank = (blocks // 2) // ranks
    groups = [
        [rank + offset * ranks for offset in range(pairs_per_rank)]
        for rank in range(ranks)
    ]
    return assignment_from_pair_groups(groups, blocks)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search a communication-aware placement of complementary block pairs."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        ranks = int(cfg["ranks"])
        blocks = int(cfg["blocks"])
        pair_count = blocks // 2
        pairs_per_rank = pair_count // ranks

        baseline = grouped_baseline(blocks, ranks)
        interleaved = interleaved_baseline(blocks, ranks)
        baseline_eval = evaluate_assignment(baseline, cfg)
        interleaved_eval = evaluate_assignment(interleaved, cfg)

        best: dict[str, Any] | None = None
        best_groups: list[list[int]] | None = None
        candidates = 0

        for groups in enumerate_pair_groups(pair_count, ranks, pairs_per_rank):
            assignment = assignment_from_pair_groups(groups, blocks)
            evaluated = evaluate_assignment(assignment, cfg)
            candidates += 1

            # Primary objective: minimize conservative max-rank compute +
            # communication service estimate. Tie-break on peak directional
            # link load, total byte-hops, then canonical pair grouping.
            score = (
                evaluated["summary"]["estimated_makespan_us"],
                evaluated["summary"]["max_directional_link_bytes"],
                evaluated["summary"]["total_byte_hops"],
                tuple(tuple(group) for group in groups),
            )
            if best is None or score < best["score"]:
                best = {"score": score, "evaluation": evaluated}
                best_groups = groups

        assert best is not None and best_groups is not None
        optimized = best["evaluation"]

        output = {
            "model": "block_diffusion_communication_aware_pair_placement",
            "version": 1,
            "config": cfg,
            "candidate_count": candidates,
            "placement_unit": "complementary pair (b, B+1-b)",
            "communication_model": (
                "Each destination rank transfers each distinct prior clean K/V block "
                "once from its owner and caches it for later target blocks. Reverse "
                "clean K/V gradients are aggregated once per source/destination pair."
            ),
            "objective": [
                "minimum maximum-rank compute + communication service estimate",
                "minimum peak directional Ring-link bytes",
                "minimum total byte-hops",
                "deterministic pair-group tie-break",
            ],
            "placements": {
                "dual_end_grouped": baseline_eval,
                "dual_end_interleaved": interleaved_eval,
                "communication_aware": optimized,
            },
            "selected_pair_groups": best_groups,
            "selected_rank_assignment": optimized["assignment"],
            "limitations": [
                "This is a placement-analysis model, not an ASTRA-Sim result.",
                "Compute durations are synthetic estimates from attention-pair counts.",
                "K/V storage is a proxy and excludes other activations and workspaces.",
                "The communication model assumes one clean K/V transfer per destination rank and clean block, with destination caching.",
                "The model assumes reverse gradients are aggregated once per source/destination pair.",
                "Ring routes use a deterministic shortest-hop path with clockwise tie-breaking.",
                "ASTRA-Sim point-to-point Chakra traces are required to validate the estimated benefit.",
                "This is one attention-layer subgraph, not a complete training iteration.",
            ],
        }

        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / "communication_aware_placement.json"
        output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

        print(f"Communication-aware placement analysis: {output_path}")
        print(f"Ranks: {ranks} | Blocks: {blocks} | Tokens/block: {int(cfg['sequence_tokens']) // blocks}")
        print(f"Candidate assignments evaluated: {candidates}")
        print("\nSUMMARY (synthetic estimates)")
        print(
            f"{'Placement':<26} {'Max rank us':>12} {'Max link MiB':>13} "
            f"{'Total traffic MiB':>18} {'Byte-hops MiB':>15}"
        )
        print("-" * 90)

        for name in ("dual_end_grouped", "dual_end_interleaved", "communication_aware"):
            summary = output["placements"][name]["summary"]
            max_link_mib = summary["max_directional_link_bytes"] / MIB
            total_mib = summary["total_bytes_both_directions"] / MIB
            byte_hops_mib = summary["total_byte_hops"] / MIB
            print(
                f"{name:<26} {summary['estimated_makespan_us']:>12.3f} "
                f"{max_link_mib:>13.2f} {total_mib:>18.2f} "
                f"{byte_hops_mib:>15.2f}"
            )

        print("\nSELECTED COMMUNICATION-AWARE ASSIGNMENT")
        for rank, owned in optimized["assignment"].items():
            stats = optimized["per_rank"][rank]
            print(
                f"GPU {rank}: blocks {owned} | "
                f"compute {stats['estimated_compute_us']} us | "
                f"communication {stats['estimated_communication_service_us']:.3f} us | "
                f"K/V {stats['kv_storage_mib']:.2f} MiB"
            )
        print("\nNo ASTRA-Sim trace was generated. Validate this candidate with point-to-point traces next.")
        return 0

    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
