#!/usr/bin/env python3
"""Generate matched CSBP-overlap traces for dual-end and contiguous placement.

Only the mapping of complete target blocks to ranks changes. Collective
payloads, compute scaling assumptions, network configuration and dependencies
are kept identical so the placement effect can be isolated.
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
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    required = (
        "ranks", "blocks", "sequence_tokens", "kv_projection_width",
        "bytes_per_element", "compute_us_per_million_attention_pairs",
        "backward_attention_multiplier",
    )
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")
    ranks = int(cfg["ranks"])
    blocks = int(cfg["blocks"])
    tokens = int(cfg["sequence_tokens"])
    if ranks < 2:
        raise ValueError("ranks must be at least 2")
    if blocks < ranks or blocks % ranks:
        raise ValueError("blocks must be divisible by ranks")
    if tokens <= 0 or tokens % blocks:
        raise ValueError("sequence_tokens must be divisible by blocks")
    if int(cfg["kv_projection_width"]) <= 0 or int(cfg["bytes_per_element"]) <= 0:
        raise ValueError("K/V width and element size must be positive")
    if float(cfg["compute_us_per_million_attention_pairs"]) <= 0:
        raise ValueError("compute scale must be positive")
    if float(cfg["backward_attention_multiplier"]) <= 0:
        raise ValueError("backward multiplier must be positive")
    for key in ("attention_merge_us", "backward_prepare_us", "finalize_us"):
        if int(cfg[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    return cfg


def make_assignment(blocks: int, ranks: int, placement: str) -> dict[str, list[int]]:
    per_rank = blocks // ranks
    result: dict[str, list[int]] = {str(rank): [] for rank in range(ranks)}

    if placement == "contiguous":
        for rank in range(ranks):
            first = rank * per_rank + 1
            result[str(rank)] = list(range(first, first + per_rank))
    elif placement == "dual_end":
        if blocks % (2 * ranks):
            raise ValueError("dual_end placement requires blocks divisible by 2*ranks")
        pairs_per_rank = blocks // (2 * ranks)
        for rank in range(ranks):
            for offset in range(pairs_per_rank):
                pair_index = rank * pairs_per_rank + offset
                result[str(rank)].extend([pair_index + 1, blocks - pair_index])
    else:
        raise ValueError(f"Unknown placement: {placement}")

    return result


def clean_attention_pairs(block: int, m: int) -> int:
    # Causal clean-query work for block b.
    return (block - 1) * m * m + (m * (m + 1)) // 2


def prefix_attention_pairs(block: int, m: int) -> int:
    # Corrupted queries in block b attending the clean prefix.
    return (block - 1) * m * m


def to_us(pair_count: int, cfg: dict[str, Any]) -> int:
    scale = float(cfg["compute_us_per_million_attention_pairs"])
    return max(1, math.ceil(pair_count * scale / MILLION))


def build_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    ranks = int(cfg["ranks"])
    blocks = int(cfg["blocks"])
    tokens = int(cfg["sequence_tokens"])
    m = tokens // blocks
    width = int(cfg["kv_projection_width"])
    elem_bytes = int(cfg["bytes_per_element"])

    clean_kv_total = 2 * tokens * width * elem_bytes
    clean_shard = clean_kv_total // ranks
    kv_bytes_per_token = 2 * width * elem_bytes

    placements: dict[str, Any] = {}
    for placement in ("dual_end", "contiguous"):
        assignment = make_assignment(blocks, ranks, placement)
        rank_stats: dict[str, Any] = {}
        for rank in range(ranks):
            owned = assignment[str(rank)]
            clean_pairs = sum(
                clean_attention_pairs(b, m) + prefix_attention_pairs(b, m)
                for b in owned
            )
            corrupted_pairs = len(owned) * m * m
            clean_us = to_us(clean_pairs, cfg)
            corrupted_us = to_us(corrupted_pairs, cfg)
            corrupted_tokens = len(owned) * m
            storage_bytes = clean_shard + corrupted_tokens * kv_bytes_per_token

            rank_stats[str(rank)] = {
                "owned_blocks": owned,
                "clean_context_attention_pairs": clean_pairs,
                "corrupted_local_attention_pairs": corrupted_pairs,
                "clean_context_forward_us": clean_us,
                "corrupted_forward_us": corrupted_us,
                "clean_context_backward_us": max(
                    1, math.ceil(clean_us * float(cfg["backward_attention_multiplier"]))
                ),
                "corrupted_backward_us": max(
                    1, math.ceil(corrupted_us * float(cfg["backward_attention_multiplier"]))
                ),
                "clean_kv_shard_bytes": clean_shard,
                "corrupted_kv_bytes": corrupted_tokens * kv_bytes_per_token,
                "kv_storage_proxy_bytes": storage_bytes,
            }

        clean_times = [rank_stats[str(r)]["clean_context_forward_us"] for r in range(ranks)]
        placements[placement] = {
            "block_assignment": assignment,
            "rank_statistics": rank_stats,
            "clean_compute_max_us": max(clean_times),
            "clean_compute_min_us": min(clean_times),
            "clean_compute_imbalance": max(clean_times) / min(clean_times),
            "kv_storage_per_rank_MiB": [
                round(rank_stats[str(r)]["kv_storage_proxy_bytes"] / MIB, 3)
                for r in range(ranks)
            ],
        }

    return {
        "model": "csbp_block_placement_comparison",
        "config": cfg,
        "collectives": {
            "forward": "ALL_GATHER",
            "backward": "REDUCE_SCATTER",
            "allgather_input_bytes_per_rank": clean_shard,
            "reduce_scatter_input_buffer_bytes_per_rank": clean_kv_total,
        },
        "placement_results": placements,
        "fixed_variables": [
            "same 16K sequence and 8 blocks",
            "same 4 ranks",
            "same CSBP-overlap dependency graph",
            "same clean K/V AllGather and gradient ReduceScatter sizes",
            "same Ring physical network and Ring collective algorithms",
            "same synthetic compute scaling and backward multiplier",
        ],
        "limitations": [
            "Compute durations are synthetic and derived from attention-pair counts.",
            "K/V memory is a proxy, not total GPU HBM use.",
            "This compares block-to-rank placement, not asymmetric physical GPU locations.",
            "No full training iteration, parameter-gradient synchronization or optimizer work is included.",
        ],
    }


def generate_traces(plan: dict[str, Any], out: Path) -> None:
    try:
        from extern.graph_frontend.chakra.schema.protobuf.et_def_pb2 import (
            ALL_GATHER, REDUCE_SCATTER, COMM_COLL_NODE, COMP_NODE,
            AttributeProto, GlobalMetadata, Node,
        )
        from extern.graph_frontend.chakra.src.third_party.utils.protolib import (
            encodeMessage as encode_message,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Chakra import failed. Run inside ASTRA-Sim from /app/astra-sim "
            "with PYTHONPATH=/app/astra-sim."
        ) from exc

    def node(node_id: int, name: str, node_type: int, deps: tuple[int, ...],
             duration_us: int | None = None, comm_type: int | None = None,
             comm_size: int | None = None) -> Any:
        n = Node()
        n.id = node_id
        n.name = name
        n.type = node_type
        n.ctrl_deps.extend(deps)
        n.attr.append(AttributeProto(name="is_cpu_op", bool_val=False))
        if duration_us is not None:
            n.duration_micros = int(duration_us)
        if comm_type is not None:
            n.attr.append(AttributeProto(name="comm_type", int64_val=comm_type))
            n.attr.append(AttributeProto(name="comm_size", int64_val=int(comm_size)))
        return n

    ranks = int(plan["config"]["ranks"])
    manifest: dict[str, Any] = {"placements": {}, "trace_count": 0}
    ag_size = int(plan["collectives"]["allgather_input_bytes_per_rank"])
    rs_size = int(plan["collectives"]["reduce_scatter_input_buffer_bytes_per_rank"])

    for placement in ("dual_end", "contiguous"):
        placement_dir = out / placement
        placement_dir.mkdir(parents=True, exist_ok=True)
        prefix = placement_dir / f"csbp_{placement}"
        pstats = plan["placement_results"][placement]["rank_statistics"]

        for rank in range(ranks):
            stats = pstats[str(rank)]
            name = f"csbp_{placement}"
            nodes = [
                node(1, f"{name}_allgather_r{rank}", COMM_COLL_NODE, (),
                     comm_type=ALL_GATHER, comm_size=ag_size),
                node(2, f"{name}_corrupted_forward_r{rank}", COMP_NODE, (),
                     duration_us=stats["corrupted_forward_us"]),
                node(3, f"{name}_clean_forward_r{rank}", COMP_NODE, (1,),
                     duration_us=stats["clean_context_forward_us"]),
                node(4, f"{name}_merge_r{rank}", COMP_NODE, (2, 3),
                     duration_us=int(plan["config"]["attention_merge_us"])),
                node(5, f"{name}_backward_prepare_r{rank}", COMP_NODE, (4,),
                     duration_us=int(plan["config"]["backward_prepare_us"])),
                node(6, f"{name}_clean_backward_r{rank}", COMP_NODE, (5,),
                     duration_us=stats["clean_context_backward_us"]),
                node(7, f"{name}_corrupted_backward_r{rank}", COMP_NODE, (5,),
                     duration_us=stats["corrupted_backward_us"]),
                node(8, f"{name}_reduce_scatter_r{rank}", COMM_COLL_NODE, (6,),
                     comm_type=REDUCE_SCATTER, comm_size=rs_size),
                node(9, f"{name}_finalize_r{rank}", COMP_NODE, (7, 8),
                     duration_us=int(plan["config"]["finalize_us"])),
            ]
            trace_path = Path(f"{prefix}.{rank}.et")
            with trace_path.open("wb") as trace:
                encode_message(trace, GlobalMetadata(version="0.0.4"))
                for n in nodes:
                    encode_message(trace, n)
            manifest["trace_count"] += 1

        manifest["placements"][placement] = {
            "workload_prefix": str(prefix),
            "ranks": ranks,
            "files": [f"{prefix}.{r}.et" for r in range(ranks)],
        }

    manifest_path = out / "trace_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Trace manifest: {manifest_path}")
    print(f"Trace files generated: {manifest['trace_count']} (4 per placement)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare CSBP dual-end vs contiguous block placement."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        plan = build_plan(cfg)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plan_path = args.output_dir / "placement_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(f"Placement plan: {plan_path}")
        for placement, result in plan["placement_results"].items():
            print(f"\n{placement.upper()} placement:")
            for rank, stats in result["rank_statistics"].items():
                print(
                    f"  Rank {rank}: blocks={stats['owned_blocks']}, "
                    f"clean_compute={stats['clean_context_forward_us']} us, "
                    f"corrupted_compute={stats['corrupted_forward_us']} us, "
                    f"K/V storage={stats['kv_storage_proxy_bytes'] / MIB:.2f} MiB"
                )
            print(
                f"  Clean compute imbalance: {result['clean_compute_imbalance']:.3f}x"
            )
        if args.plan_only:
            print("\nPlan-only mode: no Chakra ET traces generated.")
        else:
            generate_traces(plan, args.output_dir / "traces")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
