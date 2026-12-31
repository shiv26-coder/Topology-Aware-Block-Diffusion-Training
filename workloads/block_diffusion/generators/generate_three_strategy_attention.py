#!/usr/bin/env python3
"""Generate matched CP, BP, and CSBP attention-workload traces.

Work counts use the equal-block attention-pair formulas in Appendix B of
arXiv:2609.19242. Compute durations are scaled synthetic assumptions.
The model covers one attention layer's forward/backward subgraph only.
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
    width = int(cfg["kv_projection_width"])
    elem_bytes = int(cfg["bytes_per_element"])

    if ranks < 2:
        raise ValueError("ranks must be at least 2")
    if blocks < 2 * ranks or blocks % (2 * ranks) != 0:
        raise ValueError("For this first comparison, blocks must be divisible by 2*ranks")
    if tokens <= 0 or tokens % blocks != 0:
        raise ValueError("sequence_tokens must be positive and divisible by blocks")
    if width <= 0 or elem_bytes <= 0:
        raise ValueError("K/V projection width and element size must be positive")
    if float(cfg["compute_us_per_million_attention_pairs"]) <= 0:
        raise ValueError("compute_us_per_million_attention_pairs must be positive")
    if float(cfg["backward_attention_multiplier"]) <= 0:
        raise ValueError("backward_attention_multiplier must be positive")

    for key in ("attention_merge_us", "backward_prepare_us", "finalize_us"):
        if int(cfg.get(key, 1)) <= 0:
            raise ValueError(f"{key} must be positive")

    return cfg


def dual_end_assignment(blocks: int, ranks: int) -> dict[str, list[int]]:
    """Assign early/late block pairs to ranks, using one-based block IDs."""
    pairs_per_rank = blocks // (2 * ranks)
    result: dict[str, list[int]] = {}
    for rank in range(ranks):
        owned: list[int] = []
        for offset in range(pairs_per_rank):
            pair_index = rank * pairs_per_rank + offset
            owned.extend([pair_index + 1, blocks - pair_index])
        result[str(rank)] = owned
    return result


def target_work(block: int, block_tokens: int) -> int:
    # M corrupted queries attend to (b-1)M clean keys and M local keys.
    return block * block_tokens * block_tokens


def clean_work(block: int, block_tokens: int) -> int:
    # M clean queries attend to prior clean blocks and causal positions in-block.
    m = block_tokens
    return (block - 1) * m * m + (m * (m + 1)) // 2


def prefix_work(block: int, block_tokens: int) -> int:
    # Corrupted queries in block b attending only to the clean prefix.
    return (block - 1) * block_tokens * block_tokens


def duration_us(pair_count: int, cfg: dict[str, Any]) -> int:
    scale = float(cfg["compute_us_per_million_attention_pairs"])
    return max(1, math.ceil(pair_count * scale / MILLION))


def build_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    ranks = int(cfg["ranks"])
    blocks = int(cfg["blocks"])
    sequence_tokens = int(cfg["sequence_tokens"])
    block_tokens = sequence_tokens // blocks
    width = int(cfg["kv_projection_width"])
    elem_bytes = int(cfg["bytes_per_element"])
    assignment = dual_end_assignment(blocks, ranks)

    clean_kv_total = 2 * sequence_tokens * width * elem_bytes
    combined_kv_total = 2 * (2 * sequence_tokens) * width * elem_bytes
    kv_bytes_per_token = 2 * width * elem_bytes

    rank_stats: dict[str, dict[str, Any]] = {}
    for rank in range(ranks):
        owned = assignment[str(rank)]
        max_block = max(owned)

        # CP and CSBP distribute clean-query work across the same early/late
        # pairs. BP must generate the full clean prefix through its latest block,
        # which duplicates clean work across ranks.
        cp_csbp_clean_query_pairs = sum(
            clean_work(block, block_tokens) for block in owned
        )
        bp_clean_query_pairs = sum(
            clean_work(block, block_tokens) for block in range(1, max_block)
        )

        target_prefix_pairs = sum(
            prefix_work(block, block_tokens) for block in owned
        )
        local_corrupt_pairs = len(owned) * block_tokens * block_tokens

        rank_stats[str(rank)] = {
            "owned_target_blocks": owned,
            "max_owned_target_block": max_block,
            "cp_clean_query_pairs": cp_csbp_clean_query_pairs,
            "csbp_clean_query_pairs": cp_csbp_clean_query_pairs,
            "bp_replicated_clean_query_pairs": bp_clean_query_pairs,
            "corrupted_queries_to_clean_prefix_pairs": target_prefix_pairs,
            "local_corrupted_queries_to_local_keys_pairs": local_corrupt_pairs,
            "cp_csbp_clean_context_pairs": cp_csbp_clean_query_pairs + target_prefix_pairs,
            "bp_clean_context_pairs": bp_clean_query_pairs + target_prefix_pairs,
            "local_corrupted_attention_pairs": local_corrupt_pairs,
            "cp_clean_kv_tokens": sequence_tokens // ranks,
            "cp_corrupted_kv_tokens": sequence_tokens // ranks,
            "csbp_clean_kv_tokens": sequence_tokens // ranks,
            "csbp_corrupted_kv_tokens": len(owned) * block_tokens,
            "bp_clean_prefix_tokens": (max_block - 1) * block_tokens,
            "bp_corrupted_kv_tokens": len(owned) * block_tokens,
        }

        stats = rank_stats[str(rank)]
        for key, pair_key in (
            ("cp_csbp_clean_context_forward_us", "cp_csbp_clean_context_pairs"),
            ("bp_clean_context_forward_us", "bp_clean_context_pairs"),
            ("local_corrupted_forward_us", "local_corrupted_attention_pairs"),
        ):
            stats[key] = duration_us(stats[pair_key], cfg)

        stats["cp_kv_storage_bytes"] = (
            stats["cp_clean_kv_tokens"] + stats["cp_corrupted_kv_tokens"]
        ) * kv_bytes_per_token
        stats["csbp_kv_storage_bytes"] = (
            stats["csbp_clean_kv_tokens"] + stats["csbp_corrupted_kv_tokens"]
        ) * kv_bytes_per_token
        stats["bp_kv_storage_bytes"] = (
            stats["bp_clean_prefix_tokens"] + stats["bp_corrupted_kv_tokens"]
        ) * kv_bytes_per_token

    all_target_pairs = sum(
        target_work(block, block_tokens) for block in range(1, blocks + 1)
    )
    all_clean_pairs = sum(
        clean_work(block, block_tokens) for block in range(1, blocks + 1)
    )
    bp_replicated_clean_pairs = sum(
        int(rank_stats[str(rank)]["bp_replicated_clean_query_pairs"])
        for rank in range(ranks)
    )

    variants: dict[str, Any] = {
        "context_parallelism": {},
        "block_parallelism": {},
        "context_sharded_block_parallelism": {},
    }

    for strategy in ("context_parallelism", "context_sharded_block_parallelism"):
        if strategy == "context_parallelism":
            ag_bytes = combined_kv_total // ranks
            rs_bytes = combined_kv_total
        else:
            ag_bytes = clean_kv_total // ranks
            rs_bytes = clean_kv_total

        variants[strategy] = {
            "allgather_input_bytes_per_rank": ag_bytes,
            "reduce_scatter_input_buffer_bytes_per_rank": rs_bytes,
            "attention_collective_forward": "ALL_GATHER",
            "attention_collective_backward": "REDUCE_SCATTER",
            "schedules": ["serialized", "overlap"],
        }

    variants["block_parallelism"] = {
        "attention_collective_forward": None,
        "attention_collective_backward": None,
        "schedules": ["baseline"],
        "note": "No cross-rank attention K/V collective; clean-prefix computation is replicated.",
    }

    return {
        "model": "block_diffusion_three_strategy_attention",
        "version": 1,
        "status": "single-attention-layer model with synthetic compute scaling",
        "config": cfg,
        "block_assignment": assignment,
        "attention_pair_accounting": {
            "tokens_per_block": block_tokens,
            "target_work_formula": "W_target(b) = b * M^2",
            "clean_work_formula": "W_clean(b) = (b-1) * M^2 + M*(M+1)/2",
            "all_target_attention_pairs": all_target_pairs,
            "one_copy_of_all_clean_attention_pairs": all_clean_pairs,
            "bp_replicated_clean_query_pairs_across_ranks": bp_replicated_clean_pairs,
            "bp_clean_query_replication_factor": bp_replicated_clean_pairs / all_clean_pairs,
        },
        "kv_storage_accounting": {
            "kv_bytes_per_token": kv_bytes_per_token,
            "cp_clean_kv_total_bytes": clean_kv_total,
            "cp_combined_clean_corrupted_kv_total_bytes": combined_kv_total,
            "csbp_clean_kv_total_bytes": clean_kv_total,
            "notes": "K/V-only proxy. Excludes Q, hidden activations, residuals, attention workspaces, optimizer state and allocator overhead."
        },
        "rank_statistics": rank_stats,
        "variants": variants,
        "limitations": [
            "Compute durations are synthetic and derived from valid attention-pair counts using the configured scale.",
            "Backward work is approximated by a configurable multiplier; it is not a measured kernel model.",
            "BP clean-prefix computation is replicated through the largest target block assigned to each rank.",
            "CP query-work placement uses the same balanced early/late block-pair accounting as a simplified load-balanced approximation.",
            "K/V memory is a proxy, not total GPU HBM usage.",
            "No parameter-gradient synchronization, MLP, output head, loss-kernel, optimizer or data-parallel work is included.",
            "This is a single attention-layer subgraph, not a complete training iteration.",
        ],
    }


def create_node(node_cls: Any, attr_cls: Any, node_id: int, name: str,
                node_type: int, deps: tuple[int, ...],
                duration: int | None = None,
                comm_type: int | None = None,
                comm_size: int | None = None) -> Any:
    node = node_cls()
    node.id = node_id
    node.name = name
    node.type = node_type
    node.ctrl_deps.extend(deps)
    node.attr.append(attr_cls(name="is_cpu_op", bool_val=False))
    if duration is not None:
        node.duration_micros = int(duration)
    if comm_type is not None:
        node.attr.append(attr_cls(name="comm_type", int64_val=comm_type))
        node.attr.append(attr_cls(name="comm_size", int64_val=int(comm_size)))
    return node


def make_strategy_nodes(strategy: str, schedule: str, rank: int,
                         stats: dict[str, Any], variant: dict[str, Any],
                         cfg: dict[str, Any], chakra: dict[str, Any]) -> list[Any]:
    Node = chakra["Node"]
    Attr = chakra["AttributeProto"]
    COMP = chakra["COMP_NODE"]
    COMM = chakra["COMM_COLL_NODE"]
    AG = chakra["ALL_GATHER"]
    RS = chakra["REDUCE_SCATTER"]

    merge_us = int(cfg["attention_merge_us"])
    prep_us = int(cfg["backward_prepare_us"])
    finalize_us = int(cfg["finalize_us"])
    backward_mult = float(cfg["backward_attention_multiplier"])

    if strategy == "block_parallelism":
        # Pure BP computes each assigned target block locally, but builds the
        # clean prefix through the latest owned block on every rank.
        clean_fwd = int(stats["bp_clean_context_forward_us"])
        corrupt_fwd = int(stats["local_corrupted_forward_us"])
        clean_bwd = max(1, math.ceil(clean_fwd * backward_mult))
        corrupt_bwd = max(1, math.ceil(corrupt_fwd * backward_mult))

        return [
            create_node(Node, Attr, 1, f"bp_clean_prefix_forward_r{rank}",
                        COMP, (), duration=clean_fwd),
            create_node(Node, Attr, 2, f"bp_corrupted_block_forward_r{rank}",
                        COMP, (1,), duration=corrupt_fwd),
            create_node(Node, Attr, 3, f"bp_attention_merge_r{rank}",
                        COMP, (2,), duration=merge_us),
            create_node(Node, Attr, 4, f"bp_backward_prepare_r{rank}",
                        COMP, (3,), duration=prep_us),
            create_node(Node, Attr, 5, f"bp_clean_prefix_backward_r{rank}",
                        COMP, (4,), duration=clean_bwd),
            create_node(Node, Attr, 6, f"bp_corrupted_block_backward_r{rank}",
                        COMP, (5,), duration=corrupt_bwd),
            create_node(Node, Attr, 7, f"bp_finalize_r{rank}",
                        COMP, (6,), duration=finalize_us),
        ]

    if strategy == "context_parallelism":
        ag_size = int(variant["allgather_input_bytes_per_rank"])
        rs_size = int(variant["reduce_scatter_input_buffer_bytes_per_rank"])
    else:
        ag_size = int(variant["allgather_input_bytes_per_rank"])
        rs_size = int(variant["reduce_scatter_input_buffer_bytes_per_rank"])

    clean_fwd = int(stats["cp_csbp_clean_context_forward_us"])
    corrupt_fwd = int(stats["local_corrupted_forward_us"])
    clean_bwd = max(1, math.ceil(clean_fwd * backward_mult))
    corrupt_bwd = max(1, math.ceil(corrupt_fwd * backward_mult))

    if schedule == "serialized":
        corrupt_deps = (1,)
        clean_deps = (2,)
        reduce_deps = (6, 7)
    else:
        corrupt_deps = ()
        clean_deps = (1,)
        reduce_deps = (6,)

    return [
        create_node(Node, Attr, 1, f"{strategy}_forward_all_gather_r{rank}",
                    COMM, (), comm_type=AG, comm_size=ag_size),
        create_node(Node, Attr, 2, f"{strategy}_corrupted_forward_r{rank}",
                    COMP, corrupt_deps, duration=corrupt_fwd),
        create_node(Node, Attr, 3, f"{strategy}_clean_context_forward_r{rank}",
                    COMP, clean_deps, duration=clean_fwd),
        create_node(Node, Attr, 4, f"{strategy}_merge_r{rank}",
                    COMP, (2, 3), duration=merge_us),
        create_node(Node, Attr, 5, f"{strategy}_backward_prepare_r{rank}",
                    COMP, (4,), duration=prep_us),
        create_node(Node, Attr, 6, f"{strategy}_clean_context_backward_r{rank}",
                    COMP, (5,), duration=clean_bwd),
        create_node(Node, Attr, 7, f"{strategy}_corrupted_backward_r{rank}",
                    COMP, (5,), duration=corrupt_bwd),
        create_node(Node, Attr, 8, f"{strategy}_backward_reduce_scatter_r{rank}",
                    COMM, reduce_deps, comm_type=RS, comm_size=rs_size),
        create_node(Node, Attr, 9, f"{strategy}_finalize_r{rank}",
                    COMP, (7, 8), duration=finalize_us),
    ]


def generate_traces(plan: dict[str, Any], output_dir: Path) -> None:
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
            "Chakra imports failed. Run inside the ASTRA-Sim container from "
            "/app/astra-sim with PYTHONPATH=/app/astra-sim."
        ) from exc

    chakra = {
        "ALL_GATHER": ALL_GATHER,
        "REDUCE_SCATTER": REDUCE_SCATTER,
        "COMM_COLL_NODE": COMM_COLL_NODE,
        "COMP_NODE": COMP_NODE,
        "AttributeProto": AttributeProto,
        "GlobalMetadata": GlobalMetadata,
        "Node": Node,
    }

    cfg = plan["config"]
    ranks = int(cfg["ranks"])
    manifest = {
        "model": plan["model"],
        "variants": {},
        "trace_count": 0,
    }

    variants_to_generate = (
        ("context_parallelism", "serialized"),
        ("context_parallelism", "overlap"),
        ("block_parallelism", "baseline"),
        ("context_sharded_block_parallelism", "serialized"),
        ("context_sharded_block_parallelism", "overlap"),
    )

    for strategy, schedule in variants_to_generate:
        variant_name = f"{strategy}_{schedule}"
        strategy_dir = output_dir / strategy / schedule
        strategy_dir.mkdir(parents=True, exist_ok=True)
        prefix = strategy_dir / variant_name

        variant_config = plan["variants"][strategy]
        rank_manifest: dict[str, Any] = {}
        for rank in range(ranks):
            stats = plan["rank_statistics"][str(rank)]
            nodes = make_strategy_nodes(
                strategy, schedule, rank, stats, variant_config, cfg, chakra
            )
            trace_path = Path(f"{prefix}.{rank}.et")
            with trace_path.open("wb") as trace:
                encode_message(trace, chakra["GlobalMetadata"](version="0.0.4"))
                for node in nodes:
                    encode_message(trace, node)
            rank_manifest[str(rank)] = {
                "trace": str(trace_path),
                "node_count": len(nodes),
            }
            manifest["trace_count"] += 1

        manifest["variants"][variant_name] = {
            "workload_prefix": str(prefix),
            "ranks": ranks,
            "rank_traces": rank_manifest,
        }

    manifest_path = output_dir / "trace_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n",
                             encoding="utf-8")
    print(f"Trace manifest: {manifest_path}")
    print(f"Trace files generated: {manifest['trace_count']}")
    print("Variants: CP serialized/overlap, BP baseline, CSBP serialized/overlap")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate matched CP/BP/CSBP block-diffusion attention traces."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        plan = build_plan(cfg)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plan_path = args.output_dir / "comparison_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n",
                             encoding="utf-8")
        print(f"Comparison plan: {plan_path}")
        print("Block assignment:")
        for rank, owned in plan["block_assignment"].items():
            print(f"  Rank {rank}: blocks {owned}")
        print("Per-rank compute and K/V accounting:")
        for rank, stats in plan["rank_statistics"].items():
            cp_csbp_kv = stats["csbp_kv_storage_bytes"] / MIB
            bp_kv = stats["bp_kv_storage_bytes"] / MIB
            print(
                f"  Rank {rank}: CP/CSBP context={stats['cp_csbp_clean_context_forward_us']} us, "
                f"BP context={stats['bp_clean_context_forward_us']} us, "
                f"local corrupted={stats['local_corrupted_forward_us']} us, "
                f"K/V storage CP/CSBP={cp_csbp_kv:.2f} MiB, BP={bp_kv:.2f} MiB"
            )
        print(
            "BP clean-query replication factor: "
            f"{plan['attention_pair_accounting']['bp_clean_query_replication_factor']:.3f}x"
        )
        if args.plan_only:
            print("Plan-only mode: no Chakra ET traces generated.")
        else:
            generate_traces(plan, args.output_dir / "traces")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
