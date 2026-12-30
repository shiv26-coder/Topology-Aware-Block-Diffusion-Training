#!/usr/bin/env python3
"""Generate computation-aware Chakra traces for BDLM CP, BP, and CSBP.

The model covers one attention-layer subgraph:
- attention work from the valid query/key-pair counts in the paper;
- clean/corrupted K/V collectives;
- explicit forward/backward dependencies;
- a forward overlap opportunity between K/V AllGather and local compute.

Compute durations are provisional inputs, not physical GPU measurements.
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
        config = json.load(handle)

    required = (
        "ranks",
        "blocks",
        "sequence_tokens",
        "kv_projection_width",
        "bytes_per_element",
        "compute_model",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(missing)}")

    ranks = int(config["ranks"])
    blocks = int(config["blocks"])
    length = int(config["sequence_tokens"])
    width = int(config["kv_projection_width"])
    element_bytes = int(config["bytes_per_element"])
    compute = config["compute_model"]

    if ranks < 2:
        raise ValueError("ranks must be at least 2")
    if blocks < 2 * ranks or blocks % (2 * ranks) != 0:
        raise ValueError("For this balanced first case, blocks must be divisible by 2*ranks")
    if length <= 0 or length % blocks != 0:
        raise ValueError("sequence_tokens must be positive and divisible by blocks")
    if width <= 0 or element_bytes <= 0:
        raise ValueError("K/V projection width and bytes_per_element must be positive")
    if float(compute["microseconds_per_million_attention_pairs"]) <= 0:
        raise ValueError("microseconds_per_million_attention_pairs must be positive")
    if float(compute["backward_multiplier"]) <= 0:
        raise ValueError("backward_multiplier must be positive")
    if int(compute["loss_duration_micros"]) <= 0:
        raise ValueError("loss_duration_micros must be positive")
    if int(compute["attention_merge_duration_micros"]) <= 0:
        raise ValueError("attention_merge_duration_micros must be positive")

    return config


def dual_end_assignment(blocks: int, ranks: int) -> dict[int, list[int]]:
    """Assign early/late target-block pairs to the same rank (one-based IDs)."""
    pairs_per_rank = blocks // (2 * ranks)
    assignment: dict[int, list[int]] = {}
    for rank in range(ranks):
        assigned: list[int] = []
        for offset in range(pairs_per_rank):
            assigned.append(rank * pairs_per_rank + offset + 1)
            assigned.append(blocks - (rank * pairs_per_rank + offset))
        assignment[rank] = assigned
    return assignment


def target_pairs_for_block(block_id: int, tokens_per_block: int) -> int:
    # Target-block queries attend within their corrupted block and to the
    # clean prefix: b * M^2 valid query/key pairs.
    return block_id * tokens_per_block * tokens_per_block


def clean_pairs_for_block(block_id: int, tokens_per_block: int) -> int:
    # Clean queries attend causally to all earlier clean blocks and within
    # their own block: (b-1)M^2 + M(M+1)/2.
    m = tokens_per_block
    return (block_id - 1) * m * m + (m * (m + 1)) // 2


def clean_prefix_pairs(prefix_blocks: int, tokens_per_block: int) -> int:
    if prefix_blocks <= 0:
        return 0
    m = tokens_per_block
    return (
        (prefix_blocks * (prefix_blocks - 1) // 2) * m * m
        + prefix_blocks * (m * (m + 1) // 2)
    )


def duration_us(pair_count: int, compute_model: dict[str, Any], backward: bool = False) -> int:
    scale = float(compute_model["microseconds_per_million_attention_pairs"])
    multiplier = float(compute_model["backward_multiplier"]) if backward else 1.0
    return max(1, math.ceil((pair_count / MILLION) * scale * multiplier))


def mib(value: int) -> float:
    return round(value / MIB, 3)


def build_plan(config: dict[str, Any]) -> dict[str, Any]:
    ranks = int(config["ranks"])
    blocks = int(config["blocks"])
    length = int(config["sequence_tokens"])
    width = int(config["kv_projection_width"])
    element_bytes = int(config["bytes_per_element"])
    m = length // blocks
    compute = config["compute_model"]

    assignment = dual_end_assignment(blocks, ranks)
    target_by_block = {
        b: target_pairs_for_block(b, m) for b in range(1, blocks + 1)
    }
    clean_by_block = {
        b: clean_pairs_for_block(b, m) for b in range(1, blocks + 1)
    }

    total_target_pairs = sum(target_by_block.values())
    total_clean_pairs = sum(clean_by_block.values())
    total_attention_pairs = total_target_pairs + total_clean_pairs

    if total_target_pairs % ranks or total_clean_pairs % ranks:
        raise ValueError("The selected block/rank counts do not balance pair counts exactly")

    clean_kv_total = 2 * length * width * element_bytes
    combined_kv_total = 2 * (2 * length) * width * element_bytes

    per_rank = {}
    for rank, assigned_blocks in assignment.items():
        target_pairs = sum(target_by_block[b] for b in assigned_blocks)
        local_within_block_pairs = len(assigned_blocks) * m * m
        clean_shard_pairs = total_clean_pairs // ranks
        max_block = max(assigned_blocks)
        prefix_blocks = max_block - 1
        replicated_clean_pairs = clean_prefix_pairs(prefix_blocks, m)

        clean_prefix_tokens = prefix_blocks * m
        corrupted_tokens = len(assigned_blocks) * m
        cp_activation_tokens = (2 * length) // ranks
        csbp_activation_tokens = (length // ranks) + corrupted_tokens
        bp_activation_tokens = clean_prefix_tokens + corrupted_tokens

        per_rank[rank] = {
            "assigned_target_blocks": assigned_blocks,
            "target_attention_pairs": target_pairs,
            "local_within_block_pairs": local_within_block_pairs,
            "clean_prefix_attention_pairs": target_pairs - local_within_block_pairs,
            "clean_query_attention_pairs": clean_shard_pairs,
            "csbp_attention_pairs_total": target_pairs + clean_shard_pairs,
            "cp_attention_pairs_total": total_attention_pairs // ranks,
            "bp_replicated_clean_prefix_blocks": prefix_blocks,
            "bp_replicated_clean_prefix_tokens": clean_prefix_tokens,
            "bp_replicated_clean_prefix_attention_pairs": replicated_clean_pairs,
            "bp_attention_pairs_total": target_pairs + replicated_clean_pairs,
            "cp_approx_kv_activation_tokens": cp_activation_tokens,
            "csbp_approx_kv_activation_tokens": csbp_activation_tokens,
            "bp_approx_kv_activation_tokens": bp_activation_tokens,
        }

        per_rank[rank]["compute_us"] = {
            "cp_local_attention": duration_us(
                (total_attention_pairs // ranks) // ranks, compute
            ),
            "cp_remote_attention": duration_us(
                (total_attention_pairs // ranks)
                - ((total_attention_pairs // ranks) // ranks),
                compute,
            ),
            "cp_backward_attention": duration_us(
                total_attention_pairs // ranks, compute, backward=True
            ),
            "bp_forward_attention": duration_us(
                target_pairs + replicated_clean_pairs, compute
            ),
            "bp_backward_attention": duration_us(
                target_pairs + replicated_clean_pairs, compute, backward=True
            ),
            "csbp_local_corrupted_attention": duration_us(
                local_within_block_pairs, compute
            ),
            "csbp_clean_context_attention": duration_us(
                target_pairs - local_within_block_pairs + clean_shard_pairs,
                compute,
            ),
            "csbp_backward_attention": duration_us(
                target_pairs + clean_shard_pairs, compute, backward=True
            ),
        }

    return {
        "model": "block_diffusion_attention_subgraph",
        "version": 2,
        "status": "attention-subgraph simulation with provisional synthetic compute durations",
        "config": config,
        "pair_count_basis": {
            "target_block_b": "b * M^2",
            "clean_query_block_b": "(b-1) * M^2 + M(M+1)/2",
            "tokens_per_block": m,
            "total_target_attention_pairs": total_target_pairs,
            "total_clean_attention_pairs": total_clean_pairs,
            "total_attention_pairs": total_attention_pairs,
        },
        "collective_payloads": {
            "cp_forward_allgather_input_per_rank_bytes": combined_kv_total // ranks,
            "cp_backward_reducescatter_input_buffer_per_rank_bytes": combined_kv_total,
            "csbp_forward_allgather_input_per_rank_bytes": clean_kv_total // ranks,
            "csbp_backward_reducescatter_input_buffer_per_rank_bytes": clean_kv_total,
        },
        "rank_assignment": {str(rank): blocks for rank, blocks in assignment.items()},
        "per_rank": {str(rank): values for rank, values in per_rank.items()},
        "memory_estimate": {
            "unit": "K/V payload bytes only; excludes Q, outputs, temporary buffers, and other activations",
            "cp_kv_bytes_per_rank": {
                str(rank): 2 * per_rank[rank]["cp_approx_kv_activation_tokens"] * width * element_bytes
                for rank in range(ranks)
            },
            "csbp_kv_bytes_per_rank": {
                str(rank): 2 * per_rank[rank]["csbp_approx_kv_activation_tokens"] * width * element_bytes
                for rank in range(ranks)
            },
            "bp_kv_bytes_per_rank": {
                str(rank): 2 * per_rank[rank]["bp_approx_kv_activation_tokens"] * width * element_bytes
                for rank in range(ranks)
            },
        },
        "schedule_notes": [
            "CP: one local-shard attention share is allowed to overlap the combined K/V AllGather; the remaining attention work follows the gather. This is a simplified rank-level overlap approximation, not a chunk-by-chunk Ring Attention model.",
            "BP: target-block attention and replicated clean-prefix attention are computed locally; no attention K/V collective is modeled. Shared model-parameter gradient synchronization is outside this attention-only subgraph.",
            "CSBP: clean K/V AllGather and local within-corrupted-block attention are independent roots and can overlap. Clean-prefix plus clean-query attention follows the gather; attention outputs are then merged.",
            "Backward: attention-gradient computation precedes the clean K/V ReduceScatter. This first schedule does not pipeline backward communication by chunks.",
            "The ASTRA-Sim analytical workload represents compute as duration_micros events; durations use the provisional synthetic coefficient in compute_model.",
        ],
    }


def add_compute_node(
    ChakraNode: Any,
    ChakraAttr: Any,
    node_type: int,
    node_id: int,
    name: str,
    duration_micros: int,
    dependencies: list[int] | None = None,
) -> Any:
    node = ChakraNode()
    node.id = node_id
    node.name = name
    node.type = node_type
    node.duration_micros = duration_micros
    node.attr.append(ChakraAttr(name="is_cpu_op", bool_val=False))
    if dependencies:
        node.ctrl_deps.extend(dependencies)
    return node


def add_collective_node(
    ChakraNode: Any,
    ChakraAttr: Any,
    node_type: int,
    collective_type: int,
    node_id: int,
    name: str,
    comm_size: int,
    dependencies: list[int] | None = None,
) -> Any:
    node = ChakraNode()
    node.id = node_id
    node.name = name
    node.type = node_type
    node.attr.append(ChakraAttr(name="is_cpu_op", bool_val=False))
    node.attr.append(ChakraAttr(name="comm_type", int64_val=collective_type))
    node.attr.append(ChakraAttr(name="comm_size", int64_val=comm_size))
    if dependencies:
        node.ctrl_deps.extend(dependencies)
    return node


def generate_traces(plan: dict[str, Any], output_dir: Path) -> None:
    try:
        from extern.graph_frontend.chakra.schema.protobuf.et_def_pb2 import (
            ALL_GATHER,
            REDUCE_SCATTER,
            COMM_COLL_NODE,
            COMP_NODE,
            AttributeProto as ChakraAttr,
            GlobalMetadata,
            Node as ChakraNode,
        )
        from extern.graph_frontend.chakra.src.third_party.utils.protolib import (
            encodeMessage as encode_message,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Could not import Chakra. Run from the ASTRA-Sim checkout/container "
            "with its repository root on PYTHONPATH."
        ) from exc

    ranks = int(plan["config"]["ranks"])
    compute = plan["config"]["compute_model"]
    payloads = plan["collective_payloads"]
    root = output_dir / "traces"

    for strategy in ("context_parallelism", "block_parallelism", "context_sharded_block_parallelism"):
        strategy_dir = root / strategy
        strategy_dir.mkdir(parents=True, exist_ok=True)

        for rank in range(ranks):
            stats = plan["per_rank"][str(rank)]
            timing = stats["compute_us"]
            nodes = []

            if strategy == "context_parallelism":
                nodes.append(add_collective_node(
                    ChakraNode, ChakraAttr, COMM_COLL_NODE, ALL_GATHER, 1,
                    "cp_forward_all_gather_combined_clean_corrupted_kv",
                    payloads["cp_forward_allgather_input_per_rank_bytes"],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 2,
                    "cp_local_shard_attention_overlap",
                    timing["cp_local_attention"],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 3,
                    "cp_remaining_attention_after_gather",
                    timing["cp_remote_attention"], [1, 2],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 4,
                    "cp_attention_loss",
                    int(compute["loss_duration_micros"]), [3],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 5,
                    "cp_attention_backward",
                    timing["cp_backward_attention"], [4],
                ))
                nodes.append(add_collective_node(
                    ChakraNode, ChakraAttr, COMM_COLL_NODE, REDUCE_SCATTER, 6,
                    "cp_backward_reduce_scatter_combined_kv_gradients",
                    payloads["cp_backward_reducescatter_input_buffer_per_rank_bytes"],
                    [5],
                ))

            elif strategy == "block_parallelism":
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 1,
                    "bp_forward_target_blocks_and_replicated_clean_prefix",
                    timing["bp_forward_attention"],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 2,
                    "bp_attention_loss", int(compute["loss_duration_micros"]), [1],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 3,
                    "bp_local_attention_backward",
                    timing["bp_backward_attention"], [2],
                ))

            else:
                nodes.append(add_collective_node(
                    ChakraNode, ChakraAttr, COMM_COLL_NODE, ALL_GATHER, 1,
                    "csbp_forward_all_gather_clean_kv",
                    payloads["csbp_forward_allgather_input_per_rank_bytes"],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 2,
                    "csbp_local_corrupted_within_block_attention",
                    timing["csbp_local_corrupted_attention"],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 3,
                    "csbp_clean_prefix_and_clean_query_attention",
                    timing["csbp_clean_context_attention"], [1],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 4,
                    "csbp_attention_output_merge",
                    int(compute["attention_merge_duration_micros"]), [2, 3],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 5,
                    "csbp_attention_loss",
                    int(compute["loss_duration_micros"]), [4],
                ))
                nodes.append(add_compute_node(
                    ChakraNode, ChakraAttr, COMP_NODE, 6,
                    "csbp_attention_backward_and_clean_gradient_accumulation",
                    timing["csbp_backward_attention"], [5],
                ))
                nodes.append(add_collective_node(
                    ChakraNode, ChakraAttr, COMM_COLL_NODE, REDUCE_SCATTER, 7,
                    "csbp_backward_reduce_scatter_clean_kv_gradients",
                    payloads["csbp_backward_reducescatter_input_buffer_per_rank_bytes"],
                    [6],
                ))

            trace_path = strategy_dir / f"{strategy}.{rank}.et"
            with trace_path.open("wb") as trace:
                encode_message(trace, GlobalMetadata(version="0.0.4"))
                for node in nodes:
                    encode_message(trace, node)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate CP/BP/CSBP attention-subgraph Chakra traces."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("workloads/block_diffusion/configs/initial_4rank_8block_compute.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("workloads/block_diffusion/generated_attention_subgraph"),
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Write the analytical plan without importing Chakra or generating ET traces.",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        plan = build_plan(config)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = args.output_dir / "attention_subgraph_model.json"
        manifest.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

        if not args.plan_only:
            generate_traces(plan, args.output_dir)

        print(f"Model manifest: {manifest}")
        print(f"Total target attention pairs: {plan['pair_count_basis']['total_target_attention_pairs']:,}")
        print(f"Total clean attention pairs: {plan['pair_count_basis']['total_clean_attention_pairs']:,}")
        print("Per-rank compute durations (microseconds):")
        for rank, item in plan["per_rank"].items():
            times = item["compute_us"]
            print(
                f"  rank {rank}: CP local/remote={times['cp_local_attention']}/{times['cp_remote_attention']}, "
                f"BP forward={times['bp_forward_attention']}, "
                f"CSBP local/clean={times['csbp_local_corrupted_attention']}/{times['csbp_clean_context_attention']}"
            )
        if args.plan_only:
            print("Plan-only mode: no Chakra ET files generated.")
        else:
            print(f"Chakra traces written under: {args.output_dir / 'traces'}")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
