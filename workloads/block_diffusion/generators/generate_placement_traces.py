#!/usr/bin/env python3
"""Generate ASTRA-Sim traces for selected BP and CSBP block placements.

Uses the placement_analysis.json emitted by analyze_block_placement.py.
Compute durations are synthetic attention-pair estimates; this generator
creates Chakra traces but does not execute ASTRA-Sim.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def validate_assignment(
    assignment: dict[str, list[int]], ranks: int, blocks: int, label: str
) -> None:
    expected_ranks = {str(rank) for rank in range(ranks)}
    if set(assignment) != expected_ranks:
        raise ValueError(f"{label}: assignment must contain ranks 0 through {ranks - 1}")

    flat: list[int] = []
    for rank, owned in assignment.items():
        if not isinstance(owned, list):
            raise ValueError(f"{label}: rank {rank} assignment must be a list")
        flat.extend(int(block) for block in owned)

    expected = list(range(1, blocks + 1))
    if sorted(flat) != expected:
        raise ValueError(f"{label}: every block 1..{blocks} must appear exactly once")


def duration_us(pair_count: int, cfg: dict[str, Any]) -> int:
    if pair_count <= 0:
        return 0
    scale = float(cfg["compute_us_per_million_attention_pairs"])
    return max(1, math.ceil(pair_count * scale / 1_000_000))


def create_compute_node(
    Node: Any,
    AttributeProto: Any,
    node_id: int,
    name: str,
    duration: int,
    dependencies: tuple[int, ...],
    rank: int,
    comp_node_type: int,
) -> Any:
    node = Node()
    node.id = node_id
    node.name = f"{name}_rank_{rank}"
    node.type = comp_node_type
    node.duration_micros = int(duration)
    node.ctrl_deps.extend(dependencies)
    node.attr.append(AttributeProto(name="is_cpu_op", bool_val=False))
    return node


def create_collective_node(
    Node: Any,
    AttributeProto: Any,
    node_id: int,
    name: str,
    comm_type: int,
    comm_size: int,
    dependencies: tuple[int, ...],
    rank: int,
    comm_node_type: int,
) -> Any:
    node = Node()
    node.id = node_id
    node.name = f"{name}_rank_{rank}"
    node.type = comm_node_type
    node.ctrl_deps.extend(dependencies)
    node.attr.append(AttributeProto(name="is_cpu_op", bool_val=False))
    node.attr.append(AttributeProto(name="comm_type", int64_val=comm_type))
    node.attr.append(AttributeProto(name="comm_size", int64_val=int(comm_size)))
    return node


def build_bp_nodes(
    rank: int,
    stats: dict[str, Any],
    cfg: dict[str, Any],
    chakra: dict[str, Any],
    variant: str,
) -> list[Any]:
    Node = chakra["Node"]
    Attr = chakra["AttributeProto"]
    mult = float(cfg["backward_attention_multiplier"])

    clean_prefix_pairs = (
        int(stats["clean_prefix_query_pairs"])
        + int(stats["corrupted_queries_to_clean_prefix_pairs"])
    )
    local_corrupt_pairs = int(stats["local_corrupted_attention_pairs"])

    clean_forward = duration_us(clean_prefix_pairs, cfg)
    corrupt_forward = duration_us(local_corrupt_pairs, cfg)
    clean_backward = max(1, math.ceil(clean_forward * mult))
    corrupt_backward = max(1, math.ceil(corrupt_forward * mult))

    merge_us = int(cfg.get("attention_merge_us", 5))
    prepare_us = int(cfg.get("backward_prepare_us", 5))
    finalize_us = int(cfg.get("finalize_us", 1))

    return [
        create_compute_node(Node, Attr, 1, f"{variant}_clean_prefix_forward",
                            clean_forward, (), rank, chakra["COMP_NODE"]),
        create_compute_node(Node, Attr, 2, f"{variant}_corrupted_forward",
                            corrupt_forward, (1,), rank, chakra["COMP_NODE"]),
        create_compute_node(Node, Attr, 3, f"{variant}_attention_merge",
                            merge_us, (2,), rank, chakra["COMP_NODE"]),
        create_compute_node(Node, Attr, 4, f"{variant}_backward_prepare",
                            prepare_us, (3,), rank, chakra["COMP_NODE"]),
        create_compute_node(Node, Attr, 5, f"{variant}_clean_prefix_backward",
                            clean_backward, (4,), rank, chakra["COMP_NODE"]),
        create_compute_node(Node, Attr, 6, f"{variant}_corrupted_backward",
                            corrupt_backward, (5,), rank, chakra["COMP_NODE"]),
        create_compute_node(Node, Attr, 7, f"{variant}_finalize",
                            finalize_us, (6,), rank, chakra["COMP_NODE"]),
    ]


def build_csbp_nodes(
    rank: int,
    stats: dict[str, Any],
    cfg: dict[str, Any],
    chakra: dict[str, Any],
) -> list[Any]:
    Node = chakra["Node"]
    Attr = chakra["AttributeProto"]
    mult = float(cfg["backward_attention_multiplier"])

    clean_pairs = (
        int(stats["clean_query_pairs"])
        + int(stats["corrupted_queries_to_clean_prefix_pairs"])
    )
    local_corrupt_pairs = int(stats["local_corrupted_attention_pairs"])

    clean_forward = duration_us(clean_pairs, cfg)
    corrupt_forward = duration_us(local_corrupt_pairs, cfg)
    clean_backward = max(1, math.ceil(clean_forward * mult))
    corrupt_backward = max(1, math.ceil(corrupt_forward * mult))

    clean_kv_total = (
        2
        * int(cfg["sequence_tokens"])
        * int(cfg["kv_projection_width"])
        * int(cfg["bytes_per_element"])
    )
    ranks = int(cfg["ranks"])
    allgather_bytes = clean_kv_total // ranks
    reduce_scatter_bytes = clean_kv_total

    return [
        create_collective_node(
            Node, Attr, 1, "csbp_forward_all_gather",
            chakra["ALL_GATHER"], allgather_bytes, (), rank,
            chakra["COMM_COLL_NODE"]
        ),
        create_compute_node(
            Node, Attr, 2, "csbp_corrupted_attention_forward",
            corrupt_forward, (), rank, chakra["COMP_NODE"]
        ),
        create_compute_node(
            Node, Attr, 3, "csbp_clean_context_forward",
            clean_forward, (1,), rank, chakra["COMP_NODE"]
        ),
        create_compute_node(
            Node, Attr, 4, "csbp_attention_merge",
            int(cfg.get("attention_merge_us", 5)), (2, 3), rank, chakra["COMP_NODE"]
        ),
        create_compute_node(
            Node, Attr, 5, "csbp_backward_prepare",
            int(cfg.get("backward_prepare_us", 5)), (4,), rank, chakra["COMP_NODE"]
        ),
        create_compute_node(
            Node, Attr, 6, "csbp_clean_context_backward",
            clean_backward, (5,), rank, chakra["COMP_NODE"]
        ),
        create_compute_node(
            Node, Attr, 7, "csbp_corrupted_attention_backward",
            corrupt_backward, (5,), rank, chakra["COMP_NODE"]
        ),
        create_collective_node(
            Node, Attr, 8, "csbp_backward_reduce_scatter",
            chakra["REDUCE_SCATTER"], reduce_scatter_bytes, (6,), rank,
            chakra["COMM_COLL_NODE"]
        ),
        create_compute_node(
            Node, Attr, 9, "csbp_finalize",
            int(cfg.get("finalize_us", 1)), (7, 8), rank, chakra["COMP_NODE"]
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate selected BP and CSBP placement Chakra traces."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        cfg = load_json(args.config)
        analysis = load_json(args.analysis)

        ranks = int(cfg["ranks"])
        blocks = int(cfg["blocks"])
        if int(analysis["config"]["ranks"]) != ranks:
            raise ValueError("Config rank count does not match placement analysis")
        if int(analysis["config"]["blocks"]) != blocks:
            raise ValueError("Config block count does not match placement analysis")
        if int(analysis["config"]["sequence_tokens"]) != int(cfg["sequence_tokens"]):
            raise ValueError("Sequence length does not match placement analysis")

        assignments = {
            "bp_dual_end_grouped": analysis["placements"]["dual_end_grouped"]["assignment"],
            "bp_greedy_minimax": analysis["placements"]["bp_greedy_minimax"]["assignment"],
            "csbp_dual_end_grouped": analysis["placements"]["dual_end_grouped"]["assignment"],
        }
        for name, assignment in assignments.items():
            validate_assignment(assignment, ranks, blocks, name)

        try:
            from extern.graph_frontend.chakra.schema.protobuf.et_def_pb2 import (
                ALL_GATHER,
                REDUCE_SCATTER,
                COMM_COLL_NODE,
                COMP_NODE,
                AttributeProto,
                GlobalMetadata,
                Node,
            )
            from extern.graph_frontend.chakra.src.third_party.utils.protolib import (
                encodeMessage as encode_message,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Chakra imports failed. Run inside /app/astra-sim with "
                "PYTHONPATH=/app/astra-sim."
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

        variant_specs = {
            "bp_dual_end_grouped": (
                "block_parallelism", "dual_end_grouped", "bp"
            ),
            "bp_greedy_minimax": (
                "block_parallelism", "bp_greedy_minimax", "bp"
            ),
            "csbp_dual_end_grouped": (
                "context_sharded_block_parallelism", "dual_end_grouped", "csbp"
            ),
        }

        manifest: dict[str, Any] = {
            "model": "block_diffusion_placement_comparison",
            "ranks": ranks,
            "blocks": blocks,
            "sequence_tokens": int(cfg["sequence_tokens"]),
            "variants": {},
            "trace_count": 0,
            "synthetic_compute_assumptions": True,
        }

        for variant, (strategy_key, placement_key, kind) in variant_specs.items():
            placement = analysis["placements"][placement_key]
            assignment = placement["assignment"]
            out_dir = args.output_dir / "traces" / variant
            out_dir.mkdir(parents=True, exist_ok=True)
            prefix = out_dir / variant
            rank_entries: dict[str, Any] = {}

            for rank in range(ranks):
                rank_key = str(rank)
                stats = placement[strategy_key]["per_rank"][rank_key]
                if kind == "bp":
                    nodes = build_bp_nodes(rank, stats, cfg, chakra, variant)
                else:
                    nodes = build_csbp_nodes(rank, stats, cfg, chakra)

                trace_path = Path(f"{prefix}.{rank}.et")
                with trace_path.open("wb") as trace:
                    encode_message(trace, GlobalMetadata(version="0.0.4"))
                    for node in nodes:
                        encode_message(trace, node)

                rank_entries[rank_key] = {
                    "trace": str(trace_path),
                    "blocks": assignment[rank_key],
                    "nodes": len(nodes),
                    "estimated_compute_us": stats["estimated_compute_us"],
                    "kv_storage_mib": stats["kv_storage_mib"],
                }
                manifest["trace_count"] += 1

            manifest["variants"][variant] = {
                "workload_prefix": str(prefix),
                "ranks": ranks,
                "strategy": strategy_key,
                "placement": placement_key,
                "rank_traces": rank_entries,
            }

        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "placement_trace_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        print(f"Placement trace manifest: {manifest_path}")
        print(f"Trace files generated: {manifest['trace_count']}")
        print("Variants: BP dual-end grouped, BP greedy minimax, CSBP dual-end grouped")
        for name, detail in manifest["variants"].items():
            print(f"\n{name}:")
            for rank, info in detail["rank_traces"].items():
                print(
                    f"  GPU {rank}: blocks {info['blocks']} | "
                    f"compute {info['estimated_compute_us']} us | "
                    f"K/V {info['kv_storage_mib']} MiB"
                )
        print("\nSynthetic estimates only; run ASTRA-Sim to validate placement effects.")
        return 0

    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
