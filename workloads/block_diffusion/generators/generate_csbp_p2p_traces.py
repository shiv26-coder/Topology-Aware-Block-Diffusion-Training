#!/usr/bin/env python3
"""Generate CSBP point-to-point clean-K/V and gradient Chakra traces.

The trace uses explicit Chakra COMM_SEND_NODE / COMM_RECV_NODE operations.
It compares dual-end grouped placement with dual-end interleaved placement.
Compute durations are synthetic attention-pair estimates. Clean K/V is assumed
to be ready before the forward transfers begin; the model focuses on the
communication dependency and transfer schedule.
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
        raise ValueError(f"{label}: expected ranks 0..{ranks - 1}")
    flat = [int(block) for owned in assignment.values() for block in owned]
    if sorted(flat) != list(range(1, blocks + 1)):
        raise ValueError(f"{label}: every block 1..{blocks} must occur exactly once")
    owner = {}
    for rank_text, owned in assignment.items():
        for block in owned:
            owner[int(block)] = int(rank_text)
    for block in range(1, blocks // 2 + 1):
        partner = blocks + 1 - block
        if owner[block] != owner[partner]:
            raise ValueError(
                f"{label}: complementary pair ({block},{partner}) must stay together"
            )


def duration_us(pair_count: int, cfg: dict[str, Any]) -> int:
    if pair_count <= 0:
        return 0
    scale = float(cfg["compute_us_per_million_attention_pairs"])
    return max(1, math.ceil(pair_count * scale / 1_000_000))


def build_flows(
    assignment: dict[str, list[int]], ranks: int, block_kv_bytes: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One forward transfer per source/destination and distinct needed clean block."""
    forward: list[dict[str, Any]] = []
    for dst in range(ranks):
        targets = assignment[str(dst)]
        for src in range(ranks):
            if src == dst:
                continue
            needed = sorted(
                clean_block
                for clean_block in assignment[str(src)]
                if any(clean_block < target_block for target_block in targets)
            )
            if needed:
                forward.append({
                    "src": src,
                    "dst": dst,
                    "clean_blocks": needed,
                    "bytes": len(needed) * block_kv_bytes,
                })

    backward = [
        {
            "src": int(flow["dst"]),
            "dst": int(flow["src"]),
            "clean_blocks": list(flow["clean_blocks"]),
            "bytes": int(flow["bytes"]),
        }
        for flow in forward
    ]
    return forward, backward


def compute_for_rank(
    owned: list[int], block_tokens: int, cfg: dict[str, Any]
) -> dict[str, int]:
    m = block_tokens
    clean_pairs = sum(
        (block - 1) * m * m + (m * (m + 1)) // 2
        for block in owned
    )
    prefix_pairs = sum((block - 1) * m * m for block in owned)
    corrupt_pairs = len(owned) * m * m

    return {
        "clean_forward_us": duration_us(clean_pairs + prefix_pairs, cfg),
        "corrupt_forward_us": duration_us(corrupt_pairs, cfg),
        "clean_backward_us": max(
            1,
            math.ceil(
                duration_us(clean_pairs + prefix_pairs, cfg)
                * float(cfg["backward_attention_multiplier"])
            ),
        ),
        "corrupt_backward_us": max(
            1,
            math.ceil(
                duration_us(corrupt_pairs, cfg)
                * float(cfg["backward_attention_multiplier"])
            ),
        ),
    }


def attr(proto: Any, name: str, value: Any, value_type: str) -> Any:
    return proto(name=name, **{value_type: value})


def add_compute(
    Node: Any,
    AttributeProto: Any,
    node_id: int,
    name: str,
    duration: int,
    deps: list[int] | tuple[int, ...],
    comp_type: int,
) -> Any:
    node = Node()
    node.id = node_id
    node.name = name
    node.type = comp_type
    node.duration_micros = int(duration)
    node.ctrl_deps.extend(int(dep) for dep in deps)
    node.attr.append(attr(AttributeProto, "is_cpu_op", False, "bool_val"))
    return node


def add_p2p(
    Node: Any,
    AttributeProto: Any,
    node_id: int,
    name: str,
    node_type: int,
    src: int,
    dst: int,
    size: int,
    tag: int,
    deps: list[int] | tuple[int, ...],
) -> Any:
    node = Node()
    node.id = node_id
    node.name = name
    node.type = node_type
    node.ctrl_deps.extend(int(dep) for dep in deps)
    node.attr.append(attr(AttributeProto, "is_cpu_op", False, "bool_val"))
    node.attr.append(attr(AttributeProto, "comm_src", int(src), "uint32_val"))
    node.attr.append(attr(AttributeProto, "comm_dst", int(dst), "uint32_val"))
    node.attr.append(attr(AttributeProto, "comm_size", int(size), "uint64_val"))
    node.attr.append(attr(AttributeProto, "comm_tag", int(tag), "uint32_val"))
    return node


def generate_variant(
    variant: str,
    assignment: dict[str, list[int]],
    forward: list[dict[str, Any]],
    backward: list[dict[str, Any]],
    cfg: dict[str, Any],
    output_dir: Path,
    chakra: dict[str, Any],
    schedule_mode: str,
) -> dict[str, Any]:
    if schedule_mode not in {"overlap", "serialized"}:
        raise ValueError("schedule_mode must be overlap or serialized")
    Node = chakra["Node"]
    AttributeProto = chakra["AttributeProto"]
    ranks = int(cfg["ranks"])
    blocks = int(cfg["blocks"])
    block_tokens = int(cfg["sequence_tokens"]) // blocks
    rank_count = {str(rank): [] for rank in range(ranks)}
    rank_flows: dict[int, dict[str, list[dict[str, Any]]]] = {
        rank: {"forward_send": [], "forward_recv": [],
               "backward_send": [], "backward_recv": []}
        for rank in range(ranks)
    }

    for flow in forward:
        rank_flows[int(flow["src"])]["forward_send"].append(flow)
        rank_flows[int(flow["dst"])]["forward_recv"].append(flow)
    for flow in backward:
        rank_flows[int(flow["src"])]["backward_send"].append(flow)
        rank_flows[int(flow["dst"])]["backward_recv"].append(flow)

    trace_dir = output_dir / variant
    trace_dir.mkdir(parents=True, exist_ok=True)
    prefix = trace_dir / variant
    rank_manifest: dict[str, Any] = {}
    flow_count = {
        "forward": len(forward),
        "backward": len(backward),
    }

    for rank in range(ranks):
        nodes: list[Any] = []
        next_id = 1
        forward_recv_ids: list[int] = []
        backward_recv_ids: list[int] = []
        metrics = compute_for_rank(assignment[str(rank)], block_tokens, cfg)

        # Forward clean K/V transfers. Receivers are posted in the trace and
        # wait for matching sends from the clean-block owner.
        for flow in rank_flows[rank]["forward_send"]:
            tag = 10000 + int(flow["src"]) * ranks + int(flow["dst"])
            nodes.append(add_p2p(
                Node, AttributeProto, next_id,
                f"{variant}_forward_kv_send_{flow['src']}_to_{flow['dst']}",
                chakra["COMM_SEND_NODE"], flow["src"], flow["dst"],
                flow["bytes"], tag, ()
            ))
            next_id += 1

        for flow in rank_flows[rank]["forward_recv"]:
            tag = 10000 + int(flow["src"]) * ranks + int(flow["dst"])
            nodes.append(add_p2p(
                Node, AttributeProto, next_id,
                f"{variant}_forward_kv_recv_{flow['src']}_to_{flow['dst']}",
                chakra["COMM_RECV_NODE"], flow["src"], flow["dst"],
                flow["bytes"], tag, ()
            ))
            forward_recv_ids.append(next_id)
            next_id += 1

        corrupt_forward_id = next_id
        # Overlap mode starts local corrupted attention while K/V transfers
        # are in flight. Serialized mode waits for all forward receives.
        corrupt_forward_deps = (
            [] if schedule_mode == "overlap" else forward_recv_ids
        )
        nodes.append(add_compute(
            Node, AttributeProto, next_id,
            f"{variant}_corrupted_attention_forward_rank_{rank}",
            metrics["corrupt_forward_us"], corrupt_forward_deps, chakra["COMP_NODE"]
        ))
        next_id += 1

        clean_forward_id = next_id
        nodes.append(add_compute(
            Node, AttributeProto, next_id,
            f"{variant}_clean_context_forward_rank_{rank}",
            metrics["clean_forward_us"], forward_recv_ids, chakra["COMP_NODE"]
        ))
        next_id += 1

        merge_id = next_id
        nodes.append(add_compute(
            Node, AttributeProto, next_id,
            f"{variant}_attention_merge_rank_{rank}",
            int(cfg.get("attention_merge_us", 5)),
            [corrupt_forward_id, clean_forward_id],
            chakra["COMP_NODE"]
        ))
        next_id += 1

        prepare_id = next_id
        nodes.append(add_compute(
            Node, AttributeProto, next_id,
            f"{variant}_backward_prepare_rank_{rank}",
            int(cfg.get("backward_prepare_us", 5)),
            [merge_id],
            chakra["COMP_NODE"]
        ))
        next_id += 1

        clean_backward_id = next_id
        nodes.append(add_compute(
            Node, AttributeProto, next_id,
            f"{variant}_clean_context_backward_rank_{rank}",
            metrics["clean_backward_us"], [prepare_id], chakra["COMP_NODE"]
        ))
        next_id += 1

        corrupt_backward_id = next_id
        nodes.append(add_compute(
            Node, AttributeProto, next_id,
            f"{variant}_corrupted_attention_backward_rank_{rank}",
            metrics["corrupt_backward_us"], [prepare_id], chakra["COMP_NODE"]
        ))
        next_id += 1

        # Reverse aggregated clean-K/V gradients travel from consumer ranks
        # back to the rank that owns each clean block.
        for flow in rank_flows[rank]["backward_send"]:
            tag = 20000 + int(flow["src"]) * ranks + int(flow["dst"])
            nodes.append(add_p2p(
                Node, AttributeProto, next_id,
                f"{variant}_gradient_send_{flow['src']}_to_{flow['dst']}",
                chakra["COMM_SEND_NODE"], flow["src"], flow["dst"],
                flow["bytes"], tag,
                ([clean_backward_id] if schedule_mode == "overlap"
                 else [clean_backward_id, corrupt_backward_id])
            ))
            next_id += 1

        for flow in rank_flows[rank]["backward_recv"]:
            tag = 20000 + int(flow["src"]) * ranks + int(flow["dst"])
            nodes.append(add_p2p(
                Node, AttributeProto, next_id,
                f"{variant}_gradient_recv_{flow['src']}_to_{flow['dst']}",
                chakra["COMM_RECV_NODE"], flow["src"], flow["dst"],
                flow["bytes"], tag, ()
            ))
            backward_recv_ids.append(next_id)
            next_id += 1

        final_deps = [corrupt_backward_id, clean_backward_id] + backward_recv_ids
        nodes.append(add_compute(
            Node, AttributeProto, next_id,
            f"{variant}_finalize_rank_{rank}",
            int(cfg.get("finalize_us", 1)),
            final_deps,
            chakra["COMP_NODE"]
        ))

        trace_path = Path(f"{prefix}.{rank}.et")
        with trace_path.open("wb") as trace:
            chakra["encode_message"](
                trace, chakra["GlobalMetadata"](version="0.0.4")
            )
            for node in nodes:
                chakra["encode_message"](trace, node)

        rank_manifest[str(rank)] = {
            "trace": str(trace_path),
            "blocks": assignment[str(rank)],
            "compute": metrics,
            "forward_send_count": len(rank_flows[rank]["forward_send"]),
            "forward_receive_count": len(rank_flows[rank]["forward_recv"]),
            "backward_send_count": len(rank_flows[rank]["backward_send"]),
            "backward_receive_count": len(rank_flows[rank]["backward_recv"]),
            "node_count": len(nodes),
        }

    return {
        "workload_prefix": str(prefix),
        "schedule_mode": schedule_mode,
        "ranks": ranks,
        "assignment": assignment,
        "flow_count": flow_count,
        "rank_traces": rank_manifest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate explicit CSBP K/V SEND/RECV traces."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--schedule-mode",
        choices=("overlap", "serialized", "both"),
        default="both",
        help="Generate the communication/computation overlap schedule, the serialized schedule, or both.",
    )
    args = parser.parse_args()

    try:
        cfg = load_json(args.config)
        plan = load_json(args.plan)
        ranks = int(cfg["ranks"])
        blocks = int(cfg["blocks"])

        if int(plan["config"]["ranks"]) != ranks or int(plan["config"]["blocks"]) != blocks:
            raise ValueError("Plan rank/block configuration does not match trace config")
        if int(plan["config"]["sequence_tokens"]) != int(cfg["sequence_tokens"]):
            raise ValueError("Plan sequence length does not match trace config")

        variants = {
            "dual_end_grouped_p2p": plan["placements"]["dual_end_grouped"]["assignment"],
            "dual_end_interleaved_p2p": plan["placements"]["dual_end_interleaved"]["assignment"],
        }
        for name, assignment in variants.items():
            validate_assignment(assignment, ranks, blocks, name)

        try:
            from extern.graph_frontend.chakra.schema.protobuf.et_def_pb2 import (
                COMM_RECV_NODE,
                COMM_SEND_NODE,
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
            "COMM_RECV_NODE": COMM_RECV_NODE,
            "COMM_SEND_NODE": COMM_SEND_NODE,
            "COMP_NODE": COMP_NODE,
            "AttributeProto": AttributeProto,
            "GlobalMetadata": GlobalMetadata,
            "Node": Node,
            "encode_message": encode_message,
        }

        m = int(cfg["sequence_tokens"]) // blocks
        block_kv_bytes = (
            2 * m * int(cfg["kv_projection_width"]) * int(cfg["bytes_per_element"])
        )
        output: dict[str, Any] = {
            "model": "csbp_point_to_point_context_exchange",
            "version": 1,
            "config": cfg,
            "block_kv_payload_bytes": block_kv_bytes,
            "assumptions": [
                "Each destination rank receives each distinct required clean K/V block once and caches it.",
                "Reverse clean K/V gradients are aggregated once per source/destination pair.",
                "Clean K/V data is ready before forward sends begin.",
                "Overlap mode runs corrupted attention during independent clean K/V transfers and allows clean-gradient sends to overlap corrupted backward compute.",
                "Serialized mode waits for all forward K/V receives before forward attention, and waits for both backward compute branches before gradient sends.",
                "All compute durations are synthetic attention-pair estimates.",
            ],
            "variants": {},
        }

        schedule_modes = (
            ["overlap", "serialized"]
            if args.schedule_mode == "both"
            else [args.schedule_mode]
        )
        for base_name, assignment in variants.items():
            forward, backward = build_flows(assignment, ranks, block_kv_bytes)
            for schedule_mode in schedule_modes:
                name = f"{base_name}_{schedule_mode}"
                output["variants"][name] = generate_variant(
                    name, assignment, forward, backward, cfg,
                    args.output_dir / "traces", chakra, schedule_mode
                )
                output["variants"][name]["forward_flows"] = forward
                output["variants"][name]["backward_flows"] = backward

        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "p2p_trace_manifest.json"
        manifest_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

        print(f"P2P trace manifest: {manifest_path}")
        for name, variant in output["variants"].items():
            print(f"\n{name} ({variant['schedule_mode']}):")
            print(f"  Forward source/destination flows: {len(variant['forward_flows'])}")
            print(f"  Reverse gradient flows: {len(variant['backward_flows'])}")
            print(f"  Rank traces: {variant['ranks']}")
            for rank, info in variant["rank_traces"].items():
                print(
                    f"  GPU {rank}: blocks {info['blocks']} | "
                    f"nodes {info['node_count']} | "
                    f"FWD send/recv {info['forward_send_count']}/{info['forward_receive_count']} | "
                    f"BWD send/recv {info['backward_send_count']}/{info['backward_receive_count']}"
                )
        print("\nThis generated Chakra SEND/RECV traces; it did not run ASTRA-Sim.")
        return 0

    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
