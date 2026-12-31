#!/usr/bin/env python3
"""Generate CP/CSBP Chakra traces for serialized and overlapped schedules.

The trace is a single-attention-layer forward/backward subgraph. Collective
sizes follow ASTRA-Sim's native AllGather and ReduceScatter size conventions.
Compute durations are synthetic configuration inputs, not GPU measurements.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    required = (
        "ranks", "blocks", "sequence_tokens",
        "kv_projection_width", "bytes_per_element", "compute_duration_us",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")

    ranks = int(config["ranks"])
    blocks = int(config["blocks"])
    tokens = int(config["sequence_tokens"])
    width = int(config["kv_projection_width"])
    element_bytes = int(config["bytes_per_element"])

    if ranks < 2:
        raise ValueError("ranks must be at least 2")
    if blocks < 2 * ranks or blocks % (2 * ranks) != 0:
        raise ValueError("blocks must be divisible by 2*ranks for balanced dual-end pairing")
    if tokens <= 0 or tokens % blocks != 0:
        raise ValueError("sequence_tokens must be positive and divisible by blocks")
    if width <= 0 or element_bytes <= 0:
        raise ValueError("K/V projection width and element size must be positive")

    duration_names = (
        "corrupted_attention_forward",
        "clean_context_attention_forward",
        "attention_merge",
        "backward_prepare",
        "clean_kv_gradient",
        "corrupted_attention_backward",
        "finalize",
    )
    for name in duration_names:
        if int(config["compute_duration_us"].get(name, 0)) <= 0:
            raise ValueError(f"compute_duration_us.{name} must be positive")

    return config


def collective_sizes(config: dict[str, Any]) -> dict[str, int]:
    ranks = int(config["ranks"])
    tokens = int(config["sequence_tokens"])
    width = int(config["kv_projection_width"])
    element_bytes = int(config["bytes_per_element"])

    clean_kv = 2 * tokens * width * element_bytes
    combined_kv = 2 * (2 * tokens) * width * element_bytes
    if clean_kv % ranks or combined_kv % ranks:
        raise ValueError("K/V buffers must divide evenly across ranks")

    return {
        "cp_allgather_per_rank": combined_kv // ranks,
        "cp_reduce_scatter_input_per_rank": combined_kv,
        "csbp_allgather_per_rank": clean_kv // ranks,
        "csbp_reduce_scatter_input_per_rank": clean_kv,
    }


def create_nodes(strategy: str, schedule: str, rank: int,
                 allgather_size: int, reduce_scatter_size: int,
                 durations: dict[str, Any], chakra: dict[str, Any]) -> list[Any]:
    Attr = chakra["AttributeProto"]
    Node = chakra["Node"]
    COMP_NODE = chakra["COMP_NODE"]
    COMM_COLL_NODE = chakra["COMM_COLL_NODE"]
    ALL_GATHER = chakra["ALL_GATHER"]
    REDUCE_SCATTER = chakra["REDUCE_SCATTER"]

    def comp(node_id: int, name: str, duration_key: str,
             deps: tuple[int, ...]) -> Any:
        node = Node()
        node.id = node_id
        node.name = f"{strategy}_{schedule}_{name}_rank_{rank}"
        node.type = COMP_NODE
        node.duration_micros = int(durations[duration_key])
        node.ctrl_deps.extend(deps)
        node.attr.append(Attr(name="is_cpu_op", bool_val=False))
        return node

    def coll(node_id: int, name: str, comm_type: int, size: int,
             deps: tuple[int, ...]) -> Any:
        node = Node()
        node.id = node_id
        node.name = f"{strategy}_{schedule}_{name}_rank_{rank}"
        node.type = COMM_COLL_NODE
        node.ctrl_deps.extend(deps)
        node.attr.append(Attr(name="is_cpu_op", bool_val=False))
        node.attr.append(Attr(name="comm_type", int64_val=comm_type))
        node.attr.append(Attr(name="comm_size", int64_val=int(size)))
        return node

    # Overlap schedule: forward AllGather can run with local corrupted
    # attention; backward ReduceScatter can run with local corrupted backward.
    # Serialized schedule adds dependencies to prevent both overlaps.
    corrupted_forward_deps = () if schedule == "overlap" else (1,)
    reduce_scatter_deps = (6,) if schedule == "overlap" else (6, 7)

    return [
        coll(1, "forward_all_gather", ALL_GATHER, allgather_size, ()),
        comp(2, "corrupted_attention_forward",
             "corrupted_attention_forward", corrupted_forward_deps),
        comp(3, "clean_context_attention_forward",
             "clean_context_attention_forward", (1,)),
        comp(4, "attention_merge", "attention_merge", (2, 3)),
        comp(5, "backward_prepare", "backward_prepare", (4,)),
        comp(6, "clean_kv_gradient", "clean_kv_gradient", (5,)),
        comp(7, "corrupted_attention_backward",
             "corrupted_attention_backward", (5,)),
        coll(8, "backward_reduce_scatter", REDUCE_SCATTER,
             reduce_scatter_size, reduce_scatter_deps),
        comp(9, "finalize", "finalize", (7, 8)),
    ]


def generate(config: dict[str, Any], output_dir: Path) -> None:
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
        "Node": Node,
    }
    ranks = int(config["ranks"])
    sizes = collective_sizes(config)
    durations = config["compute_duration_us"]
    manifest: dict[str, Any] = {
        "model": "block_diffusion_attention_schedule",
        "description": "Single-attention-layer forward/backward scheduling test",
        "compute_durations_us": durations,
        "collective_sizes_bytes": sizes,
        "synthetic_compute_assumptions": True,
        "schedules": {},
    }

    for strategy in ("context_parallelism", "context_sharded_block_parallelism"):
        if strategy == "context_parallelism":
            ag_size = sizes["cp_allgather_per_rank"]
            rs_size = sizes["cp_reduce_scatter_input_per_rank"]
        else:
            ag_size = sizes["csbp_allgather_per_rank"]
            rs_size = sizes["csbp_reduce_scatter_input_per_rank"]

        for schedule in ("serialized", "overlap"):
            prefix_name = f"{strategy}_{schedule}"
            schedule_dir = output_dir / strategy / schedule
            schedule_dir.mkdir(parents=True, exist_ok=True)
            workload_prefix = schedule_dir / prefix_name

            for rank in range(ranks):
                nodes = create_nodes(strategy, schedule, rank, ag_size,
                                     rs_size, durations, chakra)
                trace_path = Path(f"{workload_prefix}.{rank}.et")
                with trace_path.open("wb") as trace:
                    encode_message(trace, GlobalMetadata(version="0.0.4"))
                    for node in nodes:
                        encode_message(trace, node)

            manifest["schedules"][prefix_name] = {
                "workload_prefix": str(workload_prefix),
                "ranks": ranks,
                "allgather_input_bytes_per_rank": ag_size,
                "reduce_scatter_input_buffer_bytes_per_rank": rs_size,
                "trace_nodes_per_rank": 9,
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "schedule_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n",
                             encoding="utf-8")
    print(f"Schedule manifest: {manifest_path}")
    print("Trace files generated: 16")
    print("Variants: CP serialized, CP overlap, CSBP serialized, CSBP overlap")
    print("Each rank trace contains 9 dependency-linked nodes.")
    print("Compute durations are synthetic placeholders, not measured GPU times.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate serialized and overlapped CP/CSBP attention schedules."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        generate(config, args.output_dir)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
