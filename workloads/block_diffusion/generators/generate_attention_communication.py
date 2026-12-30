#!/usr/bin/env python3
"""Generate communication-only Chakra traces for BDLM CP and CSBP.

This first version characterizes the attention K/V collectives only.
It does not yet model attention compute, parameter-gradient synchronization,
or overlap. BP is recorded in the manifest with no cross-rank attention
K/V collective; its replicated clean-prefix work is not zero-cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


MIB = 1024 * 1024


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    required = (
        "ranks",
        "blocks",
        "sequence_tokens",
        "kv_projection_width",
        "bytes_per_element",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing configuration fields: {', '.join(missing)}")

    ranks = int(config["ranks"])
    blocks = int(config["blocks"])
    sequence_tokens = int(config["sequence_tokens"])
    kv_width = int(config["kv_projection_width"])
    element_bytes = int(config["bytes_per_element"])

    if ranks < 2:
        raise ValueError("ranks must be at least 2")
    if blocks < 2 * ranks:
        raise ValueError("For this first balanced case, blocks must be >= 2*ranks")
    if blocks % (2 * ranks) != 0:
        raise ValueError(
            "For this first version, blocks must be divisible by 2*ranks "
            "so dual-end block pairing is balanced."
        )
    if sequence_tokens <= 0 or sequence_tokens % blocks != 0:
        raise ValueError("sequence_tokens must be positive and divisible by blocks")
    if kv_width <= 0 or element_bytes <= 0:
        raise ValueError("kv_projection_width and bytes_per_element must be positive")

    return config


def mib(value: int) -> float:
    return round(value / MIB, 3)


def dual_end_assignment(blocks: int, ranks: int) -> dict[str, list[int]]:
    """Return one-based early/late block pairs for each rank."""
    pairs_per_rank = blocks // (2 * ranks)
    result: dict[str, list[int]] = {}
    for rank in range(ranks):
        assigned: list[int] = []
        for offset in range(pairs_per_rank):
            early = rank * pairs_per_rank + offset + 1
            late = blocks - (rank * pairs_per_rank + offset)
            assigned.extend([early, late])
        result[str(rank)] = assigned
    return result


def make_plan(config: dict[str, Any]) -> dict[str, Any]:
    ranks = int(config["ranks"])
    blocks = int(config["blocks"])
    sequence_tokens = int(config["sequence_tokens"])
    kv_width = int(config["kv_projection_width"])
    element_bytes = int(config["bytes_per_element"])
    tokens_per_block = sequence_tokens // blocks

    # One K and one V tensor. The clean copy has L tokens; the BDLM
    # reference representation also contains one corrupted copy of length L.
    clean_kv_bytes = 2 * sequence_tokens * kv_width * element_bytes
    combined_kv_bytes = 2 * (2 * sequence_tokens) * kv_width * element_bytes

    clean_shard_bytes = clean_kv_bytes // ranks
    combined_shard_bytes = combined_kv_bytes // ranks

    if clean_kv_bytes % ranks or combined_kv_bytes % ranks:
        raise ValueError("K/V tensor sizes must divide evenly across ranks")

    block_assignment = dual_end_assignment(blocks, ranks)
    clean_shard_assignment = dual_end_assignment(blocks, ranks)

    # ASTRA-Sim Chakra conventions used by its native collective path:
    # AllGather comm_size is the per-rank contribution; ReduceScatter
    # comm_size is the full per-rank input buffer before reduce/scatter.
    strategies = {
        "context_parallelism": {
            "description": (
                "Token-position sharding of the concatenated clean and corrupted "
                "length-2L representation. This collective-level abstraction "
                "models exchange of both clean and corrupted K/V."
            ),
            "forward": {
                "collective": "ALL_GATHER",
                "per_rank_input_bytes": combined_shard_bytes,
            },
            "backward": {
                "collective": "REDUCE_SCATTER",
                "per_rank_input_buffer_bytes": combined_kv_bytes,
            },
            "attention_kv_cross_rank_bytes_notional": {
                "forward_shard_input_per_rank": combined_shard_bytes,
                "backward_gradient_input_buffer_per_rank": combined_kv_bytes,
            },
        },
        "block_parallelism": {
            "description": (
                "Complete corrupted target blocks are assigned to ranks. "
                "Corrupted K/V and their gradients stay local. Clean prefixes "
                "are reused locally but can be replicated between ranks."
            ),
            "forward": None,
            "backward": None,
            "block_assignment": block_assignment,
            "per_rank_max_clean_prefix_tokens": {
                str(rank): max(
                    (block - 1) * tokens_per_block
                    for block in block_assignment[str(rank)]
                )
                for rank in range(ranks)
            },
            "attention_kv_cross_rank_bytes_notional": {
                "forward": 0,
                "backward": 0,
            },
        },
        "context_sharded_block_parallelism": {
            "description": (
                "Complete corrupted blocks are assigned with dual-end pairing. "
                "The shared clean sequence is sharded with the matching "
                "early/late pairing. Only clean K/V and clean K/V gradients "
                "participate in attention collectives."
            ),
            "forward": {
                "collective": "ALL_GATHER",
                "per_rank_input_bytes": clean_shard_bytes,
            },
            "backward": {
                "collective": "REDUCE_SCATTER",
                "per_rank_input_buffer_bytes": clean_kv_bytes,
            },
            "block_assignment": block_assignment,
            "clean_shard_assignment_by_rank": clean_shard_assignment,
            "clean_tokens_per_rank": sequence_tokens // ranks,
            "attention_kv_cross_rank_bytes_notional": {
                "forward_shard_input_per_rank": clean_shard_bytes,
                "backward_gradient_input_buffer_per_rank": clean_kv_bytes,
            },
        },
    }

    return {
        "model": "block_diffusion_attention_communication",
        "version": 1,
        "status": "communication-only abstraction; not a full training iteration",
        "config": config,
        "derived": {
            "tokens_per_block": tokens_per_block,
            "clean_kv_total_bytes": clean_kv_bytes,
            "combined_clean_corrupted_kv_total_bytes": combined_kv_bytes,
            "clean_kv_total_MiB": mib(clean_kv_bytes),
            "combined_clean_corrupted_kv_total_MiB": mib(combined_kv_bytes),
            "clean_kv_shard_per_rank_bytes": clean_shard_bytes,
            "combined_kv_shard_per_rank_bytes": combined_shard_bytes,
            "clean_kv_shard_per_rank_MiB": mib(clean_shard_bytes),
            "combined_kv_shard_per_rank_MiB": mib(combined_shard_bytes),
            "kv_projection_width": kv_width,
        },
        "strategies": strategies,
        "limitations": [
            "No attention compute durations are included yet.",
            "No parameter-gradient or optimizer communication is included.",
            "No computation/communication overlap is included in these traces.",
            "BP has no cross-rank attention K/V collective, but replicated "
            "clean-prefix compute and memory are not free.",
            "AllGather/ReduceScatter are collective-level abstractions of "
            "context-parallel K/V exchange, not a kernel-faithful Ring Attention trace.",
            "Reported collective input sizes are not total physical network bytes; "
            "ASTRA-Sim computes transfer behavior from the selected algorithm and topology.",
        ],
    }


def write_collective_node(
    output_path: Path,
    rank: int,
    collective_type: int,
    collective_name: str,
    comm_size_bytes: int,
    dependency: int | None,
) -> None:
    # Import only when actual .et generation is requested. This allows
    # --plan-only validation outside the ASTRA-Sim container.
    try:
        from extern.graph_frontend.chakra.schema.protobuf.et_def_pb2 import (
            AttributeProto as ChakraAttr,
            GlobalMetadata,
            Node as ChakraNode,
            COMM_COLL_NODE,
        )
        from extern.graph_frontend.chakra.src.third_party.utils.protolib import (
            encodeMessage as encode_message,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Could not import ASTRA-Sim's Chakra Python modules. Run this "
            "script from the ASTRA-Sim repository/container with its root on "
            "PYTHONPATH. See workloads/block_diffusion/README.md."
        ) from exc

    node_id = 1 if dependency is None else dependency + 1
    node = ChakraNode()
    node.id = node_id
    node.name = f"{collective_name}_rank_{rank}"
    node.type = COMM_COLL_NODE
    if dependency is not None:
        node.ctrl_deps.append(dependency)
    node.attr.append(ChakraAttr(name="is_cpu_op", bool_val=False))
    node.attr.append(
        ChakraAttr(name="comm_type", int64_val=collective_type)
    )
    node.attr.append(
        ChakraAttr(name="comm_size", int64_val=comm_size_bytes)
    )

    with output_path.open("wb") as trace:
        encode_message(trace, GlobalMetadata(version="0.0.4"))
        encode_message(trace, node)


def generate_strategy_traces(plan: dict[str, Any], output_dir: Path) -> None:
    try:
        from extern.graph_frontend.chakra.schema.protobuf.et_def_pb2 import (
            ALL_GATHER,
            REDUCE_SCATTER,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Could not import ASTRA-Sim's Chakra enums. Run from the "
            "ASTRA-Sim repository/container."
        ) from exc

    ranks = int(plan["config"]["ranks"])
    strategy_root = output_dir / "traces"

    for name in ("context_parallelism", "context_sharded_block_parallelism"):
        strategy = plan["strategies"][name]
        strategy_dir = strategy_root / name
        strategy_dir.mkdir(parents=True, exist_ok=True)
        prefix = strategy_dir / name

        forward_size = int(strategy["forward"]["per_rank_input_bytes"])
        backward_size = int(strategy["backward"]["per_rank_input_buffer_bytes"])

        for rank in range(ranks):
            trace_prefix = Path(f"{prefix}.{rank}.et")
            write_collective_node(
                trace_prefix,
                rank,
                ALL_GATHER,
                f"{name}_forward_all_gather",
                forward_size,
                dependency=None,
            )

            # The second node represents the backward collective and is
            # ordered after the forward collective in this first, serial
            # communication-only trace. A later schedule model will add
            # explicit compute nodes and overlap experiments.
            write_collective_node(
                trace_prefix,
                rank,
                REDUCE_SCATTER,
                f"{name}_backward_reduce_scatter",
                backward_size,
                dependency=1,
            )

    # BP is intentionally represented in the manifest only for this
    # communication-only milestone: it has no attention K/V collective.
    # Its compute and memory costs will be added to the next model version.


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate first CP/BP/CSBP attention communication model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("workloads/block_diffusion/configs/initial_4rank_8block.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("workloads/block_diffusion/generated"),
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Validate parameters and write a JSON plan without generating Chakra ET files.",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        plan = make_plan(config)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "communication_model.json"
        manifest_path.write_text(
            json.dumps(plan, indent=2) + "\n",
            encoding="utf-8",
        )

        if not args.plan_only:
            generate_strategy_traces(plan, args.output_dir)

        print(f"Model manifest: {manifest_path}")
        print(
            "Clean K/V total: "
            f"{plan['derived']['clean_kv_total_MiB']} MiB"
        )
        print(
            "Combined clean+corrupted K/V total: "
            f"{plan['derived']['combined_clean_corrupted_kv_total_MiB']} MiB"
        )
        print(
            "CP AllGather input per rank: "
            f"{mib(plan['strategies']['context_parallelism']['forward']['per_rank_input_bytes'])} MiB"
        )
        print(
            "CSBP AllGather input per rank: "
            f"{mib(plan['strategies']['context_sharded_block_parallelism']['forward']['per_rank_input_bytes'])} MiB"
        )
        print(
            "CP ReduceScatter input buffer per rank: "
            f"{mib(plan['strategies']['context_parallelism']['backward']['per_rank_input_buffer_bytes'])} MiB"
        )
        print(
            "CSBP ReduceScatter input buffer per rank: "
            f"{mib(plan['strategies']['context_sharded_block_parallelism']['backward']['per_rank_input_buffer_bytes'])} MiB"
        )
        print("BP attention K/V collective input: 0 bytes (attention exchange only)")
        if args.plan_only:
            print("Plan-only mode: Chakra ET files were not generated.")
        else:
            print(f"Chakra traces written under: {args.output_dir / 'traces'}")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
