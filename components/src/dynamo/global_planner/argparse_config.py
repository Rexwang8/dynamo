# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Argument parsing for GlobalPlanner.

Two ways to configure the component, and they compose:

* the individual flags (``--max-total-gpus``, ``--min-total-gpus``, ...), which
  are the long-standing surface deployed DGDs already pass as container args;
* ``--config``, an inline JSON string or a path to a JSON/YAML file holding the
  same fields, matching how ``dynamo.planner`` is configured.

Every flag defaults to ``None`` so "not passed" stays distinguishable from
"passed the default value" -- :class:`~dynamo.global_planner.config.GlobalPlannerConfig`
owns the real defaults. When a field is set both ways, **the explicit flag
wins**, which keeps an operator's command line authoritative over a mounted
config file.
"""

import argparse
import logging

from dynamo.global_planner.config import GlobalPlannerConfig

logger = logging.getLogger(__name__)

# Config fields settable by a dedicated CLI flag. Order matches the parser.
_FLAG_FIELDS = (
    "managed_namespaces",
    "environment",
    "no_operation",
    "max_total_gpus",
    "min_total_gpus",
    "intent_cache_ttl_seconds",
)


def create_global_planner_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser for GlobalPlanner.

    Returns:
        argparse.ArgumentParser: Configured argument parser for GlobalPlanner
    """
    parser = argparse.ArgumentParser(
        description="GlobalPlanner - Centralized Scaling Execution Service",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simple deployment (accept all namespaces)
  DYN_NAMESPACE=global-infra python -m dynamo.global_planner

  # With authorization
  DYN_NAMESPACE=global-infra python -m dynamo.global_planner \\
    --managed-namespaces app-ns-1 app-ns-2 app-ns-3

  # Fixed-total deployment via flags
  DYN_NAMESPACE=global-infra python -m dynamo.global_planner \\
    --min-total-gpus 16 --max-total-gpus 16

  # Same thing from a config file (JSON or YAML)
  DYN_NAMESPACE=global-infra python -m dynamo.global_planner \\
    --config /etc/global-planner/config.yaml

  # Config file with one field overridden on the command line
  DYN_NAMESPACE=global-infra python -m dynamo.global_planner \\
    --config /etc/global-planner/config.yaml --max-total-gpus 32
        """,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Inline JSON string or path to a JSON/YAML file holding GlobalPlanner "
            "configuration. Individual flags override matching fields from this file."
        ),
    )

    parser.add_argument(
        "--managed-namespaces",
        type=str,
        nargs="+",
        default=None,
        help="Optional: List of namespaces authorized to use this GlobalPlanner (default: accept all)",
    )

    parser.add_argument(
        "--environment",
        default=None,
        choices=["kubernetes"],
        help="Environment type (currently only kubernetes supported)",
    )

    parser.add_argument(
        "--no-operation",
        action="store_true",
        default=None,
        dest="no_operation",
        help="Log incoming scale requests without executing them (useful for testing the e2e flow without actual K8s scaling)",
    )

    parser.add_argument(
        "--max-total-gpus",
        type=int,
        default=None,
        dest="max_total_gpus",
        help="Maximum total GPUs across all managed pools. Requests that would exceed this limit are rejected. 0 means no GPU scaling is allowed. -1 (default) disables enforcement entirely.",
    )

    parser.add_argument(
        "--min-total-gpus",
        type=int,
        default=None,
        dest="min_total_gpus",
        help="Minimum total GPUs across all managed pools. Scale-down requests that would drop below this floor are denied unless a pending scale-up on another pool can be paired with them. -1 (default) disables the floor.",
    )

    parser.add_argument(
        "--intent-cache-ttl-seconds",
        type=float,
        default=None,
        dest="intent_cache_ttl_seconds",
        help="Cached scale-intent from a pool is considered fresh for this many seconds (default: 360). This should be at least 2x the local planner's slowest tick interval so opposite-direction intents can overlap. Default throughput-based scaling ticks every 180s, so 360 covers two ticks.",
    )

    parser.add_argument(
        "--default-pool-priority",
        type=int,
        default=None,
        dest="default_pool_priority",
        help="Priority applied to pools no selector matches, including pools this GlobalPlanner has never seen. 0 is the highest priority; larger numbers are less important. Sets 'priority.default'; the full selector table can only be given via --config.",
    )

    return parser


def resolve_config(args: argparse.Namespace) -> GlobalPlannerConfig:
    """Merge ``--config`` and the individual flags into one validated config.

    Explicitly-passed flags override the corresponding ``--config`` fields. The
    merged result is re-validated, so a flag cannot combine with file values
    into an unsatisfiable budget band.
    """
    base = (
        GlobalPlannerConfig.from_config_arg(args.config)
        if getattr(args, "config", None)
        else GlobalPlannerConfig()
    )

    overrides = {
        field: getattr(args, field)
        for field in _FLAG_FIELDS
        if getattr(args, field, None) is not None
    }
    if not overrides and getattr(args, "default_pool_priority", None) is None:
        return base

    if getattr(args, "config", None):
        shadowed = sorted(
            field for field, value in overrides.items() if getattr(base, field) != value
        )
        if shadowed:
            logger.info(
                f"CLI flags override --config values for: {', '.join(shadowed)}"
            )

    merged = {**base.model_dump(), **overrides}

    # priority.default is nested, so it cannot ride the flat _FLAG_FIELDS merge.
    # Overlay it on the dumped priority block to preserve any selector table
    # that came from --config.
    default_pool_priority = getattr(args, "default_pool_priority", None)
    if default_pool_priority is not None:
        merged["priority"] = {
            **base.priority.model_dump(),
            "default": default_pool_priority,
        }

    return GlobalPlannerConfig.model_validate(merged)
