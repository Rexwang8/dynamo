# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the DGDR profiler and Sweeper against the recipe regression matrix."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from dynamo.profiler.sweeper.output.atomic import replace_text
from dynamo.profiler.sweeper.renderers import DGDGenerationOptions, render_dgd
from dynamo.profiler.sweeper.runner import load_sweep_config, run_sweep

_CASES_ROOT = Path(__file__).parent / "cases"
_DEFAULT_OUTPUT_ROOT = Path(__file__).parent / "generated"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[6]
_CASE_METADATA = "case.yaml"
_DGDR_INPUT = "dgdr-v1beta1.yaml"
_SWEEPER_INPUT = "sweeper.yaml"
_RENDERERS = ("aic", "direct")
_GENERATION_PHASES = (
    "existing-profiler-generation",
    "sweeper-search",
    "sweeper-aic-materialization",
    "sweeper-direct-materialization",
)
_HARDWARE_FIELDS = {
    "gpuSku",
    "interconnect",
    "numGpusPerNode",
    "rdma",
    "totalGpus",
    "vramMb",
}


class IncompatibleHardwareError(ValueError):
    """The requested hardware does not match a recipe matrix row."""


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware and image values supplied by the environment running the case."""

    name: str
    hardware: dict[str, Any]
    profiler_image: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class MatrixCase:
    """One row from the recipe regression matrix in issue #8469."""

    name: str
    path: Path
    description: str
    model: str
    backend: str
    deployment_mode: str
    gpu_count: int
    gpu_skus: tuple[str, ...]
    recipe_source: str
    sweeper_status: str
    sweeper_reason: str | None
    direct_renderer_status: str
    direct_renderer_reason: str | None
    output_dir: Path
    hardware_profile: HardwareProfile | None

    @property
    def runnable(self) -> bool:
        return self.sweeper_status == "supported"

    @property
    def report_path(self) -> Path:
        return self.output_dir / "report.json"


@dataclass(frozen=True)
class ComparisonCase:
    """A runnable matrix row with paired profiler and Sweeper inputs."""

    matrix: MatrixCase
    dgdr_path: Path
    sweeper_path: Path
    dgdr_input: dict[str, Any]
    sweeper_input: dict[str, Any]
    generation_options: DGDGenerationOptions

    @property
    def name(self) -> str:
        return self.matrix.name

    @property
    def generated_dir(self) -> Path:
        return self.matrix.output_dir

    @property
    def cache_dir(self) -> Path:
        return self.generated_dir / ".cache"

    @property
    def resolved_dgdr_path(self) -> Path:
        return self.generated_dir / "resolved-dgdr-v1beta1.yaml"

    @property
    def resolved_sweeper_path(self) -> Path:
        return self.generated_dir / "resolved-sweeper.yaml"


def _read_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain one YAML mapping")
    return value


def _required_string(value: dict[str, Any], field: str, path: Path) -> str:
    result = value.get(field)
    if not isinstance(result, str) or not result.strip():
        raise TypeError(f"{path}: {field} must be a non-empty string")
    return result.strip()


def _gpu_family(value: str) -> str:
    normalized = value.lower().replace("-", "").replace("_", "").replace(" ", "")
    for family in ("gb200", "b200", "h200", "h100", "a100"):
        if family in normalized:
            return family
    return normalized


def load_hardware_profile(path: Path) -> HardwareProfile:
    """Load the deployment budget supplied by the cluster owner."""
    value = _read_mapping(path)
    name = _required_string(value, "name", path)
    hardware = value.get("hardware")
    if not isinstance(hardware, dict):
        raise TypeError(f"{path}: hardware must be a mapping")
    unknown_fields = sorted(set(hardware) - _HARDWARE_FIELDS)
    if unknown_fields:
        raise ValueError(
            f"{path}: unsupported hardware field(s): {', '.join(unknown_fields)}"
        )
    required_fields = ("gpuSku", "totalGpus", "numGpusPerNode")
    missing = [field for field in required_fields if hardware.get(field) is None]
    if missing:
        raise ValueError(f"{path}: missing hardware field(s): {', '.join(missing)}")
    if not isinstance(hardware["gpuSku"], str) or not hardware["gpuSku"]:
        raise TypeError(f"{path}: hardware.gpuSku must be a non-empty string")
    for field in ("totalGpus", "numGpusPerNode"):
        if not isinstance(hardware[field], int) or hardware[field] <= 0:
            raise ValueError(f"{path}: hardware.{field} must be a positive integer")
    profiler_image = value.get("profilerImage")
    if profiler_image is not None and (
        not isinstance(profiler_image, str) or not profiler_image
    ):
        raise TypeError(f"{path}: profilerImage must be a non-empty string")
    metadata = value.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError(f"{path}: metadata must be a mapping")
    return HardwareProfile(
        name=name,
        hardware=copy.deepcopy(hardware),
        profiler_image=profiler_image,
        metadata=copy.deepcopy(metadata),
    )


def load_matrix_case(
    case_path: Path,
    *,
    hardware_profile: HardwareProfile | None = None,
    output_root: Path = _DEFAULT_OUTPUT_ROOT,
) -> MatrixCase:
    """Load and validate one issue #8469 matrix row."""
    metadata_path = case_path / _CASE_METADATA
    if not metadata_path.is_file():
        raise ValueError(f"{case_path}: missing {_CASE_METADATA}")
    metadata = _read_mapping(metadata_path)
    description = _required_string(metadata, "description", metadata_path)
    model = _required_string(metadata, "model", metadata_path)
    backend = _required_string(metadata, "backend", metadata_path)
    deployment_mode = _required_string(metadata, "deploymentMode", metadata_path)

    hardware = metadata.get("hardware")
    if not isinstance(hardware, dict):
        raise TypeError(f"{metadata_path}: hardware must be a mapping")
    gpu_count = hardware.get("gpuCount")
    if not isinstance(gpu_count, int) or gpu_count <= 0:
        raise ValueError(f"{metadata_path}: hardware.gpuCount must be positive")
    gpu_skus_value = hardware.get("gpuSkus")
    if (
        not isinstance(gpu_skus_value, list)
        or not gpu_skus_value
        or not all(isinstance(item, str) and item for item in gpu_skus_value)
    ):
        raise TypeError(
            f"{metadata_path}: hardware.gpuSkus must be a non-empty string list"
        )
    gpu_skus = tuple(_gpu_family(item) for item in gpu_skus_value)

    recipe = metadata.get("recipe")
    if not isinstance(recipe, dict):
        raise TypeError(f"{metadata_path}: recipe must be a mapping")
    recipe_source = _required_string(recipe, "source", metadata_path)
    recipe_path = (_REPOSITORY_ROOT / recipe_source).resolve()
    try:
        recipe_path.relative_to(_REPOSITORY_ROOT)
    except ValueError as error:
        raise ValueError(
            f"{metadata_path}: recipe.source escapes the repository"
        ) from error

    sweeper = metadata.get("sweeper")
    if not isinstance(sweeper, dict):
        raise TypeError(f"{metadata_path}: sweeper must be a mapping")
    sweeper_status = _required_string(sweeper, "status", metadata_path)
    if sweeper_status not in {"supported", "unsupported"}:
        raise ValueError(
            f"{metadata_path}: sweeper.status must be supported or unsupported"
        )
    sweeper_reason = sweeper.get("reason")
    if sweeper_status == "unsupported" and (
        not isinstance(sweeper_reason, str) or not sweeper_reason
    ):
        raise TypeError(
            f"{metadata_path}: unsupported cases require sweeper.reason"
        )
    if sweeper_reason is not None and not isinstance(sweeper_reason, str):
        raise TypeError(f"{metadata_path}: sweeper.reason must be a string")
    direct_renderer = sweeper.get(
        "directRenderer",
        {
            "status": (
                "supported"
                if sweeper_status == "supported"
                else "unsupported"
            ),
            "reason": sweeper_reason,
        },
    )
    if not isinstance(direct_renderer, dict):
        raise TypeError(f"{metadata_path}: sweeper.directRenderer must be a mapping")
    direct_renderer_status = _required_string(
        direct_renderer, "status", metadata_path
    )
    if direct_renderer_status not in {"supported", "unsupported"}:
        raise ValueError(
            f"{metadata_path}: sweeper.directRenderer.status must be "
            "supported or unsupported"
        )
    direct_renderer_reason = direct_renderer.get("reason")
    if direct_renderer_status == "unsupported" and (
        not isinstance(direct_renderer_reason, str)
        or not direct_renderer_reason
    ):
        raise TypeError(
            f"{metadata_path}: unsupported direct renderer requires a reason"
        )
    if sweeper_status == "supported" and not recipe_path.is_file():
        raise ValueError(
            f"{metadata_path}: runnable recipe does not exist: {recipe_source}"
        )

    return MatrixCase(
        name=case_path.name,
        path=case_path,
        description=description,
        model=model,
        backend=backend,
        deployment_mode=deployment_mode,
        gpu_count=gpu_count,
        gpu_skus=gpu_skus,
        recipe_source=recipe_source,
        sweeper_status=sweeper_status,
        sweeper_reason=sweeper_reason,
        direct_renderer_status=direct_renderer_status,
        direct_renderer_reason=direct_renderer_reason,
        output_dir=output_root / case_path.name,
        hardware_profile=hardware_profile,
    )


def _default_sweeper_hardware_sku(dgdr_hardware_sku: str) -> str:
    return {"gb200_sxm": "gb200"}.get(dgdr_hardware_sku, dgdr_hardware_sku)


def _validate_matrix_hardware(
    matrix: MatrixCase, hardware: dict[str, Any]
) -> None:
    gpu_sku = hardware.get("gpuSku")
    total_gpus = hardware.get("totalGpus")
    if not isinstance(gpu_sku, str):
        raise TypeError(f"{matrix.name}: hardware.gpuSku must be a string")
    family = _gpu_family(gpu_sku)
    if family not in matrix.gpu_skus:
        raise IncompatibleHardwareError(
            f"{matrix.name}: GPU SKU {gpu_sku!r} is not compatible with "
            f"{', '.join(matrix.gpu_skus)}"
        )
    if total_gpus != matrix.gpu_count:
        raise IncompatibleHardwareError(
            f"{matrix.name}: GPU budget {total_gpus!r} does not match the "
            f"{matrix.gpu_count}-GPU recipe"
        )


def _apply_hardware_profile(
    matrix: MatrixCase,
    dgdr_input: dict[str, Any],
    sweeper_input: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved_dgdr = copy.deepcopy(dgdr_input)
    resolved_sweeper = copy.deepcopy(sweeper_input)
    profile = matrix.hardware_profile
    if profile is not None:
        hardware = copy.deepcopy(resolved_dgdr.get("hardware", {}))
        hardware.update(profile.hardware)
        resolved_dgdr["hardware"] = hardware
        if profile.profiler_image:
            resolved_dgdr["image"] = profile.profiler_image
        search_space = resolved_sweeper.setdefault("search_space", {})
        search_space["hardware_sku"] = _default_sweeper_hardware_sku(
            profile.hardware["gpuSku"]
        )
        search_space["gpu_budget"] = profile.hardware["totalGpus"]
    hardware = resolved_dgdr.get("hardware")
    if not isinstance(hardware, dict):
        raise TypeError(f"{matrix.name}: DGDR input must define hardware")
    _validate_matrix_hardware(matrix, hardware)
    return resolved_dgdr, resolved_sweeper


def _single_sweeper_backend(sweeper_input: dict[str, Any]) -> str:
    search_space = sweeper_input.get("search_space")
    if not isinstance(search_space, dict):
        raise TypeError("sweeper.yaml must define search_space")
    backends = search_space.get("backend")
    if not isinstance(backends, list) or len(backends) != 1:
        raise ValueError(
            "comparison cases require exactly one search_space.backend"
        )
    backend = backends[0]
    if not isinstance(backend, str):
        raise TypeError("search_space.backend entries must be strings")
    return backend


def _validate_same_intent(
    matrix: MatrixCase,
    dgdr_input: dict[str, Any],
    sweeper_input: dict[str, Any],
    backend: str,
) -> None:
    search_space = sweeper_input["search_space"]
    hardware = dgdr_input["hardware"]
    expected = {
        "model_name": dgdr_input.get("model"),
        "hardware_sku": _default_sweeper_hardware_sku(hardware["gpuSku"]),
        "gpu_budget": hardware.get("totalGpus"),
    }
    mismatches = [
        f"{field}: DGDR={value!r}, Sweeper={search_space.get(field)!r}"
        for field, value in expected.items()
        if value is None or search_space.get(field) != value
    ]
    if backend != dgdr_input.get("backend", "auto"):
        mismatches.append(
            f"backend: DGDR={dgdr_input.get('backend', 'auto')!r}, "
            f"Sweeper={backend!r}"
        )
    modes = search_space.get("deployment_mode")
    if not isinstance(modes, list) or len(modes) != 1:
        mismatches.append("Sweeper must define one deployment_mode")

    dgdr_workload = dgdr_input.get("workload")
    sweeper_workload = sweeper_input.get("workload")
    if not isinstance(dgdr_workload, dict) or not isinstance(
        sweeper_workload, dict
    ):
        mismatches.append("both inputs must define a workload")
    else:
        for field in ("isl", "osl"):
            if sweeper_workload.get(field) != dgdr_workload.get(field):
                mismatches.append(
                    f"workload.{field}: DGDR={dgdr_workload.get(field)!r}, "
                    f"Sweeper={sweeper_workload.get(field)!r}"
                )
    if matrix.backend != backend:
        mismatches.append(
            f"matrix backend={matrix.backend!r}, inputs backend={backend!r}"
        )
    if modes and matrix.deployment_mode.split()[0] != modes[0]:
        mismatches.append(
            f"matrix mode={matrix.deployment_mode!r}, "
            f"Sweeper mode={modes[0]!r}"
        )
    if mismatches:
        raise ValueError(
            "case inputs describe different core intent:\n  "
            + "\n  ".join(mismatches)
        )


def _derive_runtime_image(profiler_image: str, backend: str) -> str:
    """Use the v1 profiler's published-image convention without eager imports."""
    from dynamo.profiler.utils.profile_common import derive_backend_image

    return derive_backend_image(profiler_image, backend)


def load_case(
    case_path: Path,
    *,
    hardware_profile: HardwareProfile | None = None,
    output_root: Path = _DEFAULT_OUTPUT_ROOT,
) -> ComparisonCase:
    """Load a runnable matrix case."""
    matrix = load_matrix_case(
        case_path,
        hardware_profile=hardware_profile,
        output_root=output_root,
    )
    if not matrix.runnable:
        raise ValueError(
            f"{matrix.name}: Sweeper is unsupported: {matrix.sweeper_reason}"
        )
    dgdr_path = case_path / _DGDR_INPUT
    sweeper_path = case_path / _SWEEPER_INPUT
    missing = [
        path.name for path in (dgdr_path, sweeper_path) if not path.is_file()
    ]
    if missing:
        raise ValueError(
            f"{case_path}: missing runnable input(s): {', '.join(missing)}"
        )
    dgdr_input, sweeper_input = _apply_hardware_profile(
        matrix,
        _read_mapping(dgdr_path),
        _read_mapping(sweeper_path),
    )
    if "spec" in dgdr_input:
        raise ValueError(
            f"{dgdr_path} must contain the profiler spec, not a resource wrapper"
        )
    backend = _single_sweeper_backend(sweeper_input)
    _validate_same_intent(matrix, dgdr_input, sweeper_input, backend)
    image = dgdr_input.get("image")
    if not isinstance(image, str) or not image:
        raise ValueError(f"{dgdr_path}: image is required")
    hardware = dgdr_input["hardware"]
    num_gpus_per_node = hardware.get("numGpusPerNode")
    if not isinstance(num_gpus_per_node, int):
        raise TypeError(
            f"{dgdr_path}: hardware.numGpusPerNode is required"
        )
    runtime_version_override = dgdr_input.get("runtimeVersionOverride")
    if runtime_version_override is not None and not isinstance(
        runtime_version_override, str
    ):
        raise TypeError(f"{dgdr_path}: runtimeVersionOverride must be a string")
    return ComparisonCase(
        matrix=matrix,
        dgdr_path=dgdr_path,
        sweeper_path=sweeper_path,
        dgdr_input=dgdr_input,
        sweeper_input=sweeper_input,
        generation_options=DGDGenerationOptions(
            runtime_image=_derive_runtime_image(image, backend),
            runtime_version_override=runtime_version_override,
            num_gpus_per_node=num_gpus_per_node,
        ),
    )


def _write_resolved_inputs(case: ComparisonCase) -> None:
    case.generated_dir.mkdir(parents=True, exist_ok=True)
    replace_text(
        case.resolved_dgdr_path,
        yaml.safe_dump(case.dgdr_input, sort_keys=False),
    )
    replace_text(
        case.resolved_sweeper_path,
        yaml.safe_dump(case.sweeper_input, sort_keys=False),
    )


def _clear_previous_outputs(output_dir: Path) -> None:
    filenames = {
        "resolved-dgdr-v1beta1.yaml",
        "resolved-sweeper.yaml",
        "dgdr-v1beta1-dgd.yaml",
        "sweeper-candidate.yaml",
        "report.json",
        "report.md",
    }
    filenames.update(
        f"sweeper-{renderer}-{suffix}"
        for renderer in _RENDERERS
        for suffix in ("dgd.yaml", "error.txt")
    )
    for filename in filenames:
        (output_dir / filename).unlink(missing_ok=True)
    cluster_results_dir = output_dir / "cluster-results"
    if cluster_results_dir.is_dir():
        for path in cluster_results_dir.glob("*.json"):
            path.unlink()
        cluster_results_dir.rmdir()


def _cache_environment(case: ComparisonCase) -> dict[str, str]:
    return {
        "HF_HOME": str(case.cache_dir / "huggingface"),
        "MPLCONFIGDIR": str(case.cache_dir / "matplotlib"),
        "XDG_CACHE_HOME": str(case.cache_dir),
    }


@contextmanager
def _case_environment(case: ComparisonCase):
    overrides = _cache_environment(case)
    previous = {name: os.environ.get(name) for name in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_v1_profiler(case: ComparisonCase) -> None:
    output_path = case.generated_dir / "dgdr-v1beta1-dgd.yaml"
    with tempfile.TemporaryDirectory(
        dir=case.generated_dir, prefix=".dgdr-v1beta1-"
    ) as temporary_dir:
        command = [
            sys.executable,
            "-m",
            "dynamo.profiler",
            "--config",
            str(case.resolved_dgdr_path),
            "--output-dir",
            temporary_dir,
        ]
        environment = os.environ.copy()
        environment.update(_cache_environment(case))
        environment["DGDR_NAME"] = case.name
        print(f"[{case.name}] existing profiler: {shlex.join(command)}")
        subprocess.run(command, check=True, env=environment)
        final_config = Path(temporary_dir) / "final_config.yaml"
        if not final_config.is_file():
            raise RuntimeError(
                f"profiler succeeded without writing {final_config}"
            )
        replace_text(output_path, final_config.read_text())


def _candidate_document(candidate: Any) -> dict[str, Any]:
    if hasattr(candidate, "model_dump"):
        value = candidate.model_dump(mode="json")
        if isinstance(value, dict):
            return value
    return {
        "config": candidate.config,
        "used_gpus": candidate.used_gpus,
        "score": candidate.score,
        "metrics": candidate.metrics,
        "objectives": candidate.objectives,
    }


def _best_scalar_candidate(candidates: list[Any]) -> Any:
    return max(
        candidates, key=lambda candidate: (candidate.score, -candidate.used_gpus)
    )


def _phase(status: str, error: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"status": status}
    if error:
        result["error"] = error
    return result


def _empty_phases() -> dict[str, dict[str, Any]]:
    return {name: _phase("not-run") for name in _GENERATION_PHASES}


def run_case(case: ComparisonCase) -> dict[str, dict[str, Any]]:
    """Run independent generation phases and retain diagnostics for deployment."""
    print(f"[{case.name}] diagnostics: {case.generated_dir}")
    _clear_previous_outputs(case.generated_dir)
    _write_resolved_inputs(case)
    phases = _empty_phases()
    with _case_environment(case):
        try:
            _run_v1_profiler(case)
            phases["existing-profiler-generation"] = _phase("passed")
        except (
            OSError,
            RuntimeError,
            subprocess.CalledProcessError,
            TypeError,
            ValueError,
        ) as exc:
            phases["existing-profiler-generation"] = _phase("failed", str(exc))

        candidate = None
        config = None
        try:
            config = load_sweep_config(case.resolved_sweeper_path)
            if config.goal.is_pareto:
                raise ValueError("comparison cases require a scalar goal")
            result = run_sweep(config)
            if not result.candidates:
                raise RuntimeError("Sweeper returned no feasible candidate")
            candidate = _best_scalar_candidate(result.candidates)
            replace_text(
                case.generated_dir / "sweeper-candidate.yaml",
                yaml.safe_dump(_candidate_document(candidate), sort_keys=False),
            )
            phases["sweeper-search"] = _phase("passed")
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            phases["sweeper-search"] = _phase("failed", str(exc))

        if candidate is not None and config is not None:
            for renderer in _RENDERERS:
                phase_name = f"sweeper-{renderer}-materialization"
                if (
                    renderer == "direct"
                    and case.matrix.direct_renderer_status == "unsupported"
                ):
                    phases[phase_name] = _phase(
                        "unsupported",
                        case.matrix.direct_renderer_reason,
                    )
                    continue
                try:
                    rendered = render_dgd(
                        candidate,
                        config.workload,
                        case.generation_options,
                        dgd_name=case.name,
                        renderer=renderer,
                    )
                    replace_text(
                        case.generated_dir / f"sweeper-{renderer}-dgd.yaml",
                        rendered,
                    )
                    phases[phase_name] = _phase("passed")
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    replace_text(
                        case.generated_dir / f"sweeper-{renderer}-error.txt",
                        f"{exc}\n",
                    )
                    phases[phase_name] = _phase("failed", str(exc))
    return phases


def _git_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = os.environ.get("DYNAMO_COMMIT_SHA")
        if revision:
            return revision
        raise RuntimeError(
            "cannot determine the tested revision from git or DYNAMO_COMMIT_SHA"
        )


def _package_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _overall_status(phases: dict[str, dict[str, Any]]) -> str:
    statuses = [result["status"] for result in phases.values()]
    if "failed" in statuses:
        return "failed"
    if "passed" in statuses:
        return "passed"
    if "unsupported" in statuses:
        return "unsupported"
    if "not-applicable" in statuses:
        return "not-applicable"
    return "not-run"


def eligible_cluster_variants(
    report: dict[str, Any], variants: list[str]
) -> list[str]:
    """Return reference or successfully generated variants for deployment."""
    if report.get("status") in {"unsupported", "not-applicable", "not-run"}:
        return []
    phase_names = {
        "dgdr-v1beta1": "existing-profiler-generation",
        "sweeper-aic": "sweeper-aic-materialization",
        "sweeper-direct": "sweeper-direct-materialization",
    }
    return [
        variant
        for variant in variants
        if variant == "reference"
        or report["phases"][phase_names[variant]]["status"] == "passed"
    ]


def compatible_gpu_count(
    gpu_skus: tuple[str, ...], inventory: dict[str, Any]
) -> int:
    """Count GPUs whose Kubernetes product label matches a matrix row."""
    products = inventory.get("gpuProducts")
    if not isinstance(products, dict):
        return 0
    return sum(
        product_inventory["gpus"]
        for product, product_inventory in products.items()
        if _gpu_family(product) in gpu_skus
    )


def _report_document(
    matrix: MatrixCase,
    *,
    tested_by: str,
    started_at: datetime,
    finished_at: datetime,
    phases: dict[str, dict[str, Any]],
    resolved_hardware: dict[str, Any] | None,
) -> dict[str, Any]:
    recipe_path = _REPOSITORY_ROOT / matrix.recipe_source
    return {
        "schemaVersion": 2,
        "scope": "offline-generation",
        "case": matrix.name,
        "description": matrix.description,
        "status": _overall_status(phases),
        "testedBy": tested_by,
        "startedAt": started_at.isoformat(),
        "finishedAt": finished_at.isoformat(),
        "revision": _git_revision(),
        "software": {
            "aisimulate": _package_version("aisimulate"),
            "ai-dynamo": _package_version("ai-dynamo"),
            "dynamo-planner": _package_version("dynamo-planner"),
        },
        "intent": {
            "model": matrix.model,
            "backend": matrix.backend,
            "deploymentMode": matrix.deployment_mode,
        },
        "expectedHardware": {
            "gpuCount": matrix.gpu_count,
            "gpuSkus": list(matrix.gpu_skus),
        },
        "hardwareProfile": (
            matrix.hardware_profile.name
            if matrix.hardware_profile
            else "case baseline"
        ),
        "environment": (
            matrix.hardware_profile.metadata
            if matrix.hardware_profile and matrix.hardware_profile.metadata
            else {}
        ),
        "hardware": resolved_hardware,
        "recipe": {
            "source": matrix.recipe_source,
            "present": recipe_path.exists(),
        },
        "sweeperSupport": {
            "status": matrix.sweeper_status,
            "reason": matrix.sweeper_reason,
            "directRenderer": {
                "status": matrix.direct_renderer_status,
                "reason": matrix.direct_renderer_reason,
            },
        },
        "phases": phases,
        "command": shlex.join([sys.executable, *sys.argv]),
    }


def _markdown_report(report: dict[str, Any]) -> str:
    intent = report["intent"]
    expected = report["expectedHardware"]
    lines = [
        f"# DGDR and Sweeper result: {report['case']}",
        "",
        "## Result",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Status | `{report['status']}` |",
        f"| Scope | `{report['scope']}` |",
        f"| Tested by | {report['testedBy']} |",
        f"| Revision | `{report['revision']}` |",
        f"| Model | `{intent['model']}` |",
        f"| Backend | `{intent['backend']}` |",
        f"| Deployment mode | `{intent['deploymentMode']}` |",
        f"| Recipe GPUs | {expected['gpuCount']} |",
        f"| Compatible GPU SKUs | {', '.join(expected['gpuSkus'])} |",
        f"| Hardware profile | `{report['hardwareProfile']}` |",
        f"| Recipe | `{report['recipe']['source']}` |",
        "",
        "## Phase Status",
        "",
        "| Phase | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for name, result in report["phases"].items():
        detail = str(result.get("error", "")).replace("\n", " ")
        lines.append(f"| `{name}` | `{result['status']}` | {detail} |")
    cluster_validation = report.get("clusterValidation")
    if cluster_validation:
        lines.extend(
            [
                "",
                "## Cluster Validation",
                "",
                "| Variant | Status | Duration (seconds) |",
                "| --- | --- | ---: |",
            ]
        )
        lines.extend(
            f"| `{variant}` | `{result['status']}` | "
            f"{result['durationSeconds']:.2f} |"
            for variant, result in sorted(
                cluster_validation["variants"].items()
            )
        )
        lines.extend(
            [
                "",
                "```yaml",
                yaml.safe_dump(
                    cluster_validation.get("inventory", {}), sort_keys=True
                ).rstrip(),
                "```",
            ]
        )
    if report["sweeperSupport"]["reason"]:
        lines.extend(
            [
                "",
                "## Support Status",
                "",
                report["sweeperSupport"]["reason"],
            ]
        )
    lines.extend(
        [
            "",
            "## Environment",
            "",
            "| Package | Version |",
            "| --- | --- |",
        ]
    )
    lines.extend(
        f"| `{package}` | `{version}` |"
        for package, version in report["software"].items()
    )
    lines.append("")
    return "\n".join(lines)


def write_report(
    matrix: MatrixCase,
    *,
    tested_by: str,
    started_at: datetime,
    finished_at: datetime,
    phases: dict[str, dict[str, Any]],
    resolved_hardware: dict[str, Any] | None,
) -> None:
    """Write the durable phase-status result beside temporary diagnostics."""
    matrix.output_dir.mkdir(parents=True, exist_ok=True)
    report = _report_document(
        matrix,
        tested_by=tested_by,
        started_at=started_at,
        finished_at=finished_at,
        phases=phases,
        resolved_hardware=resolved_hardware,
    )
    replace_text(
        matrix.report_path,
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    replace_text(matrix.output_dir / "report.md", _markdown_report(report))


def record_cluster_result(
    output_dir: Path,
    *,
    variant: str,
    status: str,
    duration_seconds: float,
    error: str | None,
    inventory: dict[str, Any],
) -> None:
    """Add one live deployment result to an existing phase-status report."""
    report_path = output_dir / "report.json"
    if not report_path.is_file():
        raise ValueError(
            f"{report_path} does not exist; run generation with --report first"
        )
    cluster_results_dir = output_dir / "cluster-results"
    cluster_results_dir.mkdir(parents=True, exist_ok=True)
    replace_text(
        cluster_results_dir / f"{variant}.json",
        json.dumps(
            {
                "status": status,
                "durationSeconds": duration_seconds,
                "error": error,
                "finishedAt": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    report = json.loads(report_path.read_text())
    cluster_validation = report.setdefault(
        "clusterValidation",
        {"inventory": inventory, "variants": {}},
    )
    cluster_validation["inventory"] = inventory
    cluster_validation["variants"] = {
        path.stem: json.loads(path.read_text())
        for path in sorted(cluster_results_dir.glob("*.json"))
    }
    report.setdefault("generationStatus", report["status"])
    report["status"] = (
        "failed"
        if any(
            result["status"] == "failed"
            for result in cluster_validation["variants"].values()
        )
        else report["generationStatus"]
    )
    report["scope"] = "cluster-validation"
    replace_text(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    replace_text(output_dir / "report.md", _markdown_report(report))


def _unsupported_phases(reason: str) -> dict[str, dict[str, Any]]:
    phases = _empty_phases()
    phases["sweeper-search"] = _phase("unsupported", reason)
    phases["sweeper-aic-materialization"] = _phase("unsupported", reason)
    phases["sweeper-direct-materialization"] = _phase("unsupported", reason)
    return phases


def _not_applicable_phases(reason: str) -> dict[str, dict[str, Any]]:
    return {
        name: _phase("not-applicable", reason) for name in _GENERATION_PHASES
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the issue #8469 recipe matrix through DGDR and Sweeper"
    )
    parser.add_argument(
        "cases",
        nargs="*",
        help="case directory names (default: every matrix row)",
    )
    parser.add_argument(
        "--hardware-profile",
        type=Path,
        help="deployment budget and optional image overrides",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_DEFAULT_OUTPUT_ROOT,
        help=f"diagnostic and report root (default: {_DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="write report.json and report.md for every selected matrix row",
    )
    parser.add_argument(
        "--tested-by",
        default=os.environ.get("GITHUB_ACTOR", "not recorded"),
        help="person or CI identity recorded in reports",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        hardware_profile = (
            load_hardware_profile(args.hardware_profile)
            if args.hardware_profile
            else None
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"sweeper comparison: error: {exc}", file=sys.stderr)
        return 2
    names = args.cases or sorted(
        path.name for path in _CASES_ROOT.iterdir() if path.is_dir()
    )
    failures = []
    for name in names:
        if Path(name).name != name or name in {".", ".."}:
            failures.append(f"invalid case name: {name!r}")
            continue
        started_at = datetime.now(timezone.utc)
        try:
            matrix = load_matrix_case(
                _CASES_ROOT / name,
                hardware_profile=hardware_profile,
                output_root=args.output_dir,
            )
        except (OSError, TypeError, ValueError) as exc:
            failures.append(f"{name}: {exc}")
            continue

        _clear_previous_outputs(matrix.output_dir)
        resolved_hardware = (
            copy.deepcopy(hardware_profile.hardware)
            if hardware_profile
            else None
        )
        if not matrix.runnable:
            phases = _unsupported_phases(matrix.sweeper_reason or "unsupported")
        else:
            try:
                case = load_case(
                    matrix.path,
                    hardware_profile=hardware_profile,
                    output_root=args.output_dir,
                )
                resolved_hardware = copy.deepcopy(case.dgdr_input["hardware"])
                phases = run_case(case)
            except IncompatibleHardwareError as exc:
                phases = _not_applicable_phases(str(exc))
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                phases = _empty_phases()
                phases["existing-profiler-generation"] = _phase(
                    "failed", str(exc)
                )
        status = _overall_status(phases)
        print(f"[{name}] {status}")
        if status == "failed":
            failures.append(f"{name}: one or more required phases failed")
        if args.report:
            write_report(
                matrix,
                tested_by=args.tested_by,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
                phases=phases,
                resolved_hardware=resolved_hardware,
            )
    if failures:
        print("sweeper comparison failures:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
