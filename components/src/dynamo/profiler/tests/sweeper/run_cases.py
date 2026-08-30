# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate comparable DGDs from conventional v1beta1 and Sweeper case inputs."""

from __future__ import annotations

import argparse
import copy
import hashlib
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
_REFERENCE_DGD = "recipe-dgd.yaml"
_RENDERERS = ("aic", "direct")
_HARDWARE_FIELDS = {
    "gpuSku",
    "interconnect",
    "numGpusPerNode",
    "rdma",
    "totalGpus",
    "vramMb",
}


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware and image values supplied by the environment running the case."""

    name: str
    hardware: dict[str, Any]
    profiler_image: str | None = None
    sweeper_hardware_sku: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ComparisonCase:
    """One convention-based comparison case."""

    name: str
    path: Path
    dgdr_path: Path
    sweeper_path: Path
    reference_path: Path
    metadata: dict[str, Any]
    dgdr_input: dict[str, Any]
    sweeper_input: dict[str, Any]
    generation_options: DGDGenerationOptions
    output_dir: Path
    hardware_profile: HardwareProfile | None

    @property
    def generated_dir(self) -> Path:
        return self.output_dir

    @property
    def cache_dir(self) -> Path:
        return self.generated_dir / ".cache"

    @property
    def resolved_dgdr_path(self) -> Path:
        return self.generated_dir / "resolved-dgdr-v1beta1.yaml"

    @property
    def resolved_sweeper_path(self) -> Path:
        return self.generated_dir / "resolved-sweeper.yaml"

    @property
    def resolved_reference_path(self) -> Path:
        return self.generated_dir / "reference-dgd.yaml"

    @property
    def reference_resources_path(self) -> Path:
        return self.generated_dir / "reference-resources.yaml"


def _read_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain one YAML mapping")
    return value


def load_hardware_profile(path: Path) -> HardwareProfile:
    """Load the hardware supplied by the cluster owner running the cases."""
    value = _read_mapping(path)
    name = value.get("name")
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"{path}: name must be a non-empty string")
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
    sweeper_hardware_sku = value.get("sweeperHardwareSku")
    if sweeper_hardware_sku is not None and (
        not isinstance(sweeper_hardware_sku, str) or not sweeper_hardware_sku
    ):
        raise TypeError(f"{path}: sweeperHardwareSku must be a non-empty string")
    metadata = value.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError(f"{path}: metadata must be a mapping")
    return HardwareProfile(
        name=name.strip(),
        hardware=copy.deepcopy(hardware),
        profiler_image=profiler_image,
        sweeper_hardware_sku=sweeper_hardware_sku,
        metadata=copy.deepcopy(metadata),
    )


def _apply_hardware_profile(
    dgdr_input: dict[str, Any],
    sweeper_input: dict[str, Any],
    profile: HardwareProfile | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved_dgdr = copy.deepcopy(dgdr_input)
    resolved_sweeper = copy.deepcopy(sweeper_input)
    if profile is None:
        return resolved_dgdr, resolved_sweeper

    hardware = copy.deepcopy(resolved_dgdr.get("hardware", {}))
    hardware.update(profile.hardware)
    resolved_dgdr["hardware"] = hardware
    if profile.profiler_image:
        resolved_dgdr["image"] = profile.profiler_image
    search_space = resolved_sweeper.setdefault("search_space", {})
    search_space["hardware_sku"] = (
        profile.sweeper_hardware_sku
        or _default_sweeper_hardware_sku(profile.hardware["gpuSku"])
    )
    search_space["gpu_budget"] = profile.hardware["totalGpus"]
    return resolved_dgdr, resolved_sweeper


def _single_sweeper_backend(sweeper_input: dict[str, Any]) -> str:
    search_space = sweeper_input.get("search_space")
    if not isinstance(search_space, dict):
        raise TypeError("sweeper.yaml must define search_space")
    backends = search_space.get("backend")
    if not isinstance(backends, list) or len(backends) != 1:
        raise ValueError(
            "comparison cases require exactly one search_space.backend so the "
            "DGDR runtime image is unambiguous"
        )
    backend = backends[0]
    if not isinstance(backend, str):
        raise TypeError("search_space.backend entries must be strings")
    return backend


def _default_sweeper_hardware_sku(dgdr_hardware_sku: str) -> str:
    return {"gb200_sxm": "gb200"}.get(dgdr_hardware_sku, dgdr_hardware_sku)


def _derive_runtime_image(profiler_image: str, backend: str) -> str:
    """Use the v1 profiler's published-image convention without loading it eagerly."""
    from dynamo.profiler.utils.profile_common import derive_backend_image

    return derive_backend_image(profiler_image, backend)


def _validate_same_intent(
    dgdr_input: dict[str, Any], sweeper_input: dict[str, Any], backend: str
) -> None:
    search_space = sweeper_input["search_space"]
    hardware = dgdr_input.get("hardware")
    if not isinstance(hardware, dict):
        hardware = {}
    expected = {
        "model_name": dgdr_input.get("model"),
        "hardware_sku": _default_sweeper_hardware_sku(hardware.get("gpuSku", "")),
        "gpu_budget": hardware.get("totalGpus"),
    }
    mismatches = [
        f"{field}: DGDR={value!r}, Sweeper={search_space.get(field)!r}"
        for field, value in expected.items()
        if value is None or search_space.get(field) != value
    ]
    dgdr_backend = dgdr_input.get("backend", "auto")
    if backend != dgdr_backend:
        mismatches.append(f"backend: DGDR={dgdr_backend!r}, Sweeper={backend!r}")

    dgdr_workload = dgdr_input.get("workload")
    sweeper_workload = sweeper_input.get("workload")
    if not isinstance(sweeper_workload, dict):
        mismatches.append("workload: Sweeper input does not define a mapping")
    elif not isinstance(dgdr_workload, dict):
        mismatches.append("workload: DGDR input does not define a workload")
    else:
        for field in ("isl", "osl"):
            dgdr_value = dgdr_workload.get(field)
            if sweeper_workload.get(field) != dgdr_value:
                mismatches.append(
                    f"workload.{field}: DGDR={dgdr_value!r}, "
                    f"Sweeper={sweeper_workload.get(field)!r}"
                )

    if mismatches:
        raise ValueError(
            "case inputs describe different core intent:\n  " + "\n  ".join(mismatches)
        )


def _reference_source_path(case_path: Path, metadata: dict[str, Any]) -> Path:
    reference = metadata.get("reference")
    if not isinstance(reference, dict):
        raise TypeError(f"{case_path / _CASE_METADATA}: reference must be a mapping")
    source = reference.get("source")
    if not isinstance(source, str) or not source:
        raise ValueError(
            f"{case_path / _CASE_METADATA}: reference.source must be a repository path"
        )
    source_path = (_REPOSITORY_ROOT / source).resolve()
    try:
        source_path.relative_to(_REPOSITORY_ROOT)
    except ValueError as error:
        raise ValueError(
            f"{case_path / _CASE_METADATA}: reference.source escapes the repository"
        ) from error
    if not source_path.is_file():
        raise ValueError(
            f"{case_path / _CASE_METADATA}: reference source does not exist: {source}"
        )
    revision = reference.get("revision")
    if not isinstance(revision, str) or not revision:
        raise ValueError(
            f"{case_path / _CASE_METADATA}: reference.revision must be a commit"
        )
    return source_path


def sync_reference_snapshot(case_path: Path) -> None:
    """Refresh a case's committed recipe snapshot from its declared source."""
    metadata_path = case_path / _CASE_METADATA
    metadata = _read_mapping(metadata_path)
    source_path = _reference_source_path(case_path, metadata)
    replace_text(case_path / _REFERENCE_DGD, source_path.read_text())
    metadata["reference"]["revision"] = _git_revision()
    replace_text(metadata_path, yaml.safe_dump(metadata, sort_keys=False))


def _validate_reference(
    case_path: Path, metadata: dict[str, Any], reference_path: Path
) -> None:
    source_path = _reference_source_path(case_path, metadata)
    if not reference_path.is_file():
        raise ValueError(f"{case_path}: missing conventional input: {_REFERENCE_DGD}")
    source_documents = list(yaml.safe_load_all(source_path.read_text()))
    reference_documents = list(yaml.safe_load_all(reference_path.read_text()))
    if source_documents != reference_documents:
        source = source_path.relative_to(_REPOSITORY_ROOT)
        raise ValueError(
            f"{reference_path} has drifted from its source recipe {source}; "
            "refresh the snapshot and reference revision together"
        )
    source = metadata["reference"]["source"]
    revision = metadata["reference"]["revision"]
    result = subprocess.run(
        ["git", "show", f"{revision}:{source}"],
        cwd=_REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(
            f"{case_path / _CASE_METADATA}: cannot read {source} at {revision}: "
            f"{result.stderr.strip()}"
        )
    if list(yaml.safe_load_all(result.stdout)) != reference_documents:
        raise ValueError(
            f"{reference_path} does not match {source} at declared revision {revision}"
        )


def load_case(
    case_path: Path,
    *,
    hardware_profile: HardwareProfile | None = None,
    output_root: Path = _DEFAULT_OUTPUT_ROOT,
) -> ComparisonCase:
    """Load one case using only its directory name and conventional files."""
    metadata_path = case_path / _CASE_METADATA
    dgdr_path = case_path / _DGDR_INPUT
    sweeper_path = case_path / _SWEEPER_INPUT
    reference_path = case_path / _REFERENCE_DGD
    missing = [
        path.name
        for path in (metadata_path, dgdr_path, sweeper_path, reference_path)
        if not path.is_file()
    ]
    if missing:
        raise ValueError(
            f"{case_path}: missing conventional input(s): {', '.join(missing)}"
        )

    metadata = _read_mapping(metadata_path)
    _validate_reference(case_path, metadata, reference_path)
    dgdr_input, sweeper_input = _apply_hardware_profile(
        _read_mapping(dgdr_path),
        _read_mapping(sweeper_path),
        hardware_profile,
    )
    if "spec" in dgdr_input:
        raise ValueError(
            f"{dgdr_path} must contain the v1beta1 spec passed to the profiler, "
            "not a Kubernetes resource wrapper"
        )
    backend = _single_sweeper_backend(sweeper_input)
    _validate_same_intent(dgdr_input, sweeper_input, backend)

    image = dgdr_input.get("image")
    if not isinstance(image, str) or not image:
        raise ValueError(
            f"{dgdr_path}: image is required to derive the DGD runtime image"
        )
    hardware = dgdr_input.get("hardware")
    num_gpus_per_node = (
        hardware.get("numGpusPerNode") if isinstance(hardware, dict) else None
    )
    if not isinstance(num_gpus_per_node, int):
        raise TypeError(
            f"{dgdr_path}: hardware.numGpusPerNode is required for DGD generation"
        )
    runtime_version_override = dgdr_input.get("runtimeVersionOverride")
    if runtime_version_override is not None and not isinstance(
        runtime_version_override, str
    ):
        raise TypeError(f"{dgdr_path}: runtimeVersionOverride must be a string")

    return ComparisonCase(
        name=case_path.name,
        path=case_path,
        dgdr_path=dgdr_path,
        sweeper_path=sweeper_path,
        reference_path=reference_path,
        metadata=metadata,
        dgdr_input=dgdr_input,
        sweeper_input=sweeper_input,
        generation_options=DGDGenerationOptions(
            runtime_image=_derive_runtime_image(image, backend),
            runtime_version_override=runtime_version_override,
            num_gpus_per_node=num_gpus_per_node,
        ),
        output_dir=output_root / case_path.name,
        hardware_profile=hardware_profile,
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
    documents = [
        document
        for document in yaml.safe_load_all(case.reference_path.read_text())
        if document
    ]
    reference_dgds = [
        document
        for document in documents
        if document.get("kind") == "DynamoGraphDeployment"
    ]
    if len(reference_dgds) != 1:
        raise ValueError(
            f"{case.reference_path} must contain exactly one DynamoGraphDeployment"
        )
    replace_text(
        case.resolved_reference_path,
        yaml.safe_dump(reference_dgds[0], sort_keys=False),
    )
    resources = [
        document
        for document in documents
        if document.get("kind") != "DynamoGraphDeployment"
    ]
    if resources:
        replace_text(
            case.reference_resources_path,
            yaml.safe_dump_all(resources, sort_keys=False),
        )
    else:
        case.reference_resources_path.unlink(missing_ok=True)


def _clear_previous_outputs(case: ComparisonCase) -> None:
    filenames = {
        "resolved-dgdr-v1beta1.yaml",
        "resolved-sweeper.yaml",
        "reference-dgd.yaml",
        "reference-resources.yaml",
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
        (case.generated_dir / filename).unlink(missing_ok=True)
    cluster_results_dir = case.generated_dir / "cluster-results"
    if cluster_results_dir.is_dir():
        for path in cluster_results_dir.glob("*.json"):
            path.unlink()
        cluster_results_dir.rmdir()


def _run_v1_profiler(case: ComparisonCase) -> None:
    case.generated_dir.mkdir(parents=True, exist_ok=True)
    output_path = case.generated_dir / "dgdr-v1beta1-dgd.yaml"
    output_path.unlink(missing_ok=True)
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
        print(f"[{case.name}] v1beta1: {shlex.join(command)}", flush=True)
        subprocess.run(command, check=True, env=environment)

        final_config = Path(temporary_dir) / "final_config.yaml"
        if not final_config.is_file():
            raise RuntimeError(
                f"v1beta1 profiler succeeded without writing {final_config}"
            )
        replace_text(
            output_path,
            final_config.read_text(),
        )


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


def _run_sweeper_renderers(case: ComparisonCase) -> None:
    config = load_sweep_config(case.resolved_sweeper_path)
    if config.goal.is_pareto:
        raise ValueError(
            f"{case.resolved_sweeper_path}: comparison cases currently require a scalar goal"
        )

    print(f"[{case.name}] sweeper: {case.resolved_sweeper_path}", flush=True)
    result = run_sweep(config)
    if not result.candidates:
        raise RuntimeError("Sweeper returned no feasible candidate")
    candidate = _best_scalar_candidate(result.candidates)
    candidate_path = case.generated_dir / "sweeper-candidate.yaml"
    candidate_path.unlink(missing_ok=True)
    replace_text(
        candidate_path,
        yaml.safe_dump(_candidate_document(candidate), sort_keys=False),
    )

    failures = []
    for renderer in _RENDERERS:
        output_path = case.generated_dir / f"sweeper-{renderer}-dgd.yaml"
        error_path = case.generated_dir / f"sweeper-{renderer}-error.txt"
        output_path.unlink(missing_ok=True)
        error_path.unlink(missing_ok=True)
        print(f"[{case.name}] renderer: {renderer}", flush=True)
        try:
            rendered = render_dgd(
                candidate,
                config.workload,
                case.generation_options,
                dgd_name=case.name,
                renderer=renderer,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            failures.append(f"{renderer}: {exc}")
            replace_text(error_path, f"{exc}\n")
            print(f"[{case.name}] renderer failed: {renderer}: {exc}", file=sys.stderr)
            continue
        replace_text(
            output_path,
            rendered,
        )
    if failures:
        raise RuntimeError("renderer(s) failed:\n  " + "\n  ".join(failures))


def run_case(case: ComparisonCase) -> None:
    """Generate v1beta1, Sweeper-AIC, and Sweeper-direct DGDs for one case."""
    print(f"[{case.name}] output: {case.generated_dir}", flush=True)
    _clear_previous_outputs(case)
    _write_resolved_inputs(case)
    with _case_environment(case):
        _run_v1_profiler(case)
        _run_sweeper_renderers(case)


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=_REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _package_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _artifact_record(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": path.name, "present": False}
    content = path.read_bytes()
    return {
        "path": path.name,
        "present": True,
        "sha256": hashlib.sha256(content).hexdigest(),
        "sizeBytes": len(content),
    }


def _report_document(
    case: ComparisonCase,
    *,
    tested_by: str,
    started_at: datetime,
    finished_at: datetime,
    error: str | None,
) -> dict[str, Any]:
    search_space = case.sweeper_input["search_space"]
    candidate_path = case.generated_dir / "sweeper-candidate.yaml"
    candidate = _read_mapping(candidate_path) if candidate_path.is_file() else None
    artifacts = [
        case.resolved_dgdr_path,
        case.resolved_sweeper_path,
        case.resolved_reference_path,
        case.reference_resources_path,
        case.generated_dir / "dgdr-v1beta1-dgd.yaml",
        candidate_path,
        *[
            case.generated_dir / f"sweeper-{renderer}-{suffix}"
            for renderer in _RENDERERS
            for suffix in ("dgd.yaml", "error.txt")
        ],
    ]
    return {
        "schemaVersion": 1,
        "scope": "offline-generation",
        "case": case.name,
        "description": case.metadata.get("description", ""),
        "status": "failed" if error else "passed",
        "error": error,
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
            "model": search_space.get("model_name"),
            "backend": search_space.get("backend"),
            "deploymentMode": search_space.get("deployment_mode"),
            "workload": case.sweeper_input.get("workload"),
        },
        "hardwareProfile": (
            case.hardware_profile.name if case.hardware_profile else "case baseline"
        ),
        "environment": (
            case.hardware_profile.metadata
            if case.hardware_profile and case.hardware_profile.metadata
            else {}
        ),
        "hardware": case.dgdr_input.get("hardware"),
        "reference": case.metadata.get("reference"),
        "candidate": candidate,
        "command": shlex.join([sys.executable, *sys.argv]),
        "artifacts": [_artifact_record(path) for path in artifacts],
    }


def _markdown_report(report: dict[str, Any]) -> str:
    status = str(report["status"]).upper()
    hardware = report["hardware"] or {}
    intent = report["intent"]
    backend = ", ".join(intent["backend"] or [])
    deployment_mode = ", ".join(intent["deploymentMode"] or [])
    lines = [
        f"# Sweeper comparison result: {report['case']}",
        "",
        "## Result",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Status | {status} |",
        f"| Scope | `{report['scope']}` |",
        f"| Tested by | {report['testedBy']} |",
        f"| Revision | `{report['revision']}` |",
        f"| Started | {report['startedAt']} |",
        f"| Finished | {report['finishedAt']} |",
        f"| Model | `{intent['model']}` |",
        f"| Backend | `{backend}` |",
        f"| Deployment mode | `{deployment_mode}` |",
        f"| Hardware profile | `{report['hardwareProfile']}` |",
        f"| GPU SKU | `{hardware.get('gpuSku', 'not recorded')}` |",
        f"| GPU budget | {hardware.get('totalGpus', 'not recorded')} |",
        f"| GPUs per node | {hardware.get('numGpusPerNode', 'not recorded')} |",
        f"| Command | `{report['command']}` |",
        "",
        "## Software",
        "",
        "| Package | Version |",
        "| --- | --- |",
    ]
    lines.extend(
        f"| `{package}` | `{version}` |"
        for package, version in report["software"].items()
    )
    if report["scope"] == "offline-generation":
        lines[2:2] = [
            "> [!NOTE]",
            "> This report covers offline profiler and Sweeper generation. It does not prove that",
            "> a generated DynamoGraphDeployment was deployed or served inference on the cluster.",
            "",
        ]
    if report["candidate"]:
        candidate = report["candidate"]
        lines.extend(
            [
                "",
                "## Selected Candidate",
                "",
                "| Field | Value |",
                "| --- | --- |",
                f"| Score | `{candidate.get('score', 'not recorded')}` |",
                f"| Used GPUs | `{candidate.get('used_gpus', 'not recorded')}` |",
                "",
                "```yaml",
                yaml.safe_dump(candidate.get("metrics", {}), sort_keys=True).rstrip(),
                "```",
            ]
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "| Artifact | Present | SHA-256 |",
            "| --- | --- | --- |",
        ]
    )
    lines.extend(
        "| `{path}` | {present} | {digest} |".format(
            path=artifact["path"],
            present="yes" if artifact["present"] else "no",
            digest=f"`{artifact['sha256']}`" if artifact["present"] else "",
        )
        for artifact in report["artifacts"]
    )
    if report["error"]:
        lines.extend(["", "## Error", "", "```text", report["error"], "```"])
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
            f"| `{variant}` | {result['status']} | {result['durationSeconds']:.2f} |"
            for variant, result in sorted(cluster_validation["variants"].items())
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
    lines.extend(
        [
            "",
            "## Reference",
            "",
            f"- Source: `{report['reference']['source']}`",
            f"- Revision: `{report['reference']['revision']}`",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(
    case: ComparisonCase,
    *,
    tested_by: str,
    started_at: datetime,
    finished_at: datetime,
    error: str | None,
) -> None:
    """Write machine-readable and reviewable reports beside generated artifacts."""
    report = _report_document(
        case,
        tested_by=tested_by,
        started_at=started_at,
        finished_at=finished_at,
        error=error,
    )
    replace_text(
        case.generated_dir / "report.json",
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    replace_text(case.generated_dir / "report.md", _markdown_report(report))


def record_cluster_result(
    output_dir: Path,
    *,
    variant: str,
    status: str,
    duration_seconds: float,
    error: str | None,
    inventory: dict[str, Any],
) -> None:
    """Append one live deployment result to an existing generation report."""
    report_path = output_dir / "report.json"
    if not report_path.is_file():
        raise ValueError(
            f"{report_path} does not exist; run the comparison with --report first"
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
    if not isinstance(report, dict):
        raise TypeError(f"{report_path} must contain one JSON object")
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate DGDs for manual v1beta1/Sweeper renderer comparison"
    )
    parser.add_argument(
        "cases",
        nargs="*",
        help="case directory names (default: every case)",
    )
    parser.add_argument(
        "--hardware-profile",
        type=Path,
        help="YAML hardware and optional profiler-image overrides for this run",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_DEFAULT_OUTPUT_ROOT,
        help=f"output root (default: {_DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="write report.json and report.md for every attempted case",
    )
    parser.add_argument(
        "--tested-by",
        default=os.environ.get("GITHUB_ACTOR", "not recorded"),
        help="person or CI identity recorded in reports",
    )
    parser.add_argument(
        "--sync-references",
        action="store_true",
        help="refresh recipe-dgd.yaml snapshots from case.yaml sources and exit",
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
    if not names:
        print(f"no cases found under {_CASES_ROOT}", file=sys.stderr)
        return 2

    if args.sync_references:
        try:
            for name in names:
                if Path(name).name != name or name in {".", ".."}:
                    raise ValueError(f"invalid case name: {name!r}")
                sync_reference_snapshot(_CASES_ROOT / name)
        except (OSError, TypeError, ValueError) as exc:
            print(f"sweeper comparison: error: {exc}", file=sys.stderr)
            return 2
        return 0

    failures = []
    for name in names:
        try:
            if Path(name).name != name or name in {".", ".."}:
                raise ValueError(f"invalid case name: {name!r}")
            case = load_case(
                _CASES_ROOT / name,
                hardware_profile=hardware_profile,
                output_root=args.output_dir,
            )
            started_at = datetime.now(timezone.utc)
            error = None
            try:
                run_case(case)
            except (
                OSError,
                RuntimeError,
                subprocess.CalledProcessError,
                TypeError,
                ValueError,
            ) as exc:
                error = str(exc)
                failures.append(f"{name}: {exc}")
            finally:
                if args.report:
                    write_report(
                        case,
                        tested_by=args.tested_by,
                        started_at=started_at,
                        finished_at=datetime.now(timezone.utc),
                        error=error,
                    )
        except (
            OSError,
            RuntimeError,
            subprocess.CalledProcessError,
            TypeError,
            ValueError,
        ) as exc:
            failures.append(f"{name}: {exc}")
    for failure in failures:
        print(f"sweeper comparison: error: {failure}", file=sys.stderr)
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
