# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live-cluster validation for DGDs produced by Sweeper comparison cases."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from dynamo.profiler.tests.sweeper.run_cases import record_cluster_result

from tests.deploy.conftest import DeploymentTarget, _deploy_test_call_report_key
from tests.deploy.dgd_utils import DeploymentSpec
from tests.deploy.dgdr_utils import kubectl
from tests.deploy.test_dgd import test_deployment as run_dgd_deployment_test

pytestmark = [
    pytest.mark.k8s,
    pytest.mark.deploy,
    pytest.mark.e2e,
    pytest.mark.integration,
    pytest.mark.nightly,
]

_VARIANT_FILES = {
    "dgdr-v1beta1": "dgdr-v1beta1-dgd.yaml",
    "sweeper-aic": "sweeper-aic-dgd.yaml",
    "sweeper-direct": "sweeper-direct-dgd.yaml",
    "reference": "reference-dgd.yaml",
}


@dataclass(frozen=True)
class SweeperDeploymentTarget:
    """One generated DGD and the report it updates after cluster validation."""

    case_name: str
    variant: str
    backend: str
    deployment_mode: str
    output_dir: Path
    yaml_path: Path
    resources_path: Path | None

    @property
    def test_id(self) -> str:
        return f"{self.case_name}-{self.variant}"


def _selected_variants(value: str) -> list[str]:
    variants = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(variants) - set(_VARIANT_FILES))
    if unknown:
        raise pytest.UsageError(
            f"unknown --sweeper-variants value(s): {', '.join(unknown)}"
        )
    if not variants:
        raise pytest.UsageError("--sweeper-variants must select at least one variant")
    return variants


def _discover_targets(
    output_root: Path, variants: list[str]
) -> list[SweeperDeploymentTarget]:
    targets = []
    if not output_root.is_dir():
        raise pytest.UsageError(f"--sweeper-output-dir does not exist: {output_root}")
    for case_dir in sorted(path for path in output_root.iterdir() if path.is_dir()):
        sweeper_path = case_dir / "resolved-sweeper.yaml"
        report_path = case_dir / "report.json"
        if not sweeper_path.is_file() or not report_path.is_file():
            continue
        sweeper = yaml.safe_load(sweeper_path.read_text())
        search_space = sweeper.get("search_space", {})
        backend_values = search_space.get("backend", [])
        if not isinstance(backend_values, list) or len(backend_values) != 1:
            raise pytest.UsageError(
                f"{sweeper_path} must contain one search_space.backend"
            )
        mode_values = search_space.get("deployment_mode", [])
        if not isinstance(mode_values, list) or len(mode_values) != 1:
            raise pytest.UsageError(
                f"{sweeper_path} must contain one search_space.deployment_mode"
            )
        for variant in variants:
            yaml_path = case_dir / _VARIANT_FILES[variant]
            if not yaml_path.is_file():
                raise pytest.UsageError(
                    f"{case_dir.name}: requested {variant} artifact is missing: "
                    f"{yaml_path.name}"
                )
            targets.append(
                SweeperDeploymentTarget(
                    case_name=case_dir.name,
                    variant=variant,
                    backend=backend_values[0],
                    deployment_mode=mode_values[0],
                    output_dir=case_dir,
                    yaml_path=yaml_path,
                    resources_path=(
                        case_dir / "reference-resources.yaml"
                        if variant == "reference"
                        and (case_dir / "reference-resources.yaml").is_file()
                        else None
                    ),
                )
            )
    if not targets:
        raise pytest.UsageError(
            f"no reported Sweeper comparison cases found under {output_root}"
        )
    return targets


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "sweeper_deployment_target" not in metafunc.fixturenames:
        return
    output_root = metafunc.config.getoption("--sweeper-output-dir")
    if output_root is None:
        metafunc.parametrize(
            "sweeper_deployment_target",
            [
                pytest.param(
                    None,
                    marks=pytest.mark.skip(reason="--sweeper-output-dir is required"),
                )
            ],
        )
        return
    targets = _discover_targets(
        output_root,
        _selected_variants(metafunc.config.getoption("--sweeper-variants")),
    )
    metafunc.parametrize(
        "sweeper_deployment_target",
        targets,
        ids=[target.test_id for target in targets],
    )


def _cluster_inventory() -> dict[str, Any]:
    result = kubectl("get", "nodes", "-o", "json")
    if result.returncode != 0:
        return {"error": result.stderr.strip() or result.stdout.strip()}
    payload = json.loads(result.stdout)
    products: dict[str, dict[str, int]] = {}
    for node in payload.get("items", []):
        labels = node.get("metadata", {}).get("labels", {})
        capacity = node.get("status", {}).get("capacity", {})
        product = labels.get("nvidia.com/gpu.product")
        gpu_count = capacity.get("nvidia.com/gpu")
        if not product or gpu_count is None:
            continue
        entry = products.setdefault(product, {"nodes": 0, "gpus": 0})
        entry["nodes"] += 1
        entry["gpus"] += int(gpu_count)
    return {"gpuProducts": products}


def _replace_resource_names(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {
            key: _replace_resource_names(item, replacements)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_resource_names(item, replacements) for item in value]
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


@pytest.fixture
def prepared_deployment_path(
    sweeper_deployment_target: SweeperDeploymentTarget | None,
    namespace: str,
    tmp_path: Path,
):
    """Apply uniquely named reference resources and return the matching DGD."""
    if (
        sweeper_deployment_target is None
        or sweeper_deployment_target.resources_path is None
    ):
        yield (
            sweeper_deployment_target.yaml_path
            if sweeper_deployment_target is not None
            else None
        )
        return

    resources = [
        document
        for document in yaml.safe_load_all(
            sweeper_deployment_target.resources_path.read_text()
        )
        if document
    ]
    digest = hashlib.sha1(
        sweeper_deployment_target.test_id.encode(),
        usedforsecurity=False,
    ).hexdigest()[:8]
    replacements = {}
    for resource in resources:
        metadata = resource.setdefault("metadata", {})
        original_name = metadata["name"]
        replacements[original_name] = f"{original_name[:54]}-{digest}"
        metadata["name"] = replacements[original_name]
        metadata["namespace"] = namespace
    resources = _replace_resource_names(resources, replacements)
    dgd = next(
        document
        for document in yaml.safe_load_all(
            sweeper_deployment_target.yaml_path.read_text()
        )
        if document
    )
    dgd = _replace_resource_names(dgd, replacements)
    prepared_path = tmp_path / sweeper_deployment_target.yaml_path.name
    prepared_path.write_text(yaml.safe_dump(dgd, sort_keys=False))
    resource_yaml = yaml.safe_dump_all(resources, sort_keys=False)
    applied = kubectl("apply", "-n", namespace, "-f", "-", input_=resource_yaml)
    if applied.returncode != 0:
        pytest.fail(
            "failed to apply reference resources: "
            f"{applied.stderr.strip() or applied.stdout.strip()}"
        )
    try:
        yield prepared_path
    finally:
        deleted = kubectl(
            "delete",
            "-n",
            namespace,
            "-f",
            "-",
            "--ignore-not-found",
            input_=resource_yaml,
        )
        if deleted.returncode != 0:
            pytest.fail(
                "failed to delete reference resources: "
                f"{deleted.stderr.strip() or deleted.stdout.strip()}"
            )


@pytest.fixture
def cluster_result_recorder(
    request: pytest.FixtureRequest,
    sweeper_deployment_target: SweeperDeploymentTarget | None,
):
    """Append the pytest outcome to the case report after test teardown."""
    started_at = time.monotonic()
    yield
    if sweeper_deployment_target is None:
        return
    report = request.node.stash.get(_deploy_test_call_report_key, None)
    if report is None or report.skipped:
        return
    record_cluster_result(
        sweeper_deployment_target.output_dir,
        variant=sweeper_deployment_target.variant,
        status="failed" if report.failed else "passed",
        duration_seconds=time.monotonic() - started_at,
        error=str(report.longrepr) if report.failed else None,
        inventory=_cluster_inventory(),
    )


async def test_sweeper_generated_dgd(
    sweeper_deployment_target: SweeperDeploymentTarget | None,
    image: str | None,
    namespace: str,
    skip_service_restart: bool,
    request: pytest.FixtureRequest,
    cluster_result_recorder,
    prepared_deployment_path: Path | None,
) -> None:
    """Deploy one generated DGD and validate readiness and inference."""
    assert sweeper_deployment_target is not None
    if not namespace:
        pytest.skip("--namespace is required for live-cluster validation")
    assert prepared_deployment_path is not None
    deployment_spec = DeploymentSpec(str(prepared_deployment_path))
    deployment_spec.namespace = namespace
    digest = hashlib.sha1(
        sweeper_deployment_target.test_id.encode(),
        usedforsecurity=False,
    ).hexdigest()[:8]
    deployment_spec.name = f"sweeper-{digest}"
    if image:
        deployment_spec.set_image(image)
    model_cache_pvc = request.config.getoption("--model-cache-pvc")
    if model_cache_pvc:
        deployment_spec.mount_model_cache_pvc(
            model_cache_pvc,
            request.config.getoption("--model-cache-mount"),
        )
    target = DeploymentTarget(
        yaml_path=sweeper_deployment_target.yaml_path,
        framework=sweeper_deployment_target.backend,
        profile=sweeper_deployment_target.deployment_mode,
        source=f"sweeper:{sweeper_deployment_target.case_name}",
    )
    await run_dgd_deployment_test(
        target,
        deployment_spec,
        namespace,
        skip_service_restart,
        request,
    )
