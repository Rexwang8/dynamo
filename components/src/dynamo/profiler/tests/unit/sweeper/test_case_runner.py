# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import yaml

from dynamo.profiler.tests.sweeper import run_cases

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.planner,
    pytest.mark.parallel,
]


def _write_case(case_path, *, supported=True, backend="vllm") -> None:
    case_path.mkdir()
    (case_path / "case.yaml").write_text(
        yaml.safe_dump(
            {
                "description": "Temporary comparison case",
                "model": "Qwen3-32B",
                "backend": backend,
                "deploymentMode": "disagg",
                "hardware": {"gpuCount": 8, "gpuSkus": ["h200", "a100"]},
                "recipe": {
                    "source": (
                        "recipes/qwen3-32b/vllm/"
                        "disagg-kv-router/deploy.yaml"
                    )
                },
                "sweeper": {
                    "status": "supported" if supported else "unsupported",
                    **(
                        {}
                        if supported
                        else {"reason": "Not yet represented in AIC."}
                    ),
                },
            },
            sort_keys=False,
        )
    )
    if not supported:
        return
    (case_path / "dgdr-v1beta1.yaml").write_text(
        yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-32B",
                "backend": backend,
                "image": "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.5.0",
                "hardware": {
                    "gpuSku": "h200_sxm",
                    "totalGpus": 8,
                    "numGpusPerNode": 8,
                },
                "workload": {"isl": 1024, "osl": 128},
            }
        )
    )
    (case_path / "sweeper.yaml").write_text(
        yaml.safe_dump(
            {
                "search_space": {
                    "model_name": "Qwen/Qwen3-32B",
                    "hardware_sku": "h200_sxm",
                    "gpu_budget": 8,
                    "backend": [backend],
                    "deployment_mode": ["disagg"],
                },
                "workload": {"isl": 1024, "osl": 128},
            }
        )
    )


@pytest.fixture(autouse=True)
def _stub_runtime_image_derivation(monkeypatch) -> None:
    image_names = {
        "vllm": "vllm-runtime",
        "sglang": "sglang-runtime",
        "trtllm": "tensorrtllm-runtime",
    }

    def derive(image, backend):
        prefix, _, suffix = image.rpartition("/")
        _, _, tag = suffix.partition(":")
        return f"{prefix}/{image_names[backend]}:{tag}"

    monkeypatch.setattr(run_cases, "_derive_runtime_image", derive)


def _write_profile(tmp_path, *, sku="a100_sxm", gpus=8, gpus_per_node=None):
    profile_path = tmp_path / "cluster.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "name": "contributor-cluster",
                "profilerImage": "registry.example/dynamo-planner:test",
                "hardware": {
                    "gpuSku": sku,
                    "vramMb": 81920,
                    "totalGpus": gpus,
                    "numGpusPerNode": gpus_per_node or gpus,
                    "interconnect": "nvlink",
                    "rdma": True,
                },
            }
        )
    )
    return run_cases.load_hardware_profile(profile_path)


def test_load_case_uses_matrix_metadata_and_derives_dgd_options(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)

    case = run_cases.load_case(case_path, output_root=tmp_path / "output")

    assert case.name == "qwen"
    assert case.matrix.recipe_source.endswith("disagg-kv-router/deploy.yaml")
    assert case.generation_options.runtime_image == (
        "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0"
    )
    assert case.generation_options.num_gpus_per_node == 8
    assert not (case_path / "recipe-dgd.yaml").exists()


def test_case_environment_restores_process_environment(
    monkeypatch, tmp_path
) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    case = run_cases.load_case(case_path, output_root=tmp_path / "output")
    monkeypatch.setenv("HF_HOME", "/original/huggingface")
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)

    with run_cases._case_environment(case):
        assert os.environ["HF_HOME"] == str(case.cache_dir / "huggingface")
        assert os.environ["MPLCONFIGDIR"] == str(case.cache_dir / "matplotlib")

    assert os.environ["HF_HOME"] == "/original/huggingface"
    assert "MPLCONFIGDIR" not in os.environ


def test_git_revision_uses_container_environment(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("DYNAMO_COMMIT_SHA", "container-sha")

    def missing_git(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(run_cases.subprocess, "run", missing_git)

    assert run_cases._git_revision() == "container-sha"


def test_load_case_rejects_different_core_intent(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    sweeper = yaml.safe_load((case_path / "sweeper.yaml").read_text())
    sweeper["search_space"]["model_name"] = "different/model"
    (case_path / "sweeper.yaml").write_text(yaml.safe_dump(sweeper))

    with pytest.raises(ValueError, match="model_name"):
        run_cases.load_case(case_path, output_root=tmp_path / "output")


def test_compatible_hardware_profile_overrides_both_inputs(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)

    case = run_cases.load_case(
        case_path,
        hardware_profile=_write_profile(tmp_path),
        output_root=tmp_path / "output",
    )

    assert case.dgdr_input["hardware"]["gpuSku"] == "a100_sxm"
    assert case.dgdr_input["image"] == "registry.example/dynamo-planner:test"
    assert case.sweeper_input["search_space"]["hardware_sku"] == "a100_sxm"
    assert case.sweeper_input["search_space"]["gpu_budget"] == 8


def test_node_capacity_can_exceed_recipe_gpu_budget(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    metadata = yaml.safe_load((case_path / "case.yaml").read_text())
    metadata["hardware"]["gpuCount"] = 2
    (case_path / "case.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False)
    )
    dgdr = yaml.safe_load((case_path / "dgdr-v1beta1.yaml").read_text())
    dgdr["hardware"]["totalGpus"] = 2
    (case_path / "dgdr-v1beta1.yaml").write_text(yaml.safe_dump(dgdr))
    sweeper = yaml.safe_load((case_path / "sweeper.yaml").read_text())
    sweeper["search_space"]["gpu_budget"] = 2
    (case_path / "sweeper.yaml").write_text(yaml.safe_dump(sweeper))

    case = run_cases.load_case(
        case_path,
        hardware_profile=_write_profile(
            tmp_path,
            sku="h200_sxm",
            gpus=2,
            gpus_per_node=8,
        ),
        output_root=tmp_path / "output",
    )

    assert case.dgdr_input["hardware"]["totalGpus"] == 2
    assert case.generation_options.num_gpus_per_node == 8


@pytest.mark.parametrize(
    ("sku", "gpus", "match"),
    [
        ("b200_sxm", 8, "not compatible"),
        ("h200_sxm", 4, "does not match"),
    ],
)
def test_hardware_profile_rejects_non_matrix_configuration(
    tmp_path, sku, gpus, match
) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)

    with pytest.raises(run_cases.IncompatibleHardwareError, match=match):
        run_cases.load_case(
            case_path,
            hardware_profile=_write_profile(tmp_path, sku=sku, gpus=gpus),
            output_root=tmp_path / "output",
        )


def test_hardware_profile_translates_gb200_for_sweeper(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    metadata = yaml.safe_load((case_path / "case.yaml").read_text())
    metadata["hardware"]["gpuSkus"] = ["gb200"]
    (case_path / "case.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False)
    )

    case = run_cases.load_case(
        case_path,
        hardware_profile=_write_profile(tmp_path, sku="gb200_sxm"),
        output_root=tmp_path / "output",
    )

    assert case.sweeper_input["search_space"]["hardware_sku"] == "gb200"


def test_catalog_matches_complete_issue_matrix(tmp_path) -> None:
    case_paths = sorted(
        path for path in run_cases._CASES_ROOT.iterdir() if path.is_dir()
    )
    matrix = [
        run_cases.load_matrix_case(path, output_root=tmp_path / "output")
        for path in case_paths
    ]

    assert len(matrix) == 29
    assert sum(case.runnable for case in matrix) == 8
    assert sum(not case.runnable for case in matrix) == 21
    assert all(
        (run_cases._REPOSITORY_ROOT / case.recipe_source).exists()
        or not case.runnable
        for case in matrix
    )


def test_unsupported_case_requires_only_metadata(tmp_path) -> None:
    case_path = tmp_path / "pending"
    _write_case(case_path, supported=False)

    matrix = run_cases.load_matrix_case(
        case_path, output_root=tmp_path / "output"
    )

    assert not matrix.runnable
    with pytest.raises(ValueError, match="unsupported"):
        run_cases.load_case(case_path, output_root=tmp_path / "output")


def test_run_case_records_each_generation_phase(monkeypatch, tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    case = run_cases.load_case(case_path, output_root=tmp_path / "output")
    config = SimpleNamespace(
        goal=SimpleNamespace(is_pareto=False),
        workload=object(),
    )
    candidate = SimpleNamespace(
        config={"backend": "vllm"},
        score=3.0,
        used_gpus=4,
        metrics={"throughput": 3.0},
        objectives=None,
    )
    render_calls = []
    monkeypatch.setattr(run_cases, "_run_v1_profiler", lambda _case: None)
    monkeypatch.setattr(run_cases, "load_sweep_config", lambda _path: config)
    monkeypatch.setattr(
        run_cases,
        "run_sweep",
        lambda _config: SimpleNamespace(candidates=[candidate]),
    )

    def fake_render(received, workload, options, *, dgd_name, renderer):
        render_calls.append((received, workload, options, dgd_name, renderer))
        return f"kind: DynamoGraphDeployment\nrenderer: {renderer}\n"

    monkeypatch.setattr(run_cases, "render_dgd", fake_render)

    phases = run_cases.run_case(case)

    assert {result["status"] for result in phases.values()} == {"passed"}
    assert [call[0] for call in render_calls] == [candidate, candidate]
    assert [call[-1] for call in render_calls] == ["aic", "direct"]


def test_renderer_failure_is_reported_without_hiding_other_phase(
    monkeypatch, tmp_path
) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    case = run_cases.load_case(case_path, output_root=tmp_path / "output")
    config = SimpleNamespace(
        goal=SimpleNamespace(is_pareto=False),
        workload=object(),
    )
    candidate = SimpleNamespace(
        config={"backend": "vllm"},
        score=3.0,
        used_gpus=4,
        metrics={},
        objectives=None,
    )
    monkeypatch.setattr(run_cases, "_run_v1_profiler", lambda _case: None)
    monkeypatch.setattr(run_cases, "load_sweep_config", lambda _path: config)
    monkeypatch.setattr(
        run_cases,
        "run_sweep",
        lambda _config: SimpleNamespace(candidates=[candidate]),
    )

    def render(_candidate, _workload, _options, *, dgd_name, renderer):
        if renderer == "aic":
            raise RuntimeError("missing bridge")
        return f"kind: DynamoGraphDeployment\nname: {dgd_name}\n"

    monkeypatch.setattr(run_cases, "render_dgd", render)

    phases = run_cases.run_case(case)

    assert phases["sweeper-aic-materialization"]["status"] == "failed"
    assert phases["sweeper-direct-materialization"]["status"] == "passed"
    assert (
        case.generated_dir / "sweeper-aic-error.txt"
    ).read_text() == "missing bridge\n"


def test_known_unsupported_direct_renderer_does_not_run(
    monkeypatch, tmp_path
) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    metadata = yaml.safe_load((case_path / "case.yaml").read_text())
    metadata["sweeper"]["directRenderer"] = {
        "status": "unsupported",
        "reason": "Disaggregated Candidates are not yet supported.",
    }
    (case_path / "case.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False)
    )
    case = run_cases.load_case(case_path, output_root=tmp_path / "output")
    config = SimpleNamespace(
        goal=SimpleNamespace(is_pareto=False),
        workload=object(),
    )
    candidate = SimpleNamespace(
        config={"backend": "vllm"},
        score=3.0,
        used_gpus=4,
        metrics={},
        objectives=None,
    )
    monkeypatch.setattr(run_cases, "_run_v1_profiler", lambda _case: None)
    monkeypatch.setattr(run_cases, "load_sweep_config", lambda _path: config)
    monkeypatch.setattr(
        run_cases,
        "run_sweep",
        lambda _config: SimpleNamespace(candidates=[candidate]),
    )
    renderers = []

    def render(_candidate, _workload, _options, *, dgd_name, renderer):
        renderers.append(renderer)
        return f"kind: DynamoGraphDeployment\nname: {dgd_name}\n"

    monkeypatch.setattr(run_cases, "render_dgd", render)

    phases = run_cases.run_case(case)

    assert renderers == ["aic"]
    assert phases["sweeper-direct-materialization"]["status"] == "unsupported"
    assert run_cases._overall_status(phases) == "passed"


def test_report_contains_statuses_not_generated_artifact_inventory(
    monkeypatch, tmp_path
) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    case = run_cases.load_case(case_path, output_root=tmp_path / "output")
    monkeypatch.setattr(run_cases, "_git_revision", lambda: "abc123")
    monkeypatch.setattr(
        run_cases, "_package_version", lambda package: f"{package}-1"
    )
    timestamp = datetime(2026, 8, 29, tzinfo=timezone.utc)
    phases = run_cases._empty_phases()
    phases["existing-profiler-generation"] = run_cases._phase("passed")

    run_cases.write_report(
        case.matrix,
        tested_by="@contributor",
        started_at=timestamp,
        finished_at=timestamp,
        phases=phases,
        resolved_hardware=case.dgdr_input["hardware"],
    )

    report = json.loads(case.matrix.report_path.read_text())
    assert report["schemaVersion"] == 2
    assert report["phases"]["existing-profiler-generation"]["status"] == "passed"
    assert report["recipe"]["source"].startswith("recipes/")
    assert "artifacts" not in report
    assert "candidate" not in report
    assert "revision" not in report["recipe"]

    run_cases.record_cluster_result(
        case.generated_dir,
        variant="sweeper-aic",
        status="passed",
        duration_seconds=12.5,
        error=None,
        inventory={"gpuProducts": {"NVIDIA H200": {"nodes": 1, "gpus": 8}}},
    )

    report = json.loads(case.matrix.report_path.read_text())
    assert report["scope"] == "cluster-validation"
    assert report["clusterValidation"]["variants"]["sweeper-aic"]["status"] == (
        "passed"
    )
    assert "Phase Status" in (case.generated_dir / "report.md").read_text()


def test_cluster_variants_require_a_successful_generation_phase() -> None:
    phases = run_cases._empty_phases()
    phases["existing-profiler-generation"] = run_cases._phase("passed")
    phases["sweeper-aic-materialization"] = run_cases._phase("failed")
    report = {"status": "failed", "phases": phases}

    assert run_cases.eligible_cluster_variants(
        report,
        ["dgdr-v1beta1", "sweeper-aic", "reference"],
    ) == ["dgdr-v1beta1", "reference"]

    report["status"] = "unsupported"
    assert not run_cases.eligible_cluster_variants(report, ["reference"])


def test_compatible_gpu_count_uses_kubernetes_product_labels() -> None:
    inventory = {
        "gpuProducts": {
            "Standard_ND96isr_H100_v5": {"nodes": 2, "gpus": 8},
            "NVIDIA B200": {"nodes": 1, "gpus": 4},
        }
    }

    assert run_cases.compatible_gpu_count(("h100",), inventory) == 8
    assert run_cases.compatible_gpu_count(("gb200",), inventory) == 0
