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


def _write_case(case_path, *, backend="vllm") -> None:
    case_path.mkdir()
    reference_source = "recipes/qwen3-32b/vllm/disagg-kv-router/deploy.yaml"
    (case_path / "case.yaml").write_text(
        yaml.safe_dump(
            {
                "description": "Temporary comparison case",
                "reference": {
                    "source": reference_source,
                    "revision": run_cases._git_revision(),
                },
            }
        )
    )
    (case_path / "recipe-dgd.yaml").write_text(
        (run_cases._REPOSITORY_ROOT / reference_source).read_text()
    )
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


def test_load_case_uses_conventional_files_and_derives_dgd_options(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)

    case = run_cases.load_case(case_path, output_root=tmp_path / "output")

    assert case.name == "qwen"
    assert case.generation_options.runtime_image == (
        "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0"
    )
    assert case.generation_options.num_gpus_per_node == 8


def test_case_environment_uses_generated_directory_and_restores_process(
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
        assert os.environ["XDG_CACHE_HOME"] == str(case.cache_dir)

    assert os.environ["HF_HOME"] == "/original/huggingface"
    assert "MPLCONFIGDIR" not in os.environ


def test_load_case_rejects_different_core_intent(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    sweeper = yaml.safe_load((case_path / "sweeper.yaml").read_text())
    sweeper["search_space"]["gpu_budget"] = 16
    (case_path / "sweeper.yaml").write_text(yaml.safe_dump(sweeper))

    with pytest.raises(ValueError, match="gpu_budget"):
        run_cases.load_case(case_path, output_root=tmp_path / "output")


def test_hardware_profile_overrides_both_inputs(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    profile_path = tmp_path / "cluster.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "name": "contributor-cluster",
                "profilerImage": "registry.example/dynamo-planner:test",
                "hardware": {
                    "gpuSku": "a100_sxm",
                    "vramMb": 81920,
                    "totalGpus": 4,
                    "numGpusPerNode": 4,
                    "interconnect": "nvlink",
                    "rdma": True,
                },
            }
        )
    )

    profile = run_cases.load_hardware_profile(profile_path)
    case = run_cases.load_case(
        case_path,
        hardware_profile=profile,
        output_root=tmp_path / "output",
    )

    assert case.dgdr_input["hardware"]["gpuSku"] == "a100_sxm"
    assert case.dgdr_input["image"] == "registry.example/dynamo-planner:test"
    assert case.sweeper_input["search_space"]["hardware_sku"] == "a100_sxm"
    assert case.sweeper_input["search_space"]["gpu_budget"] == 4
    assert case.generation_options.num_gpus_per_node == 4


def test_hardware_profile_translates_gb200_sku_for_sweeper(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    profile_path = tmp_path / "cluster.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "name": "gb200-cluster",
                "hardware": {
                    "gpuSku": "gb200_sxm",
                    "totalGpus": 8,
                    "numGpusPerNode": 4,
                },
            }
        )
    )

    case = run_cases.load_case(
        case_path,
        hardware_profile=run_cases.load_hardware_profile(profile_path),
        output_root=tmp_path / "output",
    )

    assert case.dgdr_input["hardware"]["gpuSku"] == "gb200_sxm"
    assert case.sweeper_input["search_space"]["hardware_sku"] == "gb200"


def test_load_case_rejects_reference_recipe_drift(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    (case_path / "recipe-dgd.yaml").write_text("kind: NotTheRecipe\n")

    with pytest.raises(ValueError, match="has drifted"):
        run_cases.load_case(case_path, output_root=tmp_path / "output")


@pytest.mark.parametrize(
    "case_name",
    [
        "gpt-oss-120b-trtllm-agg",
        "gpt-oss-120b-trtllm-disagg",
        "qwen3-235b-fp8-trtllm-agg",
        "qwen3-235b-fp8-trtllm-disagg",
        "qwen3-32b-fp8-trtllm-agg",
        "qwen3-32b-fp8-trtllm-disagg",
        "qwen3-32b-vllm-agg",
        "qwen3-32b-vllm-disagg",
    ],
)
def test_repository_cases_follow_the_convention(case_name, tmp_path) -> None:
    case = run_cases.load_case(
        run_cases._CASES_ROOT / case_name,
        output_root=tmp_path / "output",
    )

    assert case.dgdr_input["model"]
    assert len(case.sweeper_input["search_space"]["deployment_mode"]) == 1
    assert case.reference_path.is_file()


def test_sync_reference_snapshot_restores_declared_recipe(tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    (case_path / "recipe-dgd.yaml").write_text("stale\n")

    run_cases.sync_reference_snapshot(case_path)

    source = (
        run_cases._REPOSITORY_ROOT
        / (yaml.safe_load((case_path / "case.yaml").read_text())["reference"]["source"])
    )
    assert (case_path / "recipe-dgd.yaml").read_text() == source.read_text()


def test_sweeper_runs_once_and_renders_same_candidate_twice(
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
        metrics={"throughput": 3.0},
        objectives=None,
    )
    sweep_calls = []
    render_calls = []

    monkeypatch.setattr(run_cases, "load_sweep_config", lambda _path: config)

    def fake_sweep(received_config):
        sweep_calls.append(received_config)
        return SimpleNamespace(candidates=[candidate])

    def fake_render(received, workload, options, *, dgd_name, renderer):
        render_calls.append((received, workload, options, dgd_name, renderer))
        return f"kind: DynamoGraphDeployment\nrenderer: {renderer}\n"

    monkeypatch.setattr(run_cases, "run_sweep", fake_sweep)
    monkeypatch.setattr(run_cases, "render_dgd", fake_render)

    run_cases._run_sweeper_renderers(case)

    assert sweep_calls == [config]
    assert [call[0] for call in render_calls] == [candidate, candidate]
    assert [call[-1] for call in render_calls] == ["aic", "direct"]
    assert (case.generated_dir / "sweeper-candidate.yaml").is_file()
    assert (case.generated_dir / "sweeper-aic-dgd.yaml").is_file()
    assert (case.generated_dir / "sweeper-direct-dgd.yaml").is_file()


def test_renderer_failure_does_not_hide_other_renderer(monkeypatch, tmp_path) -> None:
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

    with pytest.raises(RuntimeError, match="aic: missing bridge"):
        run_cases._run_sweeper_renderers(case)

    assert not (case.generated_dir / "sweeper-aic-dgd.yaml").exists()
    assert (case.generated_dir / "sweeper-aic-error.txt").read_text() == (
        "missing bridge\n"
    )
    assert (case.generated_dir / "sweeper-direct-dgd.yaml").is_file()
    assert not (case.generated_dir / "sweeper-direct-error.txt").exists()


def test_report_records_scope_hardware_and_artifacts(monkeypatch, tmp_path) -> None:
    case_path = tmp_path / "qwen"
    _write_case(case_path)
    case = run_cases.load_case(case_path, output_root=tmp_path / "output")
    run_cases._write_resolved_inputs(case)
    (case.generated_dir / "sweeper-candidate.yaml").write_text("score: 1\n")
    monkeypatch.setattr(run_cases, "_git_revision", lambda: "abc123")
    monkeypatch.setattr(run_cases, "_package_version", lambda package: f"{package}-1")
    timestamp = datetime(2026, 8, 29, tzinfo=timezone.utc)

    run_cases.write_report(
        case,
        tested_by="@contributor",
        started_at=timestamp,
        finished_at=timestamp,
        error=None,
    )

    report = json.loads((case.generated_dir / "report.json").read_text())
    assert report["scope"] == "offline-generation"
    assert report["status"] == "passed"
    assert report["testedBy"] == "@contributor"
    assert report["hardware"]["gpuSku"] == "h200_sxm"
    assert report["reference"]["source"].startswith("recipes/")
    assert any(
        artifact["path"] == "sweeper-candidate.yaml" and artifact["present"]
        for artifact in report["artifacts"]
    )
    markdown = (case.generated_dir / "report.md").read_text()
    assert "does not prove" in markdown
    assert "@contributor" in markdown

    run_cases.record_cluster_result(
        case.generated_dir,
        variant="sweeper-aic",
        status="passed",
        duration_seconds=12.5,
        error=None,
        inventory={"gpuProducts": {"Example GPU": {"nodes": 2, "gpus": 8}}},
    )

    report = json.loads((case.generated_dir / "report.json").read_text())
    assert report["scope"] == "cluster-validation"
    assert report["clusterValidation"]["variants"]["sweeper-aic"]["status"] == "passed"
    assert "Cluster Validation" in (case.generated_dir / "report.md").read_text()
