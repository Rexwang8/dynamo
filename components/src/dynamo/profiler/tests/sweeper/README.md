<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sweeper DGD comparison cases

This directory compares how the existing DynamoGraphDeploymentRequest (DGDR) v1beta1 profiler and
AI Simulate Sweeper materialize the same deployment intent. The cases are generation tests, not
golden manifest tests: replica counts and engine settings can differ while both outputs remain
valid.

The runner does not apply a `DynamoGraphDeployment` (DGD) to Kubernetes. Use the deployment tests
under `tests/deploy/` for live-cluster lifecycle and inference validation.

## Test flow

Each case contains three inputs:

```text
cases/<case>/
├── case.yaml             # description and reference-recipe provenance
├── dgdr-v1beta1.yaml     # existing profiler input, without a Kubernetes wrapper
├── sweeper.yaml          # native AI Simulate SmartSearchConfig
└── recipe-dgd.yaml       # snapshot of a maintained hand-tuned recipe
```

The runner performs one comparison:

```text
dgdr-v1beta1.yaml -> existing profiler -> dgdr-v1beta1-dgd.yaml
sweeper.yaml      -> one search        -> sweeper-candidate.yaml
                                      -> sweeper-aic-dgd.yaml
                                      -> sweeper-direct-dgd.yaml
recipe-dgd.yaml   -> reference only
```

Both Sweeper renderers consume the same selected candidate. A renderer failure is written as
`sweeper-<renderer>-error.txt`; the other renderer still runs. The command exits nonzero after all
requested cases have been attempted when any profiler or renderer fails.

`recipe-dgd.yaml` is reference evidence, not a universal expected output. Its source path and
revision live in `case.yaml`. The snapshot must remain YAML-equivalent to that source.

## Case catalog

The initial catalog covers recipe combinations identified as supported by AI Configurator in
[DGDR issue #8469](https://github.com/ai-dynamo/dynamo/issues/8469):

| Case | Reference recipe |
| --- | --- |
| `gpt-oss-120b-trtllm-agg` | `recipes/gpt-oss-120b/trtllm/agg/deploy.yaml` |
| `gpt-oss-120b-trtllm-disagg` | `recipes/gpt-oss-120b/trtllm/disagg/deploy.yaml` |
| `qwen3-235b-fp8-trtllm-agg` | `recipes/qwen3-235b-a22b-fp8/trtllm/agg/hopper/deploy.yaml` |
| `qwen3-235b-fp8-trtllm-disagg` | `recipes/qwen3-235b-a22b-fp8/trtllm/disagg/hopper/deploy.yaml` |
| `qwen3-32b-fp8-trtllm-agg` | `recipes/qwen3-32b-fp8/trtllm/agg/deploy.yaml` |
| `qwen3-32b-fp8-trtllm-disagg` | `recipes/qwen3-32b-fp8/trtllm/disagg/deploy.yaml` |
| `qwen3-32b-vllm-agg` | `recipes/qwen3-32b/vllm/agg-round-robin/deploy.yaml` |
| `qwen3-32b-vllm-disagg` | `recipes/qwen3-32b/vllm/disagg-kv-router/deploy.yaml` |

Recipes outside this table remain valuable DGDR targets, but a case should not claim Sweeper
coverage until AI Simulate supports its model, backend, and GPU SKU. Add those cases as support
lands instead of accepting known fallback or unsupported behavior as a passing baseline.

## Set up the environment

Install Dynamo, AI Simulate, and the Planner dependencies from the branch under test. The runner
needs network access for model metadata and Replay simulation data. It does not require
`kubectl` or consume GPUs.

Create a hardware profile outside the repository. The profile describes the hardware to evaluate;
it does not contain credentials:

```yaml
name: contributor-cluster
profilerImage: nvcr.io/nvidia/ai-dynamo/dynamo-planner:<tag>
hardware:
  gpuSku: <supported-aic-sku>
  vramMb: <gpu-memory-in-mib>
  totalGpus: <cluster-gpu-budget>
  numGpusPerNode: <gpus-per-node>
  interconnect: nvlink
  rdma: true
metadata:
  provider: <provider-or-on-prem>
  kubernetesVersion: <version>
  notes: <optional-public-description>
```

The profile overlays the baseline hardware in both `dgdr-v1beta1.yaml` and `sweeper.yaml`.
Unspecified optional fields retain their baseline values. This keeps the logical model, backend,
mode, workload, and SLA fixed while contributors evaluate different hardware. `profilerImage` is
optional; when omitted, the case baseline image is used.
When AI Simulate and DGDR use different names for a SKU, add `sweeperHardwareSku` at the top level.
The runner translates DGDR's `gb200_sxm` to AI Simulate's `gb200` by default.

Do not put cluster names, credentials, tokens, registry passwords, or other sensitive values in a
profile that will be committed.

## Run cases locally

Run one case:

```bash
python components/src/dynamo/profiler/tests/sweeper/run_cases.py \
  --hardware-profile /path/to/hardware-profile.yaml \
  --report \
  --tested-by github-handle \
  qwen3-32b-vllm-disagg
```

Run every case:

```bash
python components/src/dynamo/profiler/tests/sweeper/run_cases.py \
  --hardware-profile /path/to/hardware-profile.yaml \
  --report \
  --tested-by github-handle
```

Without `--hardware-profile`, the runner uses each case's baseline hardware. Baselines reproduce the
source recipe investigation; they do not restrict which hardware contributors can evaluate.

## Run cases in CI

Start the `Sweeper DGD comparison` workflow from the GitHub Actions page. Provide the AI Simulate
GPU SKU, GPU budget, GPUs per node, and an optional subset of case names. The job runs the same
command as the local flow and uploads the complete ignored `generated/` directory as a workflow
artifact.

The workflow uses a hosted CPU runner because both paths model the supplied hardware rather than
executing inference on it. A successful workflow result is therefore an offline-generation result,
not evidence that the contributor owns or validated the specified hardware.

## Interpret outputs

The ignored `generated/<case>/` directory contains:

```text
resolved-dgdr-v1beta1.yaml
resolved-sweeper.yaml
dgdr-v1beta1-dgd.yaml
sweeper-candidate.yaml
sweeper-aic-dgd.yaml
sweeper-direct-dgd.yaml
sweeper-<renderer>-error.txt
report.json
report.md
```

The resolved inputs show the exact profile values used. `sweeper-candidate.yaml` is the selected
search result and is not deployable. The three `*-dgd.yaml` files are deployable manifests produced
by the existing profiler or a Sweeper renderer. `report.json` is the aggregation source of truth;
`report.md` is its reviewable summary.

Reports record the test identity, Git revision, package versions, logical intent, hardware profile,
selected-candidate metrics, artifact hashes, timestamps, and errors. They explicitly use the scope
`offline-generation`; they must not be presented as proof that a DGD ran on a cluster.

## Validate generated DGDs on a cluster

After generation, connect `kubectl` to the target cluster and run:

```bash
python -m pytest tests/deploy/test_sweeper_cases.py \
  --sweeper-output-dir \
    components/src/dynamo/profiler/tests/sweeper/generated \
  --sweeper-variants dgdr-v1beta1,sweeper-aic,reference \
  --namespace <test-namespace> \
  --image <runtime-image> \
  --model-cache-pvc <optional-pvc> \
  -v -s
```

The default variants provide a three-way comparison:

- `dgdr-v1beta1` deploys the existing profiler output.
- `sweeper-aic` deploys the Sweeper candidate rendered through AI Configurator.
- `reference` deploys the hand-tuned recipe snapshot.
- `sweeper-direct` is available as an explicit fourth variant.

The test reuses the lifecycle in `tests/deploy/test_dgd.py`: it applies each DGD, waits for pods and
the model endpoint, sends an OpenAI-compatible chat request, validates the response, collects logs,
and cleans up. After each attempt, it appends the pass or failure result and an aggregate GPU
inventory from Kubernetes node labels to `report.json` and regenerates `report.md`. The report scope
then changes from `offline-generation` to `cluster-validation`.

The related suites remain separate:

- `tests/deploy/test_dgdr.py` owns DGDR API validation and controller lifecycle coverage.
- `tests/deploy/test_dgdr_h100.py` is the existing H100-specific nightly compatibility matrix.

The portable case suite does not invoke or replace the H100 matrix.

## Contribute hardware results

Normal runs write only ignored files. To propose a result for aggregation:

1. Run the case with `--report` and a sanitized hardware profile.
2. Review `report.md` and `report.json` for identifying or sensitive information.
3. Copy both files into
   `components/src/dynamo/profiler/tests/sweeper/results/<gpu-sku>/<run-id>/<case>/`.
4. Add one row to `results/README.md`.
5. Open a pull request. The report scope states whether it covers offline generation or live
   deployment and inference.

Do not commit `.cache/`, model data, raw credentials, or generated DGD files. The report contains
their hashes so a CI or local artifact bundle can be matched to the submitted record.

## Maintain reference snapshots

After a source recipe changes, refresh its case snapshot:

```bash
python components/src/dynamo/profiler/tests/sweeper/run_cases.py \
  --sync-references \
  qwen3-32b-vllm-disagg
```

Omit the case name to refresh every snapshot. Review the resulting diffs and update
`reference.revision` in each affected `case.yaml` to the commit containing the source recipe.
