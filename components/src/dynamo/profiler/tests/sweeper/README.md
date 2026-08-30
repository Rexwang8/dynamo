<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DGDR and Sweeper recipe tests

This suite tracks the hand-tuned recipe matrix from
[issue #8469](https://github.com/ai-dynamo/dynamo/issues/8469). It runs the existing DGDR
v1beta1 profiler and the AI Simulate Sweeper against the same deployment intent, then optionally
deploys their generated `DynamoGraphDeployment` (DGD) resources on a Kubernetes cluster.

The suite answers two questions:

1. Can each implemented profiling path produce a DGD for a maintained recipe combination?
2. Can that DGD become ready and serve a valid inference response on compatible hardware?

It does not compare generated YAML byte-for-byte, require identical replica counts, benchmark
performance, or test the future DGDR v2 controllers. The DGDR v2 API, run controller, publisher,
and candidate lifecycle require separate tests after they are implemented.

## Recipe matrix

The `cases/` directory contains one directory for every row in the issue #8469 hand-tuned recipe
table: 29 rows in total.

| Model | Backend and mode | GPUs | GPU SKUs | Sweeper |
| --- | --- | ---: | --- | --- |
| DeepSeek-R1 | SGLang disaggregated, 8-GPU workers | 16 | H200 | Unsupported |
| DeepSeek-R1 | SGLang disaggregated, 16-GPU workers | 32 | H200 | Unsupported |
| DeepSeek-R1 | TensorRT-LLM disaggregated wide-EP | 36 | GB200 | Unsupported |
| DeepSeek-R1 | vLLM disaggregated | 32 | H200 | Unsupported |
| DeepSeek-V3.2-NVFP4 | TensorRT-LLM aggregated | 32 | GB200 | Unsupported |
| DeepSeek-V3.2-NVFP4 | TensorRT-LLM disaggregated | 32 | GB200 | Unsupported |
| GLM-5-NVFP4 | SGLang disaggregated | 20 | GB200 | Unsupported |
| GPT-OSS 120B | TensorRT-LLM aggregated | 4 | GB200 | Supported |
| GPT-OSS 120B | TensorRT-LLM disaggregated | 5 | GB200, B200 | Supported |
| Kimi-K2.5-NVFP4 | TensorRT-LLM aggregated | 8 | B200 | Unsupported |
| Kimi-K2.5-NVFP4 | TensorRT-LLM aggregated with KVBM | 8 | B200 | Unsupported |
| Kimi-K2.5-NVFP4 | TensorRT-LLM aggregated with speculative decoding | 32 | B200 | Unsupported |
| Llama-3.3-70B FP8 | vLLM aggregated | 4 | H100, H200 | Unsupported |
| Llama-3.3-70B FP8 | vLLM disaggregated, single-node | 8 | H100, H200 | Unsupported |
| Llama-3.3-70B FP8 | vLLM disaggregated, multi-node | 16 | H100, H200 | Unsupported |
| Llama-3.3-70B FP8 | vLLM aggregated with GAIE | 4 | H100, H200 | Unsupported |
| Llama-3.3-70B FP8 | vLLM disaggregated with GAIE | 8 | H100, H200 | Unsupported |
| Nemotron-3-Super 120B FP8 | SGLang aggregated | 4 | H100, H200 | Unsupported |
| Nemotron-3-Super 120B FP8 | SGLang disaggregated | 4 | H100, H200 | Unsupported |
| Nemotron-3-Super 120B FP8 | TensorRT-LLM disaggregated | 4 | H100, H200 | Unsupported |
| Nemotron-3-Super 120B FP8 | vLLM aggregated | 4 | H100, H200 | Unsupported |
| Qwen3-235B-A22B FP8 | TensorRT-LLM aggregated | 16 | H100, H200 | Supported |
| Qwen3-235B-A22B FP8 | TensorRT-LLM disaggregated | 16 | H100, H200 | Supported |
| Qwen3-32B FP8 | TensorRT-LLM aggregated | 2 | H100, H200, A100 | Supported |
| Qwen3-32B FP8 | TensorRT-LLM disaggregated | 8 | H100, H200, A100 | Supported |
| Qwen3-32B FP8 | vLLM disaggregated | 8 | A100 | Unsupported |
| Qwen3-32B | vLLM aggregated | 16 | H200 | Supported |
| Qwen3-32B | vLLM disaggregated with KV routing | 16 | H200 | Supported |
| Qwen3-VL-30B FP8 | vLLM aggregated multimodal | 1 | GB200 | Unsupported |

`Supported` means that issue #8469 identifies a matching AI Configurator entry and this suite has
paired profiler and Sweeper inputs. `Unsupported` is a tracked coverage gap, not a passing test or
a skipped recipe. Reports preserve that status until the required AI Configurator and Sweeper
support exists.

PR #13765 also documents that its direct renderer cannot yet materialize the current
disaggregated Candidate shape. Supported disaggregated rows therefore run the existing profiler,
Sweeper search, and AIC materialization while reporting direct materialization as `unsupported`.
This expected limitation does not fail the other implemented phases.

## Case contents

Every case has a `case.yaml` file containing:

- Model, backend, deployment mode, GPU count, and compatible GPU families from issue #8469.
- The maintained recipe path under `recipes/`.
- The current Sweeper support status and, when unsupported, its reason.

A runnable case also has:

```text
cases/<case>/
├── case.yaml
├── dgdr-v1beta1.yaml
└── sweeper.yaml
```

The suite reads the maintained recipe directly from the repository. It does not copy the recipe
into `cases/`, and there is no separate recipe source commit. The result's `revision` identifies the
complete repository revision that supplied the test code, case metadata, and recipe.

Unsupported rows intentionally contain only `case.yaml`. Adding placeholder profiler inputs would
make unsupported combinations look executable. When support lands, add the paired inputs and
change `sweeper.status` to `supported` in the same pull request.

The three Kimi paths currently recorded in issue #8469 are not present on the PR #13765 base
revision. Their reports set `recipe.present` to `false`. Keep the matrix paths unchanged until that
recipe update reaches the stacked branch; do not substitute the older GB200 Kimi recipes because
they do not represent the B200 rows in the matrix.

## Offline test flow

For a supported case, `run_cases.py` records these independent phases:

```text
dgdr-v1beta1.yaml -> existing profiler -> existing-profiler-generation
sweeper.yaml      -> Sweeper search    -> sweeper-search
selected candidate -> AIC renderer     -> sweeper-aic-materialization
selected candidate -> direct renderer  -> sweeper-direct-materialization
```

Each phase is `passed`, `failed`, or `not-run`. Unsupported matrix rows report Sweeper phases as
`unsupported`. A supported case on hardware outside its declared matrix row reports
`not-applicable`.

The offline flow exercises the standalone Sweeper and renderer APIs introduced by the Sweeper work.
It does not submit a Kubernetes DGDR resource and therefore does not claim DGDR v2 end-to-end
coverage.

## Hardware profiles

A hardware profile describes the **deployment budget to evaluate**, not the total size of the
contributor's cluster:

```yaml
name: contributor-cluster
profilerImage: nvcr.io/nvidia/ai-dynamo/dynamo-planner:<tag>
hardware:
  gpuSku: h200_sxm
  totalGpus: 16
  numGpusPerNode: 8
  vramMb: 141312
  interconnect: nvlink
  rdma: true
metadata:
  provider: on-prem
```

The runner supplies the SKU and GPU budget to both profiling paths. This is necessary because both
paths choose parallelism and replica settings from the available hardware.

To preserve the issue #8469 recipe intent:

- `gpuSku` must belong to the case's compatible GPU families.
- `totalGpus` must equal that recipe row's GPU count.
- `numGpusPerNode` describes the contributor's node shape and can exceed the deployment budget.

For example, an H100 profile can run rows that list H100, including H100/H200 alternatives, but
reports H200-only and GB200 rows as `not-applicable`. Run separate profiles when one cluster offers
several GPU products. The runner translates `gb200_sxm` to AI Simulate's `gb200` spelling.

Do not include credentials, cluster names, registry passwords, or other sensitive values in a
profile that may be committed.

## Run offline generation

Install Dynamo, AI Simulate, and Planner dependencies from the revision under test. The profilers
may download model metadata and Replay simulation data, but do not require GPUs or Kubernetes.

Run all 29 matrix rows:

```bash
python components/src/dynamo/profiler/tests/sweeper/run_cases.py \
  --hardware-profile /path/to/hardware-profile.yaml \
  --report \
  --tested-by <github-handle>
```

Run selected rows:

```bash
python components/src/dynamo/profiler/tests/sweeper/run_cases.py \
  --hardware-profile /path/to/hardware-profile.yaml \
  --report \
  --tested-by <github-handle> \
  qwen3-32b-fp8-trtllm-agg \
  qwen3-32b-fp8-trtllm-disagg
```

Without `--hardware-profile`, supported cases use their checked-in baseline hardware.

## Results and diagnostics

With `--report`, each selected row writes the durable results:

```text
generated/<case>/report.json
generated/<case>/report.md
```

The report contains the overall status, phase statuses, recipe intent, expected and evaluated
hardware, software versions, repository revision, contributor, and optional cluster outcomes. It
does not embed candidate data or an inventory of generated files.

Supported cases also leave ignored intermediate diagnostics in the same directory:

```text
resolved-dgdr-v1beta1.yaml
resolved-sweeper.yaml
dgdr-v1beta1-dgd.yaml
sweeper-candidate.yaml
sweeper-aic-dgd.yaml
sweeper-direct-dgd.yaml
sweeper-<renderer>-error.txt
```

These files connect generation to the cluster test and help diagnose failures. They are not result
records and must not be committed. CI may retain them as temporary workflow artifacts.

## Validate generated DGDs on a cluster

After offline generation, connect `kubectl` to compatible hardware and run:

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

The cluster test discovers only supported cases that completed offline generation. For each
selected variant it:

1. Verifies that the cluster exposes enough GPUs from a compatible family.
2. Reads generated DGDs from the ignored diagnostic directory.
3. Reads the `reference` variant directly from the maintained recipe.
4. Applies any supporting resources from a multi-document recipe.
5. Reuses `tests/deploy/test_dgd.py` to wait for readiness and send an OpenAI-compatible request.
6. Cleans up and records the outcome in `report.json` and `report.md`.

The variants mean:

- `dgdr-v1beta1`: DGD generated by the existing profiler.
- `sweeper-aic`: Sweeper candidate materialized through AI Configurator.
- `sweeper-direct`: Sweeper candidate materialized by the direct renderer.
- `reference`: Maintained hand-tuned recipe from `case.yaml`.

This proves that a generated DGD can deploy and serve inference. It does not exercise the DGDR
resource or controller lifecycle.

## Run in GitHub Actions

Start the `Sweeper DGD comparison` workflow manually and provide a GPU SKU, recipe GPU budget, and
GPUs per node. The workflow runs the same offline command and uploads the ignored generated
directory for diagnosis.

The hosted runner models the supplied hardware. It does not have that GPU hardware, deploy DGDs, or
produce cluster-validation evidence.

## Contribute a hardware result

Normal runs remain ignored. To contribute results:

1. Run offline generation with a sanitized hardware profile and `--report`.
2. Run the Kubernetes validation for the generated, compatible cases.
3. Review `report.md` and `report.json` for sensitive information.
4. Copy only those two files into
   `results/<gpu-family>/<run-id>/<case>/`.
5. Add each report to `results/README.md` and open a pull request.

Use a run ID such as `<date>-<short-git-sha>-<github-handle>`. Do not commit intermediate
manifests, caches, model data, logs containing secrets, or Kubernetes credentials.

## Related test suites

- `tests/deploy/test_dgdr.py` tests the current DGDR API and controller lifecycle.
- `tests/deploy/test_dgdr_h100.py` is the existing fixed H100 compatibility matrix.
- `tests/deploy/test_dgd.py` supplies the DGD readiness and inference behavior reused here.
- `tests/deploy/test_sweeper_cases.py` connects this suite's generated DGDs to that DGD behavior.

These suites are complementary. This suite does not supersede or remove them.
