<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributed Sweeper results

This directory indexes sanitized phase-status reports from the issue #8469 recipe matrix. Reports
identify the tested revision and hardware; generated manifests and profiler diagnostics do not
belong here.

## Result index

| GPU SKU | Case | Scope | Tested by | Revision | Report |
| --- | --- | --- | --- | --- | --- |
| H100 SXM | `qwen3-32b-fp8-trtllm-agg` | Cluster validation | ashnamehrotra | `2c3ccc681e` | [2026-08-31](h100/2026-08-31-2c3ccc681e-ashnamehrotra/qwen3-32b-fp8-trtllm-agg/report.md) |

## Contribution requirements

A result contribution must include `report.md` and `report.json` under:

```text
<gpu-sku>/<run-id>/<case>/
```

Use a stable run ID such as `<date>-<short-git-sha>-<contributor>`. Remove sensitive cluster
metadata before committing the files. Add one row to the index for each report.

The generation runner writes `offline-generation` and reports each profiler, search, and
materialization phase independently. Unsupported matrix entries remain visible as `unsupported`;
hardware outside a recipe row is `not-applicable`. The Kubernetes test changes the scope to
`cluster-validation` after it deploys a generated DGD, waits for readiness, and serves a validated
inference request. A cluster report can contain multiple variant outcomes.
