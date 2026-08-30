<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributed Sweeper results

This directory indexes sanitized result reports generated from the Sweeper DGD comparison cases.
Reports describe the tested revision and hardware instead of defining a canonical hardware
baseline.

## Result index

| GPU SKU | Case | Scope | Tested by | Revision | Report |
| --- | --- | --- | --- | --- | --- |

## Contribution requirements

A result contribution must include `report.md` and `report.json` under:

```text
<gpu-sku>/<run-id>/<case>/
```

Use a stable run ID such as `<date>-<short-git-sha>-<contributor>`. Remove sensitive cluster
metadata before committing the files. Add one row to the index for each report.

The generation runner writes `offline-generation`. The Kubernetes test changes the scope to
`cluster-validation` after it deploys a DGD, waits for readiness, and serves a validated inference
request. A cluster report can contain multiple variant outcomes.
