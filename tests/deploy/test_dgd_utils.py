# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.deploy.dgd_utils import SCHEMA_V1ALPHA1, SCHEMA_V1BETA1, ServiceSpec

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]


def test_model_resolves_shell_variable_from_v1alpha1_container_env() -> None:
    service = ServiceSpec(
        "Worker",
        {
            "extraPodSpec": {
                "mainContainer": {
                    "args": ["--model-path", "${MODEL_PATH}"],
                    "env": [{"name": "MODEL_PATH", "value": "Qwen/Qwen3-32B-FP8"}],
                }
            }
        },
        schema=SCHEMA_V1ALPHA1,
    )

    assert service.model == "Qwen/Qwen3-32B-FP8"


def test_model_resolves_shell_variable_from_v1beta1_container_env() -> None:
    service = ServiceSpec(
        "Worker",
        {
            "podTemplate": {
                "spec": {
                    "containers": [
                        {
                            "name": "main",
                            "args": ["--model", "$MODEL_ID"],
                            "env": [
                                {
                                    "name": "MODEL_ID",
                                    "value": "Qwen/Qwen3-32B-FP8",
                                }
                            ],
                        }
                    ]
                }
            }
        },
        schema=SCHEMA_V1BETA1,
    )

    assert service.model == "Qwen/Qwen3-32B-FP8"
