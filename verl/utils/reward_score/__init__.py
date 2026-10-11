# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
"""HHSD reward routing.

The task families shipped by this repository are public reward targets.  The
actual verifier implementations live in :mod:`hhsd.tasks` and are shared by
dataset generation, hint filtering, training, and evaluation.
"""

from verl.utils.import_utils import deprecated


def default_compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    **_kwargs,
):
    from hhsd.tasks import compute_score

    return compute_score(
        data_source=str(data_source),
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
    )


@deprecated("verl.utils.reward_score.default_compute_score")
def _default_compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return default_compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs)


__all__ = ["default_compute_score"]
