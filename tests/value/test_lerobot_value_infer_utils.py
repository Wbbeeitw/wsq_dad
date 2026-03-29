#!/usr/bin/env python

import numpy as np
import pytest

from lerobot.scripts.lerobot_value_infer import (
    _binarize_advantages,
    _binarize_advantages_by_bucket,
    _compute_dense_rewards_from_targets,
    _compute_n_step_advantages,
    _compute_task_bucket_thresholds,
    _compute_task_thresholds,
    _compute_time_bucket_indices,
    _resolve_task_bucket_overrides,
)
from lerobot.values.pistar06.modeling_pistar06 import EpisodeTargetInfo


def test_compute_dense_rewards_from_targets_terminal_handling():
    episode_indices = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 0, 1], dtype=np.int64)
    targets = np.array([-0.6, -0.4, -0.2, -0.8, -0.5], dtype=np.float32)

    rewards = _compute_dense_rewards_from_targets(targets, episode_indices, frame_indices)
    expected = np.array([-0.2, -0.2, -0.2, -0.3, -0.5], dtype=np.float32)
    assert np.allclose(rewards, expected)


def test_compute_n_step_advantages_simple_case():
    rewards = np.array([-0.2, -0.2, -0.2], dtype=np.float32)
    values = np.array([-0.5, -0.3, -0.1], dtype=np.float32)
    episode_indices = np.array([0, 0, 0], dtype=np.int64)
    frame_indices = np.array([0, 1, 2], dtype=np.int64)

    advantages = _compute_n_step_advantages(
        rewards=rewards,
        values=values,
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        n_step=2,
    )

    expected = np.array([0.0, -0.1, -0.1], dtype=np.float32)
    assert np.allclose(advantages, expected)


def test_compute_task_thresholds_and_binarize_with_interventions():
    task_indices = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    advantages = np.array([-0.4, -0.1, 0.3, -0.2, 0.2], dtype=np.float32)
    interventions = np.array([0, 1, 0, 0, 0], dtype=np.float32)

    thresholds = _compute_task_thresholds(task_indices, advantages, positive_ratio=0.5)

    indicators = _binarize_advantages(
        task_indices=task_indices,
        advantages=advantages,
        thresholds=thresholds,
        interventions=interventions,
        force_intervention_positive=True,
    )

    assert indicators.tolist() == [0, 1, 1, 0, 1]


def test_compute_time_bucket_indices_uses_task_specific_bucket_overrides():
    episode_indices = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    episode_info = {
        0: EpisodeTargetInfo(episode_index=0, task_index=0, length=4, success=True),
        1: EpisodeTargetInfo(episode_index=1, task_index=1, length=4, success=True),
    }
    task_index_to_name = {0: "pick", 1: "insert"}
    bucket_overrides = _resolve_task_bucket_overrides(
        default_num_buckets=2,
        num_buckets_by_task={"insert": 4},
        task_index_to_name=task_index_to_name,
    )

    bucket_indices = _compute_time_bucket_indices(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_info=episode_info,
        default_num_buckets=2,
        bucket_overrides=bucket_overrides,
    )

    assert bucket_indices.tolist() == [0, 0, 1, 1, 0, 1, 2, 3]


def test_compute_time_bucket_indices_unknown_override_task_raises():
    with pytest.raises(KeyError, match="unknown task"):
        _resolve_task_bucket_overrides(
            default_num_buckets=2,
            num_buckets_by_task={"missing_task": 3},
            task_index_to_name={0: "pick"},
        )


def test_bucketed_thresholds_select_positive_samples_from_each_stage():
    task_indices = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
    episode_indices = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    advantages = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0], dtype=np.float32)
    interventions = np.zeros_like(advantages, dtype=np.float32)
    episode_info = {0: EpisodeTargetInfo(episode_index=0, task_index=0, length=6, success=True)}

    bucket_indices = _compute_time_bucket_indices(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_info=episode_info,
        default_num_buckets=2,
    )
    global_thresholds = _compute_task_thresholds(task_indices, advantages, positive_ratio=1.0 / 3.0)
    bucket_thresholds = _compute_task_bucket_thresholds(
        task_indices=task_indices,
        bucket_indices=bucket_indices,
        advantages=advantages,
        positive_ratio=1.0 / 3.0,
        global_thresholds=global_thresholds,
        anneal_eta=0.0,
        min_bucket_samples=1,
        fallback_to_global_threshold=True,
    )

    global_indicators = _binarize_advantages(
        task_indices=task_indices,
        advantages=advantages,
        thresholds=global_thresholds,
        interventions=interventions,
        force_intervention_positive=False,
    )
    bucketed_indicators = _binarize_advantages_by_bucket(
        task_indices=task_indices,
        bucket_indices=bucket_indices,
        advantages=advantages,
        global_thresholds=global_thresholds,
        bucket_thresholds=bucket_thresholds,
        interventions=interventions,
        force_intervention_positive=False,
    )

    assert global_indicators.tolist() == [0, 0, 0, 0, 1, 1]
    assert bucketed_indicators.tolist() == [0, 0, 1, 0, 0, 1]


def test_bucketed_thresholds_with_single_bucket_match_global_thresholding():
    task_indices = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    episode_indices = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    advantages = np.array([-0.4, -0.1, 0.3, -0.2, 0.0, 0.2], dtype=np.float32)
    interventions = np.array([0, 0, 0, 0, 1, 0], dtype=np.float32)
    episode_info = {
        0: EpisodeTargetInfo(episode_index=0, task_index=0, length=3, success=True),
        1: EpisodeTargetInfo(episode_index=1, task_index=1, length=3, success=True),
    }

    global_thresholds = _compute_task_thresholds(task_indices, advantages, positive_ratio=0.5)
    global_indicators = _binarize_advantages(
        task_indices=task_indices,
        advantages=advantages,
        thresholds=global_thresholds,
        interventions=interventions,
        force_intervention_positive=True,
    )

    bucket_indices = _compute_time_bucket_indices(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_info=episode_info,
        default_num_buckets=1,
    )
    bucket_thresholds = _compute_task_bucket_thresholds(
        task_indices=task_indices,
        bucket_indices=bucket_indices,
        advantages=advantages,
        positive_ratio=0.5,
        global_thresholds=global_thresholds,
        anneal_eta=0.0,
        min_bucket_samples=1,
        fallback_to_global_threshold=True,
    )
    bucketed_indicators = _binarize_advantages_by_bucket(
        task_indices=task_indices,
        bucket_indices=bucket_indices,
        advantages=advantages,
        global_thresholds=global_thresholds,
        bucket_thresholds=bucket_thresholds,
        interventions=interventions,
        force_intervention_positive=True,
    )

    assert bucketed_indicators.tolist() == global_indicators.tolist()


def test_bucketed_thresholds_eta_one_reduces_to_global_thresholding():
    task_indices = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
    episode_indices = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    advantages = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0], dtype=np.float32)
    episode_info = {0: EpisodeTargetInfo(episode_index=0, task_index=0, length=6, success=True)}

    bucket_indices = _compute_time_bucket_indices(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_info=episode_info,
        default_num_buckets=2,
    )
    global_thresholds = _compute_task_thresholds(task_indices, advantages, positive_ratio=1.0 / 3.0)
    bucket_thresholds = _compute_task_bucket_thresholds(
        task_indices=task_indices,
        bucket_indices=bucket_indices,
        advantages=advantages,
        positive_ratio=1.0 / 3.0,
        global_thresholds=global_thresholds,
        anneal_eta=1.0,
        min_bucket_samples=1,
        fallback_to_global_threshold=True,
    )

    assert bucket_thresholds[0][0] == pytest.approx(global_thresholds[0])
    assert bucket_thresholds[0][1] == pytest.approx(global_thresholds[0])


def test_bucketed_thresholds_small_buckets_fallback_to_global_threshold():
    task_indices = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
    episode_indices = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    advantages = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0], dtype=np.float32)
    episode_info = {0: EpisodeTargetInfo(episode_index=0, task_index=0, length=6, success=True)}

    bucket_indices = _compute_time_bucket_indices(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_info=episode_info,
        default_num_buckets=2,
    )
    global_thresholds = _compute_task_thresholds(task_indices, advantages, positive_ratio=1.0 / 3.0)
    bucket_thresholds = _compute_task_bucket_thresholds(
        task_indices=task_indices,
        bucket_indices=bucket_indices,
        advantages=advantages,
        positive_ratio=1.0 / 3.0,
        global_thresholds=global_thresholds,
        anneal_eta=0.0,
        min_bucket_samples=4,
        fallback_to_global_threshold=True,
    )

    assert bucket_thresholds[0][0] == pytest.approx(global_thresholds[0])
    assert bucket_thresholds[0][1] == pytest.approx(global_thresholds[0])
