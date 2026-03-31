#!/usr/bin/env python

"""
Convert an existing absolute-action dataset to delta-action format.

Delta action: delta[t] = action[t] - observation.state[t]

This produces a new dataset where the model learns to predict positional
changes relative to the current state, rather than absolute target positions.

Usage:
    python -m lerobot.scripts.convert_to_delta_actions \
        --input_repo_id=local/eval_3_30_6000_test \
        --input_root=/home/enine/evo_datasets/test \
        --output_repo_id=local/eval_3_30_6000_test_delta \
        --output_root=/home/enine/evo_datasets/test_delta
"""

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_STATE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def convert_dataset_to_delta(
    input_repo_id: str,
    output_repo_id: str,
    input_root: str | None = None,
    output_root: str | None = None,
):
    """Convert an absolute-action dataset to delta-action format.

    For each timestep t:
        delta_action[t] = action[t] - observation.state[t]

    The observation data, images, and metadata remain unchanged.
    Only the action values are transformed.
    """
    logger.info(f"Loading input dataset: {input_repo_id} from {input_root}")
    input_ds = LeRobotDataset(input_repo_id, root=input_root)

    num_episodes = input_ds.meta.total_episodes
    num_frames = input_ds.meta.total_frames
    fps = input_ds.fps
    features = input_ds.features
    action_names = features[ACTION]["names"]
    num_action_dims = len(action_names)

    logger.info(f"Dataset: {num_episodes} episodes, {num_frames} frames, {fps} fps")
    logger.info(f"Action dims: {num_action_dims}, names: {action_names}")

    # Create output dataset with same features
    output_root_path = Path(output_root) if output_root else None
    output_ds = LeRobotDataset.create(
        output_repo_id,
        fps,
        root=output_root_path,
        robot_type=input_ds.meta.robot_type,
        features=features,
        use_videos=input_ds.meta.get("use_videos", False) if hasattr(input_ds.meta, "get") else False,
    )

    logger.info(f"Created output dataset: {output_repo_id} at {output_root}")

    # Process each episode
    for ep_idx in range(num_episodes):
        ep_start = input_ds.episode_data_index["from"][ep_idx].item()
        ep_end = input_ds.episode_data_index["to"][ep_idx].item()
        ep_length = ep_end - ep_start

        logger.info(f"Processing episode {ep_idx}/{num_episodes} ({ep_length} frames)")

        delta_stats = {"min": float("inf"), "max": float("-inf"), "mean_abs": 0.0}

        for frame_idx in range(ep_start, ep_end):
            frame = input_ds[frame_idx]

            # Extract state and action
            state = frame[OBS_STATE]  # shape: (state_dim,)
            action = frame[ACTION]    # shape: (action_dim,)

            # Compute delta: delta = action - state
            # Both state and action should have the same dimension for joint positions
            # For piper: 6 joints + 1 gripper = 7 dims
            if state.shape[0] != action.shape[0]:
                # If state has more dims (e.g., includes camera features), only use joint dims
                delta = action - state[:num_action_dims]
            else:
                delta = action - state

            # Track statistics
            delta_np = delta.numpy()
            delta_stats["min"] = min(delta_stats["min"], delta_np.min())
            delta_stats["max"] = max(delta_stats["max"], delta_np.max())
            delta_stats["mean_abs"] += np.abs(delta_np).mean()

            # Build output frame with delta action
            output_frame = {}
            for key, value in frame.items():
                if key == ACTION:
                    output_frame[key] = delta
                else:
                    output_frame[key] = value

            output_ds.add_frame(output_frame)

        delta_stats["mean_abs"] /= ep_length
        logger.info(
            f"  Episode {ep_idx} delta stats: "
            f"min={delta_stats['min']:.4f}, "
            f"max={delta_stats['max']:.4f}, "
            f"mean_abs={delta_stats['mean_abs']:.4f}"
        )

        output_ds.save_episode()

    output_ds.finalize()
    logger.info(f"Delta dataset saved to {output_root}")
    logger.info("IMPORTANT: You need to retrain the model with this delta dataset.")
    logger.info("IMPORTANT: At inference time, set --policy.use_delta_actions=true")


def main():
    parser = argparse.ArgumentParser(description="Convert absolute-action dataset to delta-action format")
    parser.add_argument("--input_repo_id", type=str, required=True)
    parser.add_argument("--input_root", type=str, default=None)
    parser.add_argument("--output_repo_id", type=str, required=True)
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()

    convert_dataset_to_delta(
        input_repo_id=args.input_repo_id,
        output_repo_id=args.output_repo_id,
        input_root=args.input_root,
        output_root=args.output_root,
    )


if __name__ == "__main__":
    main()
