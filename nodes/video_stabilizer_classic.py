"""
Feature-tracking video stabilizer node (Classic backend) for ComfyUI V3.

The implementation follows the requirements in docs/requirements/001-video-stabilizer.md:
 - CPU-only workflow using sparse feature tracking (GFTT + LK optical flow)
 - Deterministic transforms (translation/similarity/perspective) with automatic fallback
 - Framing controls (crop, crop+pad, expand) and mandatory padding mask emission
 - Metadata emission covering confidence, fallback events, and applied transforms
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from comfy_api.latest import io

from .stabilizer_core import stabilize_frames
from .stabilizer_utils import (
    _convert_masks_for_output,
    _normalize_video_input,
    _parse_padding_color,
    _reconstruct_video,
    FramingMode,
    StabilizationResult,
    TransformMode,
    VideoContext,
)

JSONType = io.Custom("JSON")


def _estimate_motion_pair(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    requested_mode: TransformMode,
) -> Tuple[np.ndarray, TransformMode, float, Dict[str, float]]:
    """Estimate geometric transform between consecutive frames with graceful fallback."""
    features = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=400,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=21,
    )
    if features is None or len(features) < 12:
        # Lack of tracks - return identity transform and let smoothing handle it.
        return np.eye(3, dtype=np.float32), "translation", 0.0, {}

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        features,
        None,
        winSize=(31, 31),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.01),
    )

    status = status.reshape(-1)
    good_prev = features[status == 1]
    good_curr = next_pts[status == 1]
    if len(good_prev) < 8:
        return np.eye(3, dtype=np.float32), "translation", 0.0, {}

    # The order defines fallback precedence.
    mode_priority: Dict[TransformMode, List[TransformMode]] = {
        "perspective": ["perspective", "similarity", "translation"],
        "similarity": ["similarity", "translation"],
        "translation": ["translation"],
    }
    tried_modes = mode_priority[requested_mode]

    for mode in tried_modes:
        if mode == "perspective" and len(good_prev) >= 4:
            matrix, inliers = cv2.findHomography(
                good_prev,
                good_curr,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.5,
                maxIters=2000,
                confidence=0.992,
            )
            if matrix is not None:
                confidence = float(inliers.sum()) / float(len(good_prev))
                if confidence < 0.15:
                    continue
                return matrix.astype(np.float32), "perspective", confidence, {}
        elif mode == "similarity" and len(good_prev) >= 3:
            matrix, inliers = cv2.estimateAffinePartial2D(
                good_prev,
                good_curr,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
                maxIters=2000,
                confidence=0.992,
            )
            if matrix is not None:
                confidence = float(inliers.sum()) / float(len(good_prev)) if inliers is not None else 0.0
                if confidence < 0.1:
                    continue
                affine3x3 = np.vstack([matrix, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
                return affine3x3.astype(np.float32), "similarity", confidence, {}
        elif mode == "translation":
            shifts = good_curr - good_prev
            if shifts.ndim > 2:
                shifts = shifts.reshape(-1, shifts.shape[-1])
            delta = np.median(shifts, axis=0).reshape(-1).astype(np.float32)
            tx = float(delta[0]) if delta.size > 0 else 0.0
            ty = float(delta[1]) if delta.size > 1 else 0.0
            matrix = np.array(
                [
                    [1.0, 0.0, tx],
                    [0.0, 1.0, ty],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            confidence = float(len(good_prev)) / float(len(features))
            return matrix, "translation", confidence, {}

    return np.eye(3, dtype=np.float32), "translation", 0.0, {}


def _stabilize_frames(
    context: VideoContext,
    framing_mode: FramingMode,
    transform_mode: TransformMode,
    camera_lock: bool,
    strength: float,
    smooth: float,
    keep_fov: float,
    padding_rgb: Tuple[int, int, int],
    frame_rate: float,
) -> StabilizationResult:
    return stabilize_frames(
        context, framing_mode, transform_mode, camera_lock, strength, smooth, keep_fov, padding_rgb, frame_rate,
        estimate_pair=_estimate_motion_pair, motion_source="estimated_classic",
    )


class VideoStabilizerClassic(io.ComfyNode):
    """Classic feature-tracking video stabilizer aligned with the V3 schema."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        schema = io.Schema(
            node_id="video_stabilizer_classic",
            display_name="Video Stabilizer Classic",
            category="Video/Stabilization",
            description=(
                "CPU-friendly video stabilization using sparse feature tracking with configurable transforms "
                "and framing, emitting both stabilized frames and a padding mask."
            ),
        )
        schema.inputs = [
            io.Image.Input("frames", display_name="Frames"),
            io.Float.Input(
                "frame_rate",
                default=16.0,
                min=1.0,
                step=0.1,
                display_name="Input FPS",
                tooltip="Frame rate in frames per second used to scale smoothing window.",
            ),
            io.Combo.Input(
                "framing_mode",
                options=["crop", "crop_and_pad", "expand"],
                default="crop_and_pad",
                display_name="Framing Mode",
                tooltip="Choose how to handle borders produced by stabilization.",
            ),
            io.Combo.Input(
                "transform_mode",
                options=["translation", "similarity", "perspective"],
                default="similarity",
                display_name="Transform Mode",
                tooltip="Select the geometric model used to estimate camera motion.",
            ),
            io.Boolean.Input(
                "camera_lock",
                default=False,
                display_name="Camera Lock",
                tooltip="Treat the shot as tripod-like by aggressively damping motion.",
            ),
            io.Float.Input(
                "strength",
                default=0.7,
                min=0.0,
                max=1.0,
                step=0.05,
                display_name="Strength",
                tooltip="Removal gain (0 keeps original motion, 1 removes it based on smoothing).",
                display_mode=io.NumberDisplay.slider,
            ),
            io.Float.Input(
                "smooth",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                display_name="Smooth",
                tooltip="Temporal smoothing amount applied to the estimated motion path.",
                display_mode=io.NumberDisplay.slider,
            ),
            io.Float.Input(
                "keep_fov",
                default=0.6,
                min=0.0,
                max=1.0,
                step=0.05,
                display_name="Keep FOV",
                tooltip=(
                    "[Crop only] How much of the original FOV to preserve (1.0 = no zoom, 0.0 = maximum zoom). "
                    "Ignored when framing_mode is crop_and_pad or expand."
                ),
                display_mode=io.NumberDisplay.slider,
            ),
            io.Color.Input(
                "padding_color",
                default="#7F7F7F",
                display_name="Padding Color",
                tooltip="HEX padding color applied in crop_and_pad / expand (e.g. #404040).",
            ),
        ]
        schema.outputs = [
            io.Image.Output("frames_stabilized", display_name="Stabilized Frames"),
            io.Mask.Output("padding_mask", display_name="Padding Mask"),
            JSONType.Output("meta", display_name="Motion Meta"),
        ]
        return schema

    @classmethod
    def execute(
        cls,
        frames: Any,
        frame_rate: float,
        framing_mode: FramingMode,
        transform_mode: TransformMode,
        camera_lock: bool,
        strength: float,
        smooth: float,
        keep_fov: float,
        padding_color: str,
    ) -> io.NodeOutput:
        context = _normalize_video_input(frames)
        padding_rgb = _parse_padding_color(padding_color)
        result = _stabilize_frames(
            context=context,
            framing_mode=framing_mode,
            transform_mode=transform_mode,
            camera_lock=camera_lock,
            strength=strength,
            smooth=smooth,
            keep_fov=keep_fov,
            padding_rgb=padding_rgb,
            frame_rate=frame_rate,
        )

        video_payload = _reconstruct_video(result.frames)
        mask_payload = _convert_masks_for_output(result.masks)

        return io.NodeOutput(video_payload, mask_payload, result.meta)
