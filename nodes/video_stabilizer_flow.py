"""
Dense optical flow-based video stabilizer node for ComfyUI V3.

Implements the requirements in docs/requirements/002-video-stabilizer-flow.md:
 - Reuses the same public schema as the classic tracker node
 - Estimates motion using dense optical flow (DIS by default, TV-L1 fallback)
 - Shares framing/metadata semantics with the classic stabilizer
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Tuple

import cv2
import numpy as np

try:
    import cv2.optflow  # type: ignore[attr-defined]
    _HAS_OPTFLOW = True
except ImportError:  # contrib module, absent from opencv-python-headless
    _HAS_OPTFLOW = False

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


def _create_flow_backend(backend: Literal["DIS", "TVL1"]) -> Any:
    if backend == "TVL1":
        if not _HAS_OPTFLOW:
            raise RuntimeError("OpenCV TV-L1 optical flow is unavailable (cv2.optflow missing).")
        return cv2.optflow.DualTVL1OpticalFlow_create()

    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(2)
    dis.setPatchSize(8)
    dis.setPatchStride(4)
    dis.setUseSpatialPropagation(True)
    return dis


def _select_flow_backend() -> Tuple[str, Any | None, str | None]:
    try:
        return "DIS", _create_flow_backend("DIS"), None
    except Exception as exc:
        dis_error = str(exc) or exc.__class__.__name__

    if _HAS_OPTFLOW:
        try:
            return "TVL1", _create_flow_backend("TVL1"), f"DIS unavailable ({dis_error}); using TV-L1."
        except Exception as exc:
            tvl1_error = str(exc) or exc.__class__.__name__
            return (
                "phase_correlate",
                None,
                f"DIS unavailable ({dis_error}); TV-L1 unavailable ({tvl1_error}); using phase correlation.",
            )

    return "phase_correlate", None, f"DIS unavailable ({dis_error}); cv2.optflow missing; using phase correlation."


def _estimate_motion_phase_correlate(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[np.ndarray, TransformMode, float, float]:
    try:
        shift, response = cv2.phaseCorrelate(prev_gray.astype(np.float32), curr_gray.astype(np.float32))
        tx, ty = float(shift[0]), float(shift[1])
        confidence = float(response)
        if not (np.isfinite(tx) and np.isfinite(ty) and np.isfinite(confidence)):
            raise ValueError("phase correlation returned non-finite values")
    except Exception:
        tx = 0.0
        ty = 0.0
        confidence = 0.0

    matrix = np.array(
        [
            [1.0, 0.0, tx],
            [0.0, 1.0, ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return matrix, "translation", confidence, 0.0


def _estimate_motion_flow(
    backend_obj: Any,
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    requested_mode: TransformMode,
    sample_step: int = 8,
) -> Tuple[np.ndarray, TransformMode, float, float]:
    flow = backend_obj.calc(prev_gray, curr_gray, None)
    h, w = prev_gray.shape
    ys = np.arange(0, h, sample_step, dtype=np.int32)
    xs = np.arange(0, w, sample_step, dtype=np.int32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    prev_points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1).astype(np.float32)
    flow_samples = flow[grid_y, grid_x].reshape(-1, 2)
    curr_points = prev_points + flow_samples

    # Remove invalid points (NaN / inf)
    valid = np.isfinite(curr_points).all(axis=1)
    prev_valid = prev_points[valid]
    curr_valid = curr_points[valid]
    if len(prev_valid) < 12:
        return np.eye(3, dtype=np.float32), "translation", 0.0, 0.0

    mode_priority: Dict[TransformMode, List[TransformMode]] = {
        "perspective": ["perspective", "similarity", "translation"],
        "similarity": ["similarity", "translation"],
        "translation": ["translation"],
    }
    for mode in mode_priority[requested_mode]:
        if mode == "perspective" and len(prev_valid) >= 4:
            matrix, inliers = cv2.findHomography(
                prev_valid,
                curr_valid,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.5,
                maxIters=2000,
                confidence=0.992,
            )
            if matrix is not None and inliers is not None:
                confidence = float(inliers.sum()) / float(len(prev_valid))
                if confidence >= 0.15:
                    residuals = np.abs((prev_valid @ matrix[:2, :2].T + matrix[:2, 2]) - curr_valid)
                    return matrix.astype(np.float32), "perspective", confidence, float(residuals.mean())
        elif mode == "similarity" and len(prev_valid) >= 3:
            matrix, inliers = cv2.estimateAffinePartial2D(
                prev_valid,
                curr_valid,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
                maxIters=2000,
                confidence=0.992,
            )
            if matrix is not None:
                confidence = float(inliers.sum()) / float(len(prev_valid)) if inliers is not None else 0.0
                if confidence >= 0.1:
                    affine3x3 = np.vstack([matrix, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
                    residuals = np.abs((prev_valid @ matrix[:, :2].T + matrix[:, 2]) - curr_valid)
                    return affine3x3.astype(np.float32), "similarity", confidence, float(residuals.mean())
        elif mode == "translation":
            shifts = curr_valid - prev_valid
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
            confidence = float(len(prev_valid)) / float(len(prev_points))
            residuals = np.abs((prev_valid + np.array([tx, ty], dtype=np.float32)) - curr_valid)
            return matrix, "translation", confidence, float(residuals.mean())

    return np.eye(3, dtype=np.float32), "translation", 0.0, 0.0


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
    flow_backend, backend_obj, flow_fallback_reason = _select_flow_backend()

    def estimate_pair(prev_gray: np.ndarray, curr_gray: np.ndarray, mode: TransformMode):
        if backend_obj is None:
            matrix, used_mode, confidence, residual = _estimate_motion_phase_correlate(prev_gray, curr_gray)
        else:
            matrix, used_mode, confidence, residual = _estimate_motion_flow(backend_obj, prev_gray, curr_gray, mode)
        return matrix, used_mode, confidence, {"residual": residual}

    return stabilize_frames(
        context, framing_mode, transform_mode, camera_lock, strength, smooth, keep_fov, padding_rgb, frame_rate,
        estimate_pair=estimate_pair, motion_source="estimated_flow",
        backend_meta={"flow_backend": flow_backend, "flow_fallback_reason": flow_fallback_reason},
    )


class VideoStabilizerFlow(io.ComfyNode):
    """Dense optical flow-based stabilizer aligned with the V3 schema."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        schema = io.Schema(
            node_id="video_stabilizer_flow",
            display_name="Video Stabilizer Flow",
            category="Video/Stabilization",
            description=(
                "CPU-friendly video stabilization using dense optical flow with configurable transforms "
                "and framing, emitting stabilized frames, a padding mask, and motion diagnostics."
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
                tooltip="Choose how borders produced by stabilization are handled.",
            ),
            io.Combo.Input(
                "transform_mode",
                options=["translation", "similarity", "perspective"],
                default="similarity",
                display_name="Transform Mode",
                tooltip="Select the geometric model fitted to the optical flow.",
            ),
            io.Boolean.Input(
                "camera_lock",
                default=False,
                display_name="Camera Lock",
                tooltip="Aggressively pull the motion curve toward a locked tripod-like solution.",
            ),
            io.Float.Input(
                "strength",
                default=0.7,
                min=0.0,
                max=1.0,
                step=0.05,
                display_name="Strength",
                tooltip="Removal gain (0 keeps original motion, 1 removes it using the smoothed motion curve).",
                display_mode=io.NumberDisplay.slider,
            ),
            io.Float.Input(
                "smooth",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                display_name="Smooth",
                tooltip="Temporal smoothing amount applied to the motion curve before removal.",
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
