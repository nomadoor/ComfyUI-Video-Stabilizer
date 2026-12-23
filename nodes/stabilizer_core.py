"""Stabilization shared by the Classic and Flow nodes: everything except how motion between two frames is estimated."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np

import comfy.model_management as model_management
from comfy.utils import ProgressBar

from .motion_meta import applied_motion_meta_from_stabilization_warp
from .stabilizer_utils import (
    _build_stabilization_warp_meta,
    _compute_bounding_boxes,
    _compute_crop_with_keep_fov_parametric,
    _make_gray_for_estimation,
    _matrix_to_params,
    _min_content_ratio,
    _params_to_matrix,
    _prepare_expand_transform,
    _refine_no_padding_crop,
    _rescale_transform_to_full,
    _smooth_path,
    _valid_fps,
    _working_estimation_size,
    FramingMode,
    StabilizationResult,
    TransformMode,
    VideoContext,
)

logger = logging.getLogger(__name__)

# (previous gray, current gray, requested mode) -> (3x3 matrix, mode used, confidence, extra per-transition metadata)
PairEstimator = Callable[[np.ndarray, np.ndarray, TransformMode], Tuple[np.ndarray, TransformMode, float, Dict[str, float]]]


def _attach_motion_meta(meta: Dict[str, Any], fps: float, source: str) -> Dict[str, Any]:
    try:
        meta["motion_meta"] = applied_motion_meta_from_stabilization_warp(meta["stabilization_warp"], fps=fps, source=source)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        logger.debug("Failed to derive motion_meta from stabilization_warp.", exc_info=True)
    return meta


# Alignment below this can be a cut, if the transitions around it align better by at least the margin.
# Fast pans and passing objects also align badly, but over several transitions in a row.
_CUT_SIMILARITY = 0.5
_CUT_MARGIN = 0.25


def _alignment_similarity(prev_gray: np.ndarray, curr_gray: np.ndarray, matrix: np.ndarray) -> float:
    """Correlation of the two frames, unmoved or aligned with ``matrix``, whichever is higher."""
    prev = cv2.GaussianBlur(prev_gray, (0, 0), 2)
    curr = cv2.GaussianBlur(curr_gray, (0, 0), 2)
    size = (prev.shape[1], prev.shape[0])
    # Letterbox bars match in any two shots and would hide the cut between them.
    x, y, w, h = cv2.boundingRect(cv2.compare(cv2.max(prev, curr), 20, cv2.CMP_GT))
    if w == 0:
        return 1.0  # black in both frames
    picture = np.s_[y:y + h, x:x + w]

    def correlation(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
        mean_a, std_a = (float(v[0, 0]) for v in cv2.meanStdDev(a, mask=valid))
        mean_b, std_b = (float(v[0, 0]) for v in cv2.meanStdDev(b, mask=valid))
        if std_a < 1.0 and std_b < 1.0:
            return 1.0  # flat in both frames
        if min(std_a, std_b) < 1e-3:
            return 0.0
        return (cv2.mean(a * b, mask=valid)[0] - mean_a * mean_b) / (std_a * std_b)

    prev, curr = prev.astype(np.float32), curr.astype(np.float32)
    unmoved = correlation(prev[picture], curr[picture])
    valid = cv2.warpPerspective(np.full(prev.shape, 255, dtype=np.uint8), matrix, size, flags=cv2.INTER_NEAREST)[picture]
    if cv2.countNonZero(valid) < 0.2 * valid.size:
        return unmoved
    return max(unmoved, correlation(cv2.warpPerspective(prev, matrix, size)[picture], curr[picture], valid))


def _find_breaks(similarities: List[float]) -> List[Tuple[int, int]]:
    """Return (first, last) transition indices of isolated drops: a cut, or the two sides of a single odd frame."""
    breaks: List[Tuple[int, int]] = []
    first = 0
    while first < len(similarities):
        last = first
        while last < len(similarities) and similarities[last] < _CUT_SIMILARITY:
            last += 1
        if 1 <= last - first <= 2:
            around = similarities[max(0, first - 1):first] + similarities[last:last + 1]
            if min(around, default=1.0) > max(similarities[first:last]) + _CUT_MARGIN:
                breaks.append((first, last - 1))
        first = last + 1
    return breaks


def stabilize_frames(
    context: VideoContext,
    framing_mode: FramingMode,
    transform_mode: TransformMode,
    camera_lock: bool,
    strength: float,
    smooth: float,
    keep_fov: float,
    padding_rgb: Tuple[int, int, int],
    frame_rate: float,
    estimate_pair: PairEstimator,
    motion_source: str,
    backend_meta: Dict[str, Any] | None = None,
) -> StabilizationResult:
    """Estimate the camera path with ``estimate_pair``, smooth it, and warp the frames.

    ``backend_meta`` is copied into the output metadata as is.
    """
    backend_meta = backend_meta or {}
    frames = context.frames
    total_frames = len(frames)
    fps_effective = float(max(1.0, _valid_fps(frame_rate)))
    fps_requested = float(frame_rate)

    def _check_interrupt() -> None:
        model_management.throw_exception_if_processing_interrupted()

    # Progress spans the motion-estimation pass (n-1 transitions) and the final
    # warp pass (n frames) so the bar advances during the heavy pre-processing
    # instead of sitting idle until warping begins.
    estimation_steps = max(0, total_frames - 1)
    progress_total = estimation_steps + total_frames
    pbar = ProgressBar(progress_total)
    progress_done = 0
    progress_stride = 10
    progress_pending = 0

    if len(frames) == 1:
        zero_mask = np.zeros((context.height, context.width, 1), dtype=np.float32)
        meta = {
            "frames": 1,
            "note": "Single-frame input; bypassed stabilization.",
            "transform_mode": transform_mode,
            "framing_mode": framing_mode,
            "keep_fov_applied": False,
            **backend_meta,
            "stabilization_warp": _build_stabilization_warp_meta(
                source_size=(context.width, context.height),
                output_size=(context.width, context.height),
                framing_mode=framing_mode,
                applied_matrices=[np.eye(3, dtype=np.float32)],
            ),
            "fps_requested": fps_requested,
            "fps_effective": fps_effective,
        }
        pbar.update_absolute(progress_total, progress_total)
        return StabilizationResult(frames, [zero_mask], _attach_motion_meta(meta, fps_effective, motion_source))

    working_size = _working_estimation_size(context.width, context.height)
    gray_frames = [_make_gray_for_estimation(frame, working_size) for frame in frames]
    base_mode = transform_mode

    delta_params: List[np.ndarray] = []
    matrices: List[np.ndarray] = []
    confidences: List[float] = []
    modes_used: List[TransformMode] = []
    pair_extras: List[Dict[str, float]] = []
    similarities: List[float] = []

    for idx in range(1, len(frames)):
        # Every pair starts from the requested mode: a fallback on one featureless
        # frame (a fade, a black frame) must not lower the mode of the rest.
        matrix, used_mode, confidence, extras = estimate_pair(gray_frames[idx - 1], gray_frames[idx], transform_mode)
        similarities.append(_alignment_similarity(gray_frames[idx - 1], gray_frames[idx], matrix))
        if working_size is not None:
            matrix = _rescale_transform_to_full(matrix, (context.width, context.height), working_size)
        matrices.append(matrix)
        confidences.append(confidence)
        modes_used.append(used_mode)
        pair_extras.append(extras)
        delta_params.append(_matrix_to_params(matrix, base_mode))
        progress_pending += 1
        if progress_pending >= progress_stride or idx == len(frames) - 1:
            progress_done += progress_pending
            pbar.update_absolute(progress_done, progress_total)
            progress_pending = 0
        _check_interrupt()

    # Motion measured across a cut or a flash is meaningless and would bend the path around it.
    scene_cuts: List[int] = []  # index of the first frame of each new shot
    for first, last in _find_breaks(similarities):
        for transition in range(first, last + 1):
            matrices[transition] = np.eye(3, dtype=np.float32)
            confidences[transition] = 0.0
            delta_params[transition] = np.zeros_like(delta_params[transition])
        if last > first:
            before, after = gray_frames[first], gray_frames[last + 1]
            matrix, used_mode, confidence, extras = estimate_pair(before, after, transform_mode)
            _check_interrupt()
            if _alignment_similarity(before, after, matrix) >= _CUT_SIMILARITY:
                # The same shot continues after one odd frame: carry the motion over it.
                if working_size is not None:
                    matrix = _rescale_transform_to_full(matrix, (context.width, context.height), working_size)
                matrices[last], modes_used[last], confidences[last], pair_extras[last] = matrix, used_mode, confidence, extras
                delta_params[last] = _matrix_to_params(matrix, base_mode)
                continue
        scene_cuts.extend(range(first + 1, last + 2))

    del gray_frames  # grayscale copies are only needed during estimation

    path = np.zeros((len(frames), delta_params[0].shape[0]), dtype=np.float64)
    for idx, delta in enumerate(delta_params, start=1):
        path[idx] = path[idx - 1] + delta

    strength = float(np.clip(strength, 0.0, 1.0))
    smooth = float(np.clip(smooth, 0.0, 1.0))

    if camera_lock:
        smooth = max(smooth, 0.85)
    shots = list(zip([0, *scene_cuts], [*scene_cuts, len(path)]))
    target_path = np.empty_like(path)
    for start, end in shots:
        shot = path[start:end]
        if camera_lock:
            target_path[start:end] = shot[0]
        else:
            target_path[start:end] = shot + strength * (_smooth_path(shot, smooth, fps_effective) - shot)

    diffs = target_path - path
    delta_params_full: List[np.ndarray] = [diff.copy() for diff in diffs]

    keep_fov_clamped = float(np.clip(keep_fov, 0.0, 1.0))
    keep_fov_applied = framing_mode == "crop" and keep_fov_clamped > 1e-6
    stabilization_scale = 1.0
    keep_fov_status = "disabled"
    keep_fov_note: str | None = None
    keep_fov_effective_value = 1.0
    crop_origin: List[float] = [0.0, 0.0]
    crop_size: List[float] = [float(context.width), float(context.height)]

    final_matrices: List[np.ndarray]
    apply_matrices: List[np.ndarray]

    if framing_mode == "crop":
        if keep_fov_clamped >= 0.9999:
            zero_mask = np.zeros((context.height, context.width, 1), dtype=np.float32)
            meta = {
                "frames": len(frames),
                "note": "keep_fov~=1.0 in crop mode; returning original frames.",
                "transform_mode_requested": transform_mode,
                "transform_mode_applied": "identity",
                "camera_lock": camera_lock,
                "strength": strength,
                "strength_effective": 0.0,
                "smooth": smooth,
                "fps_requested": fps_requested,
                "fps_effective": fps_effective,
                "framing": {
                    "mode": framing_mode,
                    "input_size": [context.width, context.height],
                    "keep_fov_requested": keep_fov_clamped,
                    "keep_fov_effective": 1.0,
                    "min_content_ratio": 1.0,
                    "padding_color_rgb": [int(c) for c in padding_rgb],
                    "stabilization_scale": 0.0,
                },
                "keep_fov_applied": False,
                **backend_meta,
                "stabilization_warp": _build_stabilization_warp_meta(
                    source_size=(context.width, context.height),
                    output_size=(context.width, context.height),
                    framing_mode=framing_mode,
                    applied_matrices=[np.eye(3, dtype=np.float32) for _ in frames],
                ),
                "estimated_motion": {
                    "per_transition": [],
                    "scene_cuts": scene_cuts,
                    "path": path.tolist(),
                    "target_path": target_path.tolist(),
                    "target_path_effective": path.tolist(),
                },
                "padding_fraction_mean": 0.0,
                "padding_fraction_max": 0.0,
            }
            pbar.update_absolute(progress_total, progress_total)
            return StabilizationResult(frames, [zero_mask] * len(frames), _attach_motion_meta(meta, fps_effective, motion_source))

        safety_margin_px = max(0.5, 0.02 * max(context.width, context.height))
        (
            final_matrices,
            apply_matrices,
            keep_fov_effective_value,
            keep_fov_status,
            keep_fov_note,
            stabilization_scale,
            crop_origin,
            crop_size,
        ) = _compute_crop_with_keep_fov_parametric(
            _params_to_matrix,
            base_mode,
            delta_params_full,
            context.width,
            context.height,
            keep_fov_clamped,
            safety_margin_px,
            interrupt_check=_check_interrupt,
        )
        (
            final_matrices,
            crop_origin,
            crop_size,
            keep_fov_effective_value,
        ) = _refine_no_padding_crop(
            final_matrices,
            context.width,
            context.height,
            safety_shrink_px=1,
            interrupt_check=_check_interrupt,
        )
        output_size = (context.width, context.height)
    else:
        apply_matrices = [_params_to_matrix(diff, base_mode) for diff in delta_params_full]
        final_matrices = apply_matrices
        output_size = (context.width, context.height)

    mins, maxs = _compute_bounding_boxes(apply_matrices, context.width, context.height)

    framing_meta: Dict[str, Any] = {
        "mode": framing_mode,
        "input_size": [context.width, context.height],
        "padding_color_rgb": [int(c) for c in padding_rgb],
        "min_content_ratio": _min_content_ratio(mins, maxs, context.width, context.height),
    }

    if framing_mode == "crop":
        framing_meta.update(
            {
                "keep_fov_status": keep_fov_status,
                "keep_fov_effective": keep_fov_effective_value,
                "crop_origin": crop_origin,
                "crop_size": crop_size,
                "actual_content_ratio": keep_fov_effective_value,
                "stabilization_scale": float(stabilization_scale),
            }
        )
        if keep_fov_applied:
            framing_meta["keep_fov_requested"] = keep_fov_clamped
        if keep_fov_note:
            framing_meta["keep_fov_note"] = keep_fov_note
    elif framing_mode == "crop_and_pad":
        # Each shot is centred on its own; the metadata describes the one that keeps the least content.
        final_matrices = []
        shots_meta: List[Dict[str, Any]] = []
        for start, end in shots:
            x0, y0 = (float(v) for v in np.max(mins[start:end], axis=0))
            x1, y1 = (float(v) for v in np.min(maxs[start:end], axis=0))
            intersection_w = max(1.0, x1 - x0)
            intersection_h = max(1.0, y1 - y0)
            offset_x = context.width * 0.5 - (x0 + x1) * 0.5
            offset_y = context.height * 0.5 - (y0 + y1) * 0.5
            translate_matrix = np.array(
                [
                    [1.0, 0.0, offset_x],
                    [0.0, 1.0, offset_y],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            final_matrices.extend(translate_matrix @ mat for mat in apply_matrices[start:end])
            shots_meta.append(
                {
                    "safe_region_origin": [x0, y0],
                    "safe_region_size": [intersection_w, intersection_h],
                    "actual_content_ratio": min(intersection_w / context.width, intersection_h / context.height),
                    "center_offset": [offset_x, offset_y],
                    "min_content_ratio": _min_content_ratio(mins[start:end], maxs[start:end], context.width, context.height),
                }
            )
        framing_meta.update(min(shots_meta, key=lambda shot_meta: shot_meta["actual_content_ratio"]))
    else:
        translate_matrix, output_size = _prepare_expand_transform(mins, maxs)
        final_matrices = [translate_matrix @ mat for mat in apply_matrices]
        framing_meta["expanded_size"] = list(output_size)

    effective_diffs = (
        np.array([_matrix_to_params(mat, base_mode) for mat in apply_matrices])
        if framing_mode == "crop"
        else np.array(delta_params_full)
    )
    stabilization_scale = float(np.clip(stabilization_scale, 0.0, 1.0))
    strength_effective = strength * stabilization_scale
    effective_target_path = path + effective_diffs

    padded_ratios: List[float] = []
    padding_detected = False

    frame_border_value = (np.array(padding_rgb, dtype=np.float32) / 255.0).tolist()
    ones = np.ones((context.height, context.width), dtype=np.float32)

    frame_count = len(final_matrices)

    # Write directly into preallocated arrays instead of building Python lists and
    # stacking them later; on large sequences the intermediate list plus the stack
    # copy roughly doubled peak memory. Input frames are released as they are
    # consumed so resident memory does not hold the whole source sequence at once.
    out_w, out_h = output_size
    stabilized_frames = np.empty((frame_count, out_h, out_w, 3), dtype=np.float32)
    padding_masks = np.empty((frame_count, out_h, out_w, 1), dtype=np.float32)

    for idx, matrix in enumerate(final_matrices):
        stabilized_frames[idx] = cv2.warpPerspective(
            frames[idx],
            matrix,
            output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=frame_border_value,
        )
        frames[idx] = None  # release the source frame; it is no longer needed

        content = cv2.warpPerspective(
            ones,
            matrix,
            output_size,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        mask = 1.0 - (content > 0.5).astype(np.float32)
        if not padding_detected and float(np.max(mask)) > 1e-3:
            padding_detected = True
        padded_ratios.append(float(mask.mean()))
        padding_masks[idx, ..., 0] = mask
        progress_pending += 1
        if progress_pending >= progress_stride or idx == frame_count - 1:
            progress_done += progress_pending
            pbar.update_absolute(progress_done, progress_total)
            progress_pending = 0
        _check_interrupt()

    framing_meta["padding_detected"] = padding_detected

    meta = {
        "frames": len(frames),
        "transform_mode_requested": transform_mode,
        "transform_mode_applied": max(("perspective", "similarity", "translation"), key=modes_used.count),
        "camera_lock": camera_lock,
        "strength": strength,
        "strength_effective": strength_effective,
        "smooth": smooth,
        "fps_requested": fps_requested,
        "fps_effective": fps_effective,
        "framing": framing_meta,
        "keep_fov_applied": keep_fov_applied,
        "padding_color_rgb": [int(c) for c in padding_rgb],
        **backend_meta,
        "stabilization_warp": _build_stabilization_warp_meta(
            source_size=(context.width, context.height),
            output_size=output_size,
            framing_mode=framing_mode,
            applied_matrices=final_matrices,
        ),
        "estimated_motion": {
            "per_transition": [
                {
                    "index": idx,
                    "mode": mode,
                    "confidence": confidence,
                    **extras,
                    "matrix": matrix.tolist(),
                }
                for idx, (mode, confidence, extras, matrix) in enumerate(zip(modes_used, confidences, pair_extras, matrices))
            ],
            "scene_cuts": scene_cuts,
            "path": path.tolist(),
            "target_path": target_path.tolist(),
            "target_path_effective": effective_target_path.tolist(),
        },
        "padding_fraction_mean": float(np.mean(padded_ratios)),
        "padding_fraction_max": float(np.max(padded_ratios)),
    }
    return StabilizationResult(stabilized_frames, padding_masks, _attach_motion_meta(meta, fps_effective, motion_source))
