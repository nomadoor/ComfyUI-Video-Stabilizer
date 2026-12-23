#!/usr/bin/env python3
"""Validate crop framing preserves aspect ratio without introducing padding."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nodes.stabilizer_utils import (  # noqa: E402
    _compute_crop_with_keep_fov_parametric,
    _params_to_matrix,
    _refine_no_padding_crop,
)


def assert_close(name: str, actual: float, expected: float, tolerance: float = 1e-6) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=tolerance):
        raise AssertionError(f"{name}: expected {expected}, got {actual}")


def install_comfy_stubs() -> None:
    """Load the node modules without requiring a running ComfyUI server."""
    comfy_api = types.ModuleType("comfy_api")
    latest = types.ModuleType("comfy_api.latest")
    latest.ComfyExtension = type("ComfyExtension", (), {})
    latest.io = types.SimpleNamespace(
        ComfyNode=type("ComfyNode", (), {}),
        Custom=lambda name: name,
    )
    sys.modules["comfy_api"] = comfy_api
    sys.modules["comfy_api.latest"] = latest

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.ProgressBar = type(
        "ProgressBar",
        (),
        {
            "__init__": lambda self, total: None,
            "update": lambda self, amount: None,
            "update_absolute": lambda self, value, total=None, preview=None: None,
        },
    )
    model_management = types.ModuleType("comfy.model_management")
    model_management.throw_exception_if_processing_interrupted = lambda: None
    comfy.model_management = model_management
    sys.modules["comfy"] = comfy
    sys.modules["comfy.model_management"] = model_management
    sys.modules["comfy.utils"] = comfy_utils


def make_synthetic_frames(width: int, height: int, count: int = 6) -> list[np.ndarray]:
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[..., 0] = xx / max(width - 1, 1)
    base[..., 1] = yy / max(height - 1, 1)
    base[..., 2] = ((xx // 9 + yy // 7) % 2).astype(np.float32)
    cv2.rectangle(base, (12, 10), (44, 34), (1.0, 0.2, 0.1), -1)
    cv2.circle(base, (width - 22, height - 16), 9, (0.1, 0.9, 0.3), -1)

    frames: list[np.ndarray] = []
    for index in range(count):
        matrix = np.array([[1.0, 0.0, index * 1.1], [0.0, 1.0, -index * 0.35]], dtype=np.float32)
        frames.append(
            cv2.warpAffine(
                base,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
        )
    return frames


def check_node_crop(
    node_module: Any,
    frames: list[np.ndarray],
    width: int,
    height: int,
    transform_mode: str,
    keep_fov: float,
) -> None:
    context = node_module._normalize_video_input(frames)
    result = node_module._stabilize_frames(
        context,
        "crop",
        transform_mode,
        False,
        1.0,
        0.5,
        keep_fov,
        (127, 127, 127),
        24.0,
    )
    if len(result.frames) != len(frames) or len(result.masks) != len(frames):
        raise AssertionError(f"{node_module.__name__} {transform_mode} keep_fov={keep_fov}: unexpected output frame count")
    for index, mask in enumerate(result.masks):
        if mask.shape != (height, width, 1) or float(np.max(mask)) > 0.0:
            raise AssertionError(f"{node_module.__name__} {transform_mode} keep_fov={keep_fov}: frame {index} has crop padding")

    crop_width, crop_height = result.meta["framing"]["crop_size"]
    assert_close(
        f"{node_module.__name__} {transform_mode} keep_fov={keep_fov} crop aspect ratio",
        crop_width / crop_height,
        width / height,
    )
    for entry in result.meta["stabilization_warp"]["per_frame"]:
        matrix = np.asarray(entry["applied_matrix"], dtype=np.float64)
        assert_close(
            f"{node_module.__name__} {transform_mode} keep_fov={keep_fov} uniform crop scale",
            float(matrix[0, 0]),
            float(matrix[1, 1]),
        )


def check_motion_apply_replays_stabilizer(
    node_module: Any,
    frames: list[np.ndarray],
    framing_mode: str,
    transform_mode: str,
) -> None:
    from nodes.motion_apply import apply_motion

    context = node_module._normalize_video_input(frames)
    result = node_module._stabilize_frames(
        context,
        framing_mode,
        transform_mode,
        False,
        1.0,
        0.5,
        0.6,
        (127, 127, 127),
        24.0,
    )
    replay = apply_motion(
        node_module._normalize_video_input(frames),
        result.meta,
        (127, 127, 127),
        framing_mode="crop_and_pad",
        interpolation="bilinear",
    )
    direct_frames = np.asarray(result.frames, dtype=np.float32)
    if replay.frames.shape != direct_frames.shape:
        raise AssertionError(
            f"{node_module.__name__} {framing_mode} replay shape {replay.frames.shape} != {direct_frames.shape}"
        )
    if not np.array_equal(replay.frames, direct_frames):
        max_diff = float(np.max(np.abs(replay.frames - direct_frames)))
        raise AssertionError(f"{node_module.__name__} {framing_mode} replay frame drift: max_diff={max_diff:.9f}")
    direct_masks = np.asarray(result.masks, dtype=np.float32)
    if not np.array_equal(replay.masks, direct_masks):
        max_diff = float(np.max(np.abs(replay.masks - direct_masks)))
        raise AssertionError(f"{node_module.__name__} {framing_mode} replay mask drift: max_diff={max_diff:.9f}")


def check_black_frame_keeps_mode(node_module: Any, frames: list[np.ndarray]) -> None:
    """One featureless frame falls back to translation for its own transitions only."""
    frames = [*frames[:2], np.zeros_like(frames[0]), *frames[2:]]
    result = node_module._stabilize_frames(
        node_module._normalize_video_input(frames), "crop_and_pad", "similarity", False, 1.0, 0.5, 0.6, (127, 127, 127), 24.0
    )
    modes = [entry["mode"] for entry in result.meta["estimated_motion"]["per_transition"]]
    if modes[0] != "similarity" or set(modes[3:]) != {"similarity"}:
        raise AssertionError(f"{node_module.__name__}: a black frame changed the mode of other transitions: {modes}")


def check_shots_are_stabilized_separately(node_module: Any, frames: list[np.ndarray]) -> None:
    def stabilize(clip: list[np.ndarray], camera_lock: bool) -> Any:
        context = node_module._normalize_video_input(clip)
        return node_module._stabilize_frames(context, "crop_and_pad", "similarity", camera_lock, 1.0, 0.5, 0.6, (127, 127, 127), 24.0)

    other = [frame[::-1, ::-1] for frame in frames]
    for camera_lock in (False, True):
        joined = stabilize([*frames, *other], camera_lock)
        cuts = joined.meta["estimated_motion"]["scene_cuts"]
        if cuts != [len(frames)]:
            raise AssertionError(f"{node_module.__name__}: expected one cut at {len(frames)}, found {cuts}")
        separate = [np.asarray(stabilize(clip, camera_lock).frames) for clip in (frames, other)]
        if not np.array_equal(np.asarray(joined.frames), np.concatenate(separate)):
            raise AssertionError(f"{node_module.__name__}: shots influence each other across a cut (camera_lock={camera_lock})")

    def letterbox(frame: np.ndarray) -> np.ndarray:
        return cv2.copyMakeBorder(frame, 20, 20, 0, 0, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0))

    cuts = stabilize([letterbox(frame) for frame in (*frames, *other)], False).meta["estimated_motion"]["scene_cuts"]
    if cuts != [len(frames)]:
        raise AssertionError(f"{node_module.__name__}: expected one cut at {len(frames)} with black bars, found {cuts}")

    motion = stabilize([*frames[:3], np.ones_like(frames[0]), *frames[4:]], False).meta["estimated_motion"]
    if motion["scene_cuts"]:
        raise AssertionError(f"{node_module.__name__}: a single white frame was taken for a cut: {motion['scene_cuts']}")
    expected = stabilize(frames, False).meta["estimated_motion"]["path"]
    if not np.allclose(motion["path"][4:], expected[4:], atol=0.2):
        raise AssertionError(f"{node_module.__name__}: motion was lost over a single white frame")


def check_fast_motion_is_not_a_cut() -> None:
    from nodes.stabilizer_core import _find_breaks

    cases = {
        (0.9, 0.2, 0.9): [(1, 1)],  # cut
        (0.9, 0.0, 0.1, 0.9): [(1, 2)],  # one odd frame
        (0.9, 0.4, 0.3, 0.2, 0.9): [],  # fast motion over several frames
        (0.6, 0.45, 0.6): [],
    }
    for similarities, expected in cases.items():
        if _find_breaks(list(similarities)) != expected:
            raise AssertionError(f"breaks for {similarities}: {_find_breaks(list(similarities))} != {expected}")


def check_invalid_frame_rate_uses_default(node_module: Any, frames: list[np.ndarray]) -> None:
    def stabilize(frame_rate: float) -> np.ndarray:
        context = node_module._normalize_video_input(frames)
        result = node_module._stabilize_frames(context, "crop_and_pad", "similarity", False, 1.0, 0.5, 0.6, (127, 127, 127), frame_rate)
        return np.asarray(result.frames)

    expected = stabilize(16.0)
    for frame_rate in (0.0, -1.0, float("inf"), float("nan")):
        if not np.array_equal(stabilize(frame_rate), expected):
            raise AssertionError(f"{node_module.__name__}: frame_rate={frame_rate} does not fall back to 16 fps")


def check_bright_frame_is_not_rescaled(node_module: Any, frames: list[np.ndarray]) -> None:
    frames = [frame * 0.9 for frame in frames]
    frames[1] = frames[1] * 2.0  # above 1.0, as an HDR image can be
    kept = node_module._normalize_video_input(frames).frames[1]
    if not np.array_equal(kept, frames[1]):
        raise AssertionError(f"{node_module.__name__}: a frame brighter than 1.0 was rescaled")


def main() -> int:
    width, height = 121, 73
    deltas = [
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([5.5, -1.5], dtype=np.float64),
        np.array([-3.0, 2.5], dtype=np.float64),
        np.array([4.0, 1.0], dtype=np.float64),
        np.array([-2.5, -2.0], dtype=np.float64),
    ]
    final_matrices, pre_crop_matrices, _, _, _, _, _, _ = _compute_crop_with_keep_fov_parametric(
        _params_to_matrix,
        "translation",
        deltas,
        width,
        height,
        keep_fov_target=0.0,
        safety_margin_px=2.0,
    )
    refined_matrices, crop_origin, crop_size, coverage = _refine_no_padding_crop(
        final_matrices,
        width,
        height,
        safety_shrink_px=1,
    )

    crop_width, crop_height = crop_size
    assert_close("crop aspect ratio", crop_width / crop_height, width / height)
    assert_close("coverage", coverage, 1.0)
    if crop_origin[0] < 0.0 or crop_origin[1] < 0.0:
        raise AssertionError(f"crop origin must remain on the canvas, got {crop_origin}")

    # The first pre-crop matrix is identity, so this isolates the crop scale.
    crop_matrix = refined_matrices[0] @ np.linalg.inv(pre_crop_matrices[0])
    assert_close("uniform crop scale", float(crop_matrix[0, 0]), float(crop_matrix[1, 1]))
    assert_close("crop x shear", float(crop_matrix[0, 1]), 0.0)
    assert_close("crop y shear", float(crop_matrix[1, 0]), 0.0)

    def content_mask(matrix: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(
            np.ones((height, width), dtype=np.float32),
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    for index, matrix in enumerate(refined_matrices):
        if float(np.min(content_mask(matrix))) <= 0.5:
            raise AssertionError(f"frame {index}: crop framing introduced padding")

    no_overlap_deltas = [
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([width * 2.0, 0.0], dtype=np.float64),
    ]
    no_overlap = _compute_crop_with_keep_fov_parametric(
        _params_to_matrix,
        "translation",
        no_overlap_deltas,
        width,
        height,
        keep_fov_target=0.0,
        safety_margin_px=2.0,
    )
    no_overlap_matrices, _, _, _, no_overlap_note, no_overlap_scale, _, _ = no_overlap
    assert_close("no-overlap stabilization scale", no_overlap_scale, 0.0)
    if no_overlap_note is None:
        raise AssertionError("no-overlap crop fallback must report why stabilization was disabled")
    for index, matrix in enumerate(no_overlap_matrices):
        assert_close(f"no-overlap matrix {index} x scale", float(matrix[0, 0]), float(matrix[1, 1]))
        if float(np.min(content_mask(matrix))) <= 0.5:
            raise AssertionError(f"no-overlap frame {index}: fallback introduced missing content")

    install_comfy_stubs()
    frames = make_synthetic_frames(width, height)
    for module_name in ("nodes.video_stabilizer_classic", "nodes.video_stabilizer_flow"):
        module = importlib.import_module(module_name)
        for transform_mode in ("translation", "similarity"):
            for keep_fov in (0.0, 0.6):
                check_node_crop(module, frames, width, height, transform_mode, keep_fov)
        check_motion_apply_replays_stabilizer(module, frames, "expand", "similarity")
        check_motion_apply_replays_stabilizer(module, frames, "crop_and_pad", "similarity")
        check_black_frame_keeps_mode(module, frames)
        check_bright_frame_is_not_rescaled(module, frames)
        check_invalid_frame_rate_uses_default(module, frames)
        check_shots_are_stabilized_separately(module, frames)
    check_fast_motion_is_not_a_cut()

    print("Crop aspect-ratio and no-padding checks passed for helper, Classic, and Flow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
