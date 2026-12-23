# 2026-12-23 – Stabilize Each Shot Separately

## Status
Accepted

## Context
- Motion measured across a hard cut is meaningless, but it entered the camera path. On two joined 360 px clips, Classic shifted frames near the cut by 48 px where the clips needed at most 12 px on their own.
- `camera_lock` pinned every shot to the first frame of the whole video.
- A single black or white frame moved its neighbours by about 10 px.

## Decision
- Compare each frame pair after aligning it with the estimated motion. A cut is an isolated drop: correlation below 0.5, and at least 0.25 lower than the transitions around it.
- Leave out black bars at the edges. They match in any two shots and hid most cuts in letterboxed video. Leaving out every dark pixel was tried and rejected: it breaks footage where the dark area is the subject.
- Fast pans and passing objects also align badly, but over several transitions in a row, so they are not treated as cuts.
- For a drop of two transitions, compare the frames on both sides. If they match, it was one odd frame and the motion is carried over it; otherwise both transitions are cuts.
- Smooth, lock and recenter (`crop_and_pad`) each shot on its own. `crop` zoom and `expand` canvas size stay shared, so the picture size does not change between shots.
- Motion Apply does not sample motion blur across a cut.
- No new input: without a cut or an odd frame, the output is the same as before. The cuts found are listed in `estimated_motion.scene_cuts`.

## Consequences
- With `crop_and_pad`, a joined video gives the same result as stabilizing its shots separately.
- With `crop`, one very shaky shot still increases the zoom of all shots.
- Dissolves are not detected, nor are three or more cuts on consecutive frames, which look like fast motion. A large static overlay can hide a cut.
- In motion graphics, a sudden change of a large flat area can be taken for a cut. So can a sudden large jump of the camera, where the motion estimate is usually unreliable anyway.
