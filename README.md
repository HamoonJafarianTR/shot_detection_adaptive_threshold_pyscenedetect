# Shot detection

![High-level shot detection pipeline](shot_detection_pipeline_high_level.png)

Frame-level shot detection for `shot_detection_frame_level.py`. PySceneDetect proposes cuts; custom stages add white-plate dividers, ignore camera flashes, and clean up boundary placement. This variant does **not** apply a 30-frame output min-length rule (AdaptiveDetector still uses its own 5-frame spacing gate).

Entry point: `detect_shots`. Pass one video path on the command line. Output: `{clip}_frame_white_flash_noMinLen.json` next to the input video (or `--output-dir`).

## High-level stages

1. **Decode** — walk the video once; cache per-frame descriptors and AdaptiveDetector cuts.
2. **Find white plates** — lock synthetic full-frame white separators as shot boundaries.
3. **Find camera flashes** — mark brief luma spikes that return to baseline (not cuts).
4. **Propose cuts** — AdaptiveDetector ran during decode (hue / sat / edges; luma weight = 0).
5. **Arbitrate** — keep dividers; drop detector cuts that are flash artefacts.
6. **Snap off blend frames** — step a cut forward if it landed on a 1-frame dissolve.
7. **Write JSON** — frames, SMPTE timecodes, cut types.

```
Video
 └─ decode once
     ├─ per-frame features
     │   ├─ find white plates    → divider boundaries (locked)
     │   └─ find camera flashes  → flash ranges (never cuts)
     └─ AdaptiveDetector         → candidate cuts

candidate cuts, judged against dividers and flashes
 └─ drop repeats of a divider, drop flash artefacts
     └─ merge kept cuts with divider boundaries
         └─ snap a cut off a 1-frame blend
             └─ JSON
```

Flowchart images: `shot_detection_pipeline_high_level.png`, `shot_detection_pipeline_detailed.png`.

---

## Stage details

### 1. Decode (`extract_features`)

One sequential decode via PySceneDetect `open_video` + `SceneManager` (same AdaptiveDetector path as before). Each full frame is also resized to 160×90 for descriptors. Features and cut frames share the same frame index. Cached as `.npz` keyed by path + size + mtime; a hit is used only when detector settings match. Cache lives in `shotDetection_frame_white_flash_cache/` (shared with the min-length variant).

| Feature | What it is | Used by |
|---|---|---|
| `fps`, `n` | Frame rate, frame count | Timecodes, bounds |
| `luma_mean` | Mean brightness | Dividers, flashes, arbitration |
| `luma_std` | Brightness spread | Dividers |
| `sat_mean` | Mean HSV saturation | Dividers |
| `frac_235` | Fraction of pixels with luma > 235 | Dividers |
| `hists` | 16×16 hue–sat histogram | Similarity tests |
| `thumbs` | 64×36 grayscale thumbnail | Edge / gradient similarity |

`scene_similarity` compares two frames with histogram correlation and Sobel-gradient ZNCC on the thumbs. Shared by arbitration and settle.

### 2. White plates (`detect_dividers`)

A frame is a plate frame if **all four** hold:

| Feature | Threshold |
|---|---|
| `luma_mean` | ≥ 245 |
| `luma_std` | ≤ 5 |
| `sat_mean` | ≤ 8 |
| `frac_235` | ≥ 0.999 |

Consecutive matches of **2–15 frames** become a plate. That excludes one-frame camera flashes and long photographed white scenes.

Default `--divider-boundary both`: emit a cut at the **start of the plate** and at the **first frame after it**. These boundaries are locked for the rest of the pipeline.

### 3. Camera flashes (`detect_flashes`)

Uses **`luma_mean` only**. Divider frames are skipped.

A flash is a **brief brightness spike that returns to where it started**. A real cut does not.

1. Estimate a quiet baseline from nearby luma (dimmer half of an 8-frame window, excluding the candidate).
2. Seed if luma > baseline + **max(3 × noise, 2.0)**. The 2-luma floor prevents minor exposure drift from stretching a real flash past the 5-frame duration cap. Grow into a run; keep only if **≤ 5 frames**.
3. Rise (peak − baseline) must be ≥ **1.5** luma, and either ≥ **6 × noise** or ≥ **10** luma (burst override).
4. Median luma in the 4 frames before vs after the run must differ by ≤ **8%**.

Output is flash **ranges**, not cuts. Later stages use them to drop false detector cuts.

### 4. Propose cuts (during decode)

PySceneDetect `AdaptiveDetector` via `SceneManager.detect_scenes`, on the same stream used for features:

- Weights: hue 1, sat 1, edges 1, **luma 0** (flashes must not dominate).
- `adaptive_threshold=2.5`, `window_width=4`, `min_content_val=20`.
- Internal spacing gate `detector_min_scene_len=5`. Kept small so a flash mistaken for a cut cannot veto a real cut a few frames later.

There is **no** separate output min-shot length after arbitration.

### 5. Arbitrate (`arbitrate_cuts`)

Merges the three sources:

- Divider boundaries are always kept.
- Detector cuts on or near a divider are dropped as redundant.
- A cut within 3 frames of a flash is dropped only if **luma recovers** (≤ 8% persist) **and** edges still match. The edge threshold starts at **0.60**, is scaled down to the shot’s own motion (80% of the quieter side), and never below **0.30**.
- Otherwise the detector cut is kept.

### 6. Snap off blend frames (`settle_boundaries`)

If the detector fired one frame early on a short dissolve, step the cut forward onto the first frame of the incoming shot.

Advance while the current frame still disagrees with the next on **both** colour (hist < **0.96**) and edges (edge < **0.92**). Cap: **1 frame** (`--settle-advance`). Dividers and frame 0 are not moved. Then prepend frame 0 as the first shot start.

### 7. Write JSON

SMPTE timecodes: integer fps → NDF `HH:MM:SS:FF`; non-integer fps → DF `HH:MM:SS;FF`. Override with `--timecode-mode ndf|df`.

JSON includes frames, timecodes, `cut_type` (`divider` vs `cut`), `min_scene_len: null`, and debug counts (flashes found, flash cuts dropped, boundaries settled).

---

## Known gaps

- Long transitional boundaries
- `VARIOUS`
- Soundbites that span multiple shots

---

## Run

```bash
python shot_detection_frame_level.py path/to/video.mp4
```

Only the video path is required. JSON is written next to the video by default; override with `--output-dir`.

Useful flags: `--output-dir DIR`, `--divider-boundary both|after|before`, `--detector-min-scene-len 5`, `--flash-run-min-abs 2.0`, `--settle-advance 1`, `--timecode-mode auto`.
