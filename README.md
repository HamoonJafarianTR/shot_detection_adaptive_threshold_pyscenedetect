# Edited Video Shot Detection

Automatic shot boundary detection for edited video using adaptive thresholding with a built-in camera flash filter. Designed for broadcast and news-style packages where camera flashes frequently cause false cuts.

## How It Works

1. **Adaptive Detection** -- Uses PySceneDetect's `AdaptiveDetector` with weighted content components (hue, saturation, edges) to identify candidate shot boundaries.
2. **Flash Filtering** -- A post-processing pass removes false positives caused by camera flashes by detecting brightness spikes around cut points and comparing frames on either side for visual similarity.
3. **SMPTE Timecode Output** -- Results are written to a JSON file with SMPTE timecodes and the full set of parameters used for reproducibility.
   - **Integer fps** (e.g. 25, 24, 30): Non-Drop Frame (NDF) as `HH:MM:SS:FF`
   - **Non-integer fps** (e.g. 29.97, 59.94): Drop Frame (DF) as `HH:MM:SS;FF` (skips frame numbers at the start of each minute except every 10th minute)

## Requirements

- Python 3.8+
- [PySceneDetect](https://github.com/Breakthrough/PySceneDetect)
- OpenCV (`opencv-python`)
- NumPy

```bash
pip install scenedetect opencv-python numpy
```

## Usage

```python
from shotDetection_AdaptiveDetector import weighted_adaptive_threshold_shot_detection

# Run with defaults
weighted_adaptive_threshold_shot_detection("my_video.mp4")

# Or override specific parameters
weighted_adaptive_threshold_shot_detection("my_video.mp4", adaptive_threshold=3.0, min_scene_len=15)
```

Or run directly:

```bash
python shotDetection_AdaptiveDetector.py
```

Output is saved as `<video_path>weighted_adaptive_prediction.json`.

## Parameters

| Parameter | Description | Default |
|---|---|---|
| `adaptive_threshold` | Sensitivity of the adaptive detector (lower = more cuts) | `2.5` |
| `min_scene_len` | Minimum number of frames between two cuts | `30` |
| `window_width` | Frames before/after a boundary used for adaptive comparison | `4` |
| `min_content_val` | Minimum frame difference to consider a boundary | `20` |
| `flash_brightness_jump` | Brightness increase required to flag a flash candidate | `20` |
| `flash_similarity_threshold` | Max pixel difference for two frames to be considered the same scene | `20` |

## Example Output

NDF (integer fps), colon separators:

```json
{
  "adaptive_threshold": 2.5,
  "min_scene_len": 30,
  "window_width": 4,
  "min_content_val": 20,
  "my_video": {
    "timecode": [
      "00:00:00:00",
      "00:00:05:00",
      "00:00:18:12"
    ]
  }
}
```

DF (e.g. 29.97 fps), semicolon before frames:

```json
{
  "my_video": {
    "timecode": [
      "00:00:00;00",
      "00:01:00;02",
      "00:10:00;00"
    ]
  }
}
```

## License

MIT
