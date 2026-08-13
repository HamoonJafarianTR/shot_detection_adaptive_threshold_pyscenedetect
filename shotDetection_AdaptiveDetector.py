from scenedetect import open_video, SceneManager, AdaptiveDetector
from scenedetect.detectors.content_detector import ContentDetector
from scenedetect.detectors.threshold_detector import ThresholdDetector
import glob
import json
import os
import cv2
import numpy as np


def shot_detection(video_path, adaptive_threshold, min_scene_len, window_width, min_content_val):
    video = open_video(video_path)
    scene_manager = SceneManager()
    weights = ContentDetector.Components(
        delta_hue=1.0,
        delta_sat=1.0,
        delta_lum=0,
        delta_edges=1,
    )
    scene_manager.add_detector(
    AdaptiveDetector(
        adaptive_threshold,
        min_scene_len,
        window_width,
        min_content_val,
        weights=weights,
    ))
    scene_manager.detect_scenes(video)
    return scene_manager.get_scene_list()

def filter_flash_cuts(video_path, scene_list, look_back, look_ahead,
                      similarity_threshold, flash_brightness_jump):
    """Remove false cuts caused by camera flashes.

    Only considers a cut a flash candidate if the frame at the cut point is
    significantly brighter than the frame before it (brightness spike).
    For flash candidates, compares frames before and after the cut — if they
    are visually similar the cut is discarded as a flash artifact.

    Args:
        look_back / look_ahead: how many frames to skip past the flash.
        similarity_threshold: max mean-absolute pixel difference (0-255 scale)
            for two frames to be considered "same scene".
        flash_brightness_jump: minimum increase in mean brightness between the
            frame before the cut and the cut frame to flag it as a flash candidate.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    filtered = []

    for start, end in scene_list:
        cut_frame = start.get_frames()
        if cut_frame == 0:
            filtered.append((start, end))
            continue

        before_idx = max(0, cut_frame - look_back)
        after_idx = min(total_frames - 1, cut_frame + look_ahead)

        cap.set(cv2.CAP_PROP_POS_FRAMES, before_idx)
        ret_b, frame_before = cap.read()

        peak_brightness = -1
        peak_frame_before = None
        for f in [cut_frame - 2, cut_frame - 1, cut_frame, cut_frame + 1, cut_frame + 2]:
            f = max(0, min(total_frames - 1, f))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ret, frame = cap.read()
            if ret:
                b = np.mean(frame)
                if b > peak_brightness:
                    peak_brightness = b
                    peak_idx = f

        if peak_brightness < 0 or not ret_b:
            filtered.append((start, end))
            continue

        ref_idx = max(0, peak_idx - look_back)
        cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
        ret_ref, frame_ref = cap.read()
        if not ret_ref:
            filtered.append((start, end))
            continue

        brightness_before = np.mean(frame_ref)
        brightness_at_cut = peak_brightness
        jump = brightness_at_cut - brightness_before
        tc = frame_to_smpte(start)
        is_flash_candidate = jump > flash_brightness_jump

        if not is_flash_candidate:
            filtered.append((start, end))
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, after_idx)
        ret_a, frame_after = cap.read()

        if ret_a:
            diff = np.mean(np.abs(
                frame_before.astype(np.float32) - frame_after.astype(np.float32)
            ))
            if diff > similarity_threshold:
                filtered.append((start, end))
        else:
            filtered.append((start, end))

    cap.release()
    return filtered


def frame_to_smpte(timecode):
    """Convert a FrameTimecode to SMPTE string.

    Integer fps (e.g. 25, 24, 30): Non-Drop Frame as HH:MM:SS:FF.
    Non-integer fps (e.g. 29.97, 59.94): Drop Frame as HH:MM:SS;FF.
    DF skips frame numbers 00..drop_frames-1 at the start of each minute,
    except every 10th minute (0, 10, 20, ...).
    """
    frame_num = timecode.get_frames()
    framerate = float(timecode.framerate)
    fps = int(round(framerate))
    is_integer_fps = abs(framerate - fps) < 1e-3

    if is_integer_fps:
        # Non-Drop Frame
        total_seconds = frame_num // fps
        frames = frame_num % fps
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}:{frames:02d}"

    # Drop Frame (SMPTE): compensate for 1000/1001 rate (e.g. 29.97, 59.94)
    drop_frames = int(round(framerate * 0.066666))
    frames_per_10_minutes = fps * 60 * 10 - 9 * drop_frames
    frames_per_minute = fps * 60 - drop_frames

    d = frame_num // frames_per_10_minutes
    m = frame_num % frames_per_10_minutes
    adjusted = frame_num + drop_frames * 9 * d
    if m > drop_frames:
        adjusted += drop_frames * ((m - drop_frames) // frames_per_minute)

    frames = adjusted % fps
    total_seconds = adjusted // fps
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d};{frames:02d}"


def frame_to_seconds(timecode) -> float:
    """Convert a FrameTimecode to total seconds (float)."""
    return timecode.get_frames() / timecode.framerate



def weighted_adaptive_threshold_shot_detection(
    video_path,
    adaptive_threshold=2.5,
    min_scene_len=30,
    window_width=4,
    min_content_val=20,
    ):
    flash_similarity_threshold = 20
    flash_brightness_jump = 20
    look_back = 2
    look_ahead = 2
    results = {
    "adaptive_threshold": adaptive_threshold,
    "min_scene_len": min_scene_len,
    "window_width": window_width,
    "min_content_val": min_content_val,
    "flash_similarity_threshold" : flash_similarity_threshold,
    "look_back" : look_back,
    "look_ahead" : look_ahead,
    "flash_brightness_jump" : flash_brightness_jump
    }
    video_name = video_path.split("/")[-1].split(".")[0]
    OUTPUT_FILE = f"{video_name}_weighted_adaptive_prediction.json"
    adaptive_scenes = shot_detection(video_path, adaptive_threshold, min_scene_len, window_width, min_content_val)
    adaptive_scenes = filter_flash_cuts(video_path, adaptive_scenes, look_back, look_ahead,flash_similarity_threshold, flash_brightness_jump)
    if adaptive_scenes:
        results["fps"] = adaptive_scenes[0][0].framerate
    timecodes = [frame_to_smpte(start) for start, _ in adaptive_scenes]
    timecodes_seconds = [round(frame_to_seconds(start), 4) for start, _ in adaptive_scenes]
    results[video_name] = {"timecode": timecodes, "timecode_seconds": timecodes_seconds}
    print(f"{video_name}: {len(timecodes)} shots")
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":

    weighted_adaptive_threshold_shot_detection(
            video_path = "380208012026RU1.mp4",
            adaptive_threshold=2.5,
            min_scene_len=30,
            window_width=4, # farames before and after the shot boundary to be considered as a shot boundary
            min_content_val=20, # Min of difference between two frames to be considered as a shot boundary
            )
