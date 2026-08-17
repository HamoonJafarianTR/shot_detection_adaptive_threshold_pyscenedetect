"""Shot detection without the 30-frame output min-length rule.

Copy of shotDetection_frameLevel_whiteFlash_flashPhotograhy.py with
enforce_min_length removed. AdaptiveDetector still uses its own 5-frame
spacing gate (detector_min_scene_len). Writes to a separate output folder
so results can be compared with the min-length version.
"""

import argparse
import glob
import hashlib
import json
import os
import time

import cv2
import numpy as np
from scenedetect import AdaptiveDetector, SceneManager, open_video
from scenedetect.detectors.content_detector import ContentDetector

OUTPUT_SUFFIX = "_frame_white_flash_noMinLen"
OUTPUT_DIR = "shotDetection_frame_white_flash_noMinLen"
FEATURE_CACHE_DIR = "shotDetection_frame_white_flash_cache"

THUMB_SIZE = (64, 36)
STAT_SIZE = (160, 90)
HIST_BINS = (16, 16)
DETECTOR_WEIGHTS = ContentDetector.Components(
    delta_hue=1.0,
    delta_sat=1.0,
    delta_lum=0,
    delta_edges=1,
)


def _stopwatch():
    """Return a lap() that yields seconds elapsed since the previous lap."""
    last = time.perf_counter()

    def lap():
        nonlocal last
        now = time.perf_counter()
        elapsed = now - last
        last = now
        return round(elapsed, 3)

    return lap


# --------------------------------------------------------------------------
# Stage 0: single sequential decode — features + AdaptiveDetector cuts
# --------------------------------------------------------------------------

def _feature_cache_path(video_path, cache_dir):
    """Stable cache key from absolute path + size + mtime."""
    abs_path = os.path.abspath(video_path)
    try:
        st = os.stat(abs_path)
        fingerprint = f"{abs_path}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        fingerprint = abs_path
    digest = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:16]
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    return os.path.join(cache_dir, f"{stem}_{digest}.npz")


def _detector_cache_key(adaptive_threshold, min_scene_len, window_width, min_content_val):
    # "sm1" invalidates caches from the short-lived process_frame decode path.
    return f"sm1|{adaptive_threshold}|{min_scene_len}|{window_width}|{min_content_val}"


def _cache_str(value):
    if isinstance(value, np.ndarray):
        return str(value.item()) if value.shape == () else str(value)
    return str(value)


def _append_frame_features(frame, luma_mean, luma_std, frac_235, sat_mean, thumbs, hists):
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    small = cv2.resize(frame, STAT_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    g = gray.astype(np.float32)
    luma_mean.append(float(g.mean()))
    luma_std.append(float(g.std()))
    frac_235.append(float((g > 235).mean()))
    sat_mean.append(float(hsv[:, :, 1].mean()))
    thumbs.append(cv2.resize(gray, THUMB_SIZE, interpolation=cv2.INTER_AREA))
    hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    hists.append(hist)


class _RecordingStream:
    """VideoStream wrapper that records 160×90 descriptors from each decoded frame.

    SceneManager still owns downscale + AdaptiveDetector. We only see the full
    frame at read() time, so divider/flash features stay on the calibrated resize.
    """

    def __init__(self, video):
        self._video = video
        self.luma_mean, self.luma_std, self.frac_235, self.sat_mean = [], [], [], []
        self.thumbs, self.hists = [], []

    def read(self, decode=True, advance=True):
        frame = self._video.read(decode=decode, advance=advance)
        if decode and advance and isinstance(frame, np.ndarray):
            _append_frame_features(
                frame,
                self.luma_mean,
                self.luma_std,
                self.frac_235,
                self.sat_mean,
                self.thumbs,
                self.hists,
            )
        return frame

    def __getattr__(self, name):
        return getattr(self._video, name)


def _feat_from_cache(data, detector_key):
    """Return a feature dict if this cache has cuts for the current detector settings."""
    files = data.files
    if "cut_frames" not in files or "detector_key" not in files:
        return None
    if _cache_str(data["detector_key"]) != detector_key:
        return None
    stacked_hists = data["hists"]
    hists = [stacked_hists[i] for i in range(int(data["n"]))]
    return {
        "fps": float(data["fps"]),
        "n": int(data["n"]),
        "luma_mean": data["luma_mean"],
        "luma_std": data["luma_std"],
        "frac_235": data["frac_235"],
        "sat_mean": data["sat_mean"],
        "thumbs": data["thumbs"],
        "hists": hists,
        "cut_frames": [int(f) for f in data["cut_frames"]],
        "cached": True,
    }


def extract_features(
    video_path,
    cache_dir=None,
    adaptive_threshold=2.5,
    min_scene_len=5,
    window_width=4,
    min_content_val=20,
):
    """Decode the video once: per-frame descriptors and AdaptiveDetector cuts.

    Seeking with CAP_PROP_POS_FRAMES on long-GOP H.264 is slow and can land on
    the wrong frame, so everything downstream reads these arrays instead.

    Uses the same open_video + SceneManager path as before for AdaptiveDetector.
    Features are recorded from those same full-resolution frames so flashes,
    dividers, and proposed cuts share one frame clock.

    If cache_dir is set, features and cuts are read from / written to a .npz
    keyed by path+size+mtime. A cache hit is used only when it was written
    with the same detector settings.
    """
    detector_key = _detector_cache_key(
        adaptive_threshold, min_scene_len, window_width, min_content_val
    )
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = _feature_cache_path(video_path, cache_dir)
        if os.path.exists(cache_path):
            data = np.load(cache_path, allow_pickle=False)
            loaded = _feat_from_cache(data, detector_key)
            if loaded is not None:
                return loaded

    video = open_video(video_path)
    stream = _RecordingStream(video)
    scene_manager = SceneManager()
    scene_manager.add_detector(
        AdaptiveDetector(
            adaptive_threshold,
            min_scene_len,
            window_width,
            min_content_val,
            weights=DETECTOR_WEIGHTS,
        )
    )
    scene_manager.detect_scenes(stream, show_progress=False)
    scenes = scene_manager.get_scene_list()
    cut_frames = [start.get_frames() for start, _ in scenes]
    if not cut_frames:
        cut_frames = [0]

    fps = float(video.frame_rate) or 25.0
    feat = {
        "fps": fps,
        "n": len(stream.luma_mean),
        "luma_mean": np.asarray(stream.luma_mean, dtype=np.float32),
        "luma_std": np.asarray(stream.luma_std, dtype=np.float32),
        "frac_235": np.asarray(stream.frac_235, dtype=np.float32),
        "sat_mean": np.asarray(stream.sat_mean, dtype=np.float32),
        "thumbs": np.asarray(stream.thumbs, dtype=np.uint8),
        "hists": stream.hists,
        "cut_frames": cut_frames,
        "cached": False,
    }

    if cache_path is not None and feat["n"] > 0:
        np.savez_compressed(
            cache_path,
            fps=np.float64(feat["fps"]),
            n=np.int32(feat["n"]),
            luma_mean=feat["luma_mean"],
            luma_std=feat["luma_std"],
            frac_235=feat["frac_235"],
            sat_mean=feat["sat_mean"],
            thumbs=feat["thumbs"],
            hists=np.stack(feat["hists"], axis=0),
            cut_frames=np.asarray(cut_frames, dtype=np.int32),
            detector_key=np.asarray(detector_key),
        )

    return feat


# --------------------------------------------------------------------------
# Frame similarity (brightness invariant, tolerant of camera motion)
# --------------------------------------------------------------------------

def _gradient_magnitude(thumb):
    f = thumb.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _zncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    if denom < 1e-6:
        return 1.0
    return float((a * b).sum() / denom)


def scene_similarity(feat, i, j):
    """Return (histogram correlation, edge correlation) between two frames.

    Raw mean-absolute pixel difference fails when the camera is panning, and
    it is dominated by the brightness change we are trying to ignore. Hue/sat
    histograms and gradient correlation are insensitive to both.
    """
    n = feat["n"]
    i = int(np.clip(i, 0, n - 1))
    j = int(np.clip(j, 0, n - 1))
    hist_corr = float(cv2.compareHist(feat["hists"][i], feat["hists"][j], cv2.HISTCMP_CORREL))
    edge_corr = _zncc(
        _gradient_magnitude(feat["thumbs"][i]), _gradient_magnitude(feat["thumbs"][j])
    )
    return hist_corr, edge_corr


# --------------------------------------------------------------------------
# Stage 1: white-flash dividers (claimed first, locked)
# --------------------------------------------------------------------------

def detect_dividers(
    feat,
    plate_luma=245.0,
    plate_std=5.0,
    plate_sat=8.0,
    plate_frac=0.999,
    loose_luma=200.0,
    loose_std=25.0,
    loose_frac=0.90,
    min_len=2,
    max_len=15,
    boundary="both",
):
    """Find runs of consecutive, full-frame synthetic-white separators.

    Dividers are very bright, nearly uniform, nearly achromatic full-frame
    plates. Requiring that signature on at least two consecutive frames
    separates them from photographed white scenes and one-frame camera flashes
    while allowing longer plates and moderate encoding variation.

    boundary controls which ends of the plate become shot boundaries:
      - "after": first frame after the plate
      - "before": first frame of the plate
      - "both": both ends

    Returns (boundaries, runs) where runs are (start, end) inclusive frame
    ranges of the white plate.
    """
    # Retain the old loose-threshold arguments for call compatibility. Divider
    # detection intentionally uses only the measured pure-white signature.
    _ = (loose_luma, loose_std, loose_frac)
    n = feat["n"]
    white = (
        (feat["luma_mean"] >= plate_luma)
        & (feat["luma_std"] <= plate_std)
        & (feat["sat_mean"] <= plate_sat)
        & (feat["frac_235"] >= plate_frac)
    )

    accepted, boundaries = [], []
    i = 0
    while i < n:
        if not white[i]:
            i += 1
            continue

        j = i
        while j + 1 < n and white[j + 1]:
            j += 1
        if min_len <= (j - i + 1) <= max_len:
            accepted.append((i, j))
            if boundary in ("before", "both"):
                boundaries.append(i)
            if boundary in ("after", "both"):
                boundaries.append(min(j + 1, n - 1))
        i = j + 1

    return sorted(set(boundaries)), accepted


# --------------------------------------------------------------------------
# Stage 2: photographic flashes
# --------------------------------------------------------------------------

def _median(luma, lo, hi):
    """Median of luma[lo:hi], or None if the window falls outside the clip."""
    lo, hi = max(0, lo), min(len(luma), hi)
    if hi <= lo:
        return None
    return float(np.median(luma[lo:hi]))


def _quiet_level(luma, lo, hi, exclude):
    """Baseline level and spread of the footage in [lo, hi), estimated one-sided.

    exclude is an inclusive frame span left out entirely, so the impulse being
    measured cannot contribute to the yardstick it is measured against.

    Of the frames that remain, only the lower half is used. A flash only ever
    pushes luma up, so contamination is one-directional: any still-elevated
    frame in the context is another flash from the same burst, and the dim
    frames are the ones nothing has touched. Using the whole context instead
    lets a burst inflate both level and spread, which is what made a clear
    8.9-luma flash score as marginal when three of its neighbours were also
    firing.
    """
    n = len(luma)
    lo, hi = max(0, lo), min(n, hi)
    keep = [luma[i] for i in range(lo, hi) if not (exclude[0] <= i <= exclude[1])]
    if not keep:
        keep = list(luma[lo:hi])
    ctx = np.asarray(keep, dtype=float)

    quiet = ctx[ctx <= np.median(ctx)]
    if quiet.size == 0:
        quiet = ctx
    level = float(np.median(quiet))
    scale = max(1.4826 * float(np.median(np.abs(quiet - level))), 0.30)
    return level, scale


def _grow_run(luma, seed, threshold, limit, in_divider, claimed):
    """Extend an elevated run outwards from seed, bounded by limit frames."""
    n = len(luma)
    start = end = seed
    while (
        start - 1 >= 0
        and luma[start - 1] > threshold
        and not in_divider[start - 1]
        and not claimed[start - 1]
        and (end - start + 1) < limit
    ):
        start -= 1
    while (
        end + 1 < n
        and luma[end + 1] > threshold
        and not in_divider[end + 1]
        and not claimed[end + 1]
        and (end - start + 1) < limit
    ):
        end += 1
    return start, end


def detect_flashes(
    feat,
    divider_runs,
    z_threshold=6.0,
    min_abs_jump=1.5,
    rise_override=10.0,
    max_len=5,
    return_error_max=0.08,
    window=4,
    noise_window=8,
    run_k=3.0,
    run_min_abs=2.0,
):
    """Find camera-flash impulses in the luma signal.

    A flash is tiny in absolute terms but large relative to local variance, and
    it returns to the level it started from within a few frames. A real cut
    fails the second test because its brightness change is permanent.

    The impulse is measured as a *run* of elevated frames rather than a single
    peak. Flashes are routinely 2-5 frames long and flat-topped, and the
    detector fires on either edge of one: on the rising edge the boundary sits
    on the peak, but on the falling edge the boundary is the first clean frame
    after the impulse and the flash lies entirely behind it. Anything that
    looks for a peak at the boundary sees only a descending tail there.

    Amplitude is judged in local noise units rather than as a percentage of
    brightness: the same 5-luma flash is 15% of a dark shot and 6% of a bright
    one, while the frame-to-frame noise that separates a flash from a wobble
    has nothing to do with how bright the shot is. That normalisation inverts
    inside a dense burst, where there is no quiet footage left to measure
    against, so a rise large enough to be impossible in ordinary footage
    (rise_override) counts on its own evidence.

    run_min_abs also keeps small exposure drift from joining the flash run.
    Without that floor, a low-noise shot can absorb non-flash shoulders and
    make a genuine impulse exceed max_len.

    Returns a list of (start, end) inclusive frame ranges.
    """
    n = feat["n"]
    luma = feat["luma_mean"]
    in_divider = np.zeros(n, dtype=bool)
    for start, end in divider_runs:
        in_divider[start : end + 1] = True

    flashes = []
    claimed = np.zeros(n, dtype=bool)

    for i in range(n):
        if claimed[i] or in_divider[i]:
            continue

        level, noise = _quiet_level(
            luma, i - noise_window, i + noise_window + 1, (i - 1, i + 1)
        )
        run_threshold = level + max(run_k * noise, run_min_abs)
        if luma[i] <= run_threshold:
            continue

        # Growth stops one frame past the longest impulse worth keeping. The
        # threshold is calibrated to the seed's own neighbourhood, so without a
        # bound a seed sitting in a dark stretch grows through everything
        # brighter that follows: one such run swallowed a whole clip and hid
        # every real flash behind it.
        limit = max_len + 1
        start, end = _grow_run(luma, i, run_threshold, limit, in_divider, claimed)

        # Measure the run again from its own peak. The scan enters an impulse
        # on its first frame above threshold, which is a shoulder rather than
        # the peak, so the context window sits off to one side and the
        # threshold is drawn from the footage the flash rose out of instead of
        # the footage surrounding it. Where a shot brightens slightly across
        # the flash that bar comes out too low and both shoulders join the run:
        # at frame 401 the difference was 0.85 luma, enough to stretch a
        # 4-frame impulse to 6 and lose it to the duration cap.
        peak = start + int(np.argmax(luma[start : end + 1]))
        level, noise = _quiet_level(
            luma, peak - noise_window, peak + noise_window + 1, (peak - 1, peak + 1)
        )
        run_threshold = level + max(run_k * noise, run_min_abs)
        start, end = _grow_run(luma, peak, run_threshold, limit, in_divider, claimed)
        claimed[start : end + 1] = True

        if (end - start + 1) > max_len:
            continue

        peak = start + int(np.argmax(luma[start : end + 1]))
        level, noise = _quiet_level(
            luma, start - noise_window, end + noise_window + 1, (start, end)
        )
        rise = luma[peak] - level
        if rise < min_abs_jump or (rise / noise < z_threshold and rise < rise_override):
            continue

        # Must return to where it started: this is what a cut cannot do. Both
        # windows sit outside the run, because on a multi-frame impulse the
        # frames next to the peak are still part of the flash.
        pre = _median(luma, start - window, start)
        post = _median(luma, end + 1, end + 1 + window)
        if pre is None or post is None:
            continue
        if abs(post - pre) / max(pre, 1e-6) > return_error_max:
            continue

        flashes.append((int(start), int(end)))

    return flashes


# --------------------------------------------------------------------------
# Stage 4: arbitration between dividers, flashes and ordinary cuts
# --------------------------------------------------------------------------

def _motion_adjusted_edge_threshold(
    feat, before, after, edge_similar, motion_ratio, edge_floor
):
    """Scale the across-flash edge threshold to the shot's own motion.

    Edge correlation between two frames falls off with the distance between
    them, and how fast it falls off is a property of the shot rather than of
    the flash. In a locked-off shot two frames six apart still correlate at
    ~0.85; in fast-moving footage the same gap inside one continuous shot
    measures ~0.42-0.49. A fixed 0.60 therefore reads ordinary motion as a
    scene change and keeps the flash as a cut.

    The reference is the same measurement over the same gap on flash-free
    footage either side of the flash, so it carries that motion. The busier of
    the two sides is taken, because a camera often settles within a few frames
    of a flash and the calmer side then understates the motion the flash
    itself sits in.

    Two things keep that from excusing a real cut. The threshold can only be
    lowered, never raised, so on the footage 0.60 was calibrated against, where
    the reference sits at 0.84-0.91, nothing changes at all. And edge_floor
    bounds how far it can fall: a cut decorrelates the edges almost completely
    however fast the camera is moving, measuring 0.07-0.11 across the cuts in
    the tuning clip, so no amount of motion brings it within reach of 0.30.
    """
    gap = after - before
    if gap <= 0 or motion_ratio <= 0:
        return edge_similar
    _, left = scene_similarity(feat, before - gap, before)
    _, right = scene_similarity(feat, after, after + gap)
    reference = min(left, right)
    return max(edge_floor, min(edge_similar, motion_ratio * reference))


def arbitrate_cuts(
    feat,
    cut_frames,
    divider_boundaries,
    divider_runs,
    flashes,
    flash_window=3,
    persist_max=0.08,
    persist_window=4,
    edge_similar=0.60,
    edge_motion_ratio=0.80,
    edge_floor=0.30,
):
    """Merge divider boundaries with detector cuts and drop flash artefacts.

    Divider boundaries are locked: they are emitted whether or not the
    detector found them, and they are never tested against the flash logic.

    A cut sitting on a flash is dropped only if the brightness recovers across
    it and the picture either side is structurally the same:

      1. Level. The luma level after the boundary matches the level before it.
         A cut cannot do this, because its brightness change is permanent,
         while a flash by definition gives the brightness back.
      2. Structure. Gradients either side of the impulse still correlate,
         judged against how fast this shot's own motion decorrelates them.

    Both reference frames are anchored immediately outside the impulse and on
    opposite sides of the boundary, rather than at fixed offsets from it. Fixed
    offsets reach into the surrounding footage, and in a burst that lands them
    on other flashes: measuring frame 2161 put the "clean" reference on a frame
    lit by the next flash along, and the comparison collapsed.

    Colour is deliberately not consulted. A histogram gate has to be fixed,
    having no motion reference to scale against, and two frames a few apart in
    moving footage do not share a colour distribution however continuous the
    shot is -- a clean pair straddling one flash here measured 0.55. Gradients
    carry the same evidence and can be scaled to the shot's own motion.
    """
    locked = set(divider_boundaries)
    kept = [(b, "divider") for b in divider_boundaries]
    dropped = []
    luma = feat["luma_mean"]
    n = feat["n"]

    for frame in cut_frames:
        if frame == 0:
            continue
        # A detector cut landing on a divider is redundant: the divider has
        # already contributed its own boundaries.
        if any(s - 2 <= frame <= e + 3 for s, e in divider_runs):
            continue
        if any(abs(frame - b) <= 2 for b in locked):
            continue

        overlapping = [
            (s, e) for s, e in flashes if s - flash_window <= frame <= e + flash_window
        ]
        if not overlapping:
            kept.append((frame, "cut"))
            continue

        span_start = min(s for s, _ in overlapping)
        span_end = max(e for _, e in overlapping)

        # Both windows start outside the impulse. The boundary may sit on the
        # flash's rising edge or on its falling edge, so on one side of it the
        # nearest frames still belong to the flash.
        lo_end = min(span_start, frame)
        hi_start = max(span_end + 1, frame)
        before_level = _median(luma, lo_end - persist_window, lo_end)
        after_level = _median(luma, hi_start, hi_start + persist_window)
        if before_level is not None and after_level is not None:
            persist = abs(after_level - before_level) / max(before_level, 1e-6)
            if persist >= persist_max:
                kept.append((frame, "cut"))
                continue

        before_ref = lo_end - 1
        after_ref = hi_start
        if before_ref < 0 or after_ref >= n or after_ref <= before_ref:
            kept.append((frame, "cut"))
            continue

        _, edge_corr = scene_similarity(feat, before_ref, after_ref)
        edge_threshold = _motion_adjusted_edge_threshold(
            feat, before_ref, after_ref, edge_similar, edge_motion_ratio, edge_floor
        )

        if edge_corr >= edge_threshold:
            dropped.append(int(frame))
        else:
            kept.append((frame, "cut"))

    kept.sort()
    return kept, dropped


# --------------------------------------------------------------------------
# Stage 5: step off blended transition frames
# --------------------------------------------------------------------------

def settle_boundaries(
    feat, cuts, flashes, max_advance=1, stable_hist=0.96, stable_edge=0.92
):
    """Advance each cut to the first frame that fully belongs to the new shot.

    A boundary frame is judged by how much it still differs from the frame
    after it. On a hard cut the detector already fires on the first frame of
    the incoming shot, so that pair sits inside one shot and agrees almost
    perfectly. On a short dissolve the detector fires a frame early, on the
    blend, and the blend disagrees with the clean frame that follows because
    it is still carrying the outgoing shot.

    AdaptiveDetector often proposes both frames. If the next ordinary cut is
    already on the following frame, the earlier (blend) cut is dropped and
    the later one is kept, then that later cut is checked the same way.

    Both channels have to disagree before a boundary moves. Colour alone is
    not enough: a frame can differ in histogram while its gradients are
    untouched, which is a grade or exposure step inside one continuous shot,
    not a transition. Requiring the edges to change as well is what tells a
    dissolve, where the incoming picture is a different picture, apart from a
    recolouring of the same picture.

    max_advance caps how far a lone boundary can travel; max_advance=0 skips
    that step but still collapses adjacent detector doubles. Dividers and
    frame 0 are not moved or dropped.

    Returns (cuts, moved) where moved lists the (from, to) frames that changed.
    """
    ordered = sorted(cuts)
    moved = []
    collapsed = []
    for frame, kind in ordered:
        if (
            collapsed
            and kind != "divider"
            and collapsed[-1][1] != "divider"
            and collapsed[-1][0] > 0
            and frame == collapsed[-1][0] + 1
        ):
            moved.append((int(collapsed[-1][0]), int(frame)))
            collapsed[-1] = (frame, kind)
            continue
        collapsed.append((frame, kind))

    if max_advance <= 0:
        return collapsed, moved

    n = feat["n"]
    in_flash = np.zeros(n, dtype=bool)
    for start, end in flashes:
        in_flash[max(0, start - 1) : min(n, end + 2)] = True

    starts = [f for f, _ in collapsed]
    settled = []

    for i, (frame, kind) in enumerate(collapsed):
        # Dividers carry their own boundary rule and frame 0 is not a cut.
        if kind == "divider" or frame <= 0:
            settled.append((frame, kind))
            continue

        # Never walk into the following shot.
        limit = min(starts[i + 1] if i + 1 < len(starts) else n, n - 1)

        j = frame
        for _ in range(max_advance):
            if j + 1 >= limit or in_flash[j + 1]:
                break
            hist_corr, edge_corr = scene_similarity(feat, j, j + 1)
            if hist_corr >= stable_hist or edge_corr >= stable_edge:
                break
            j += 1

        if j != frame:
            moved.append((int(frame), int(j)))
        settled.append((j, kind))

    deduped = []
    for frame, kind in sorted(settled):
        if deduped and frame == deduped[-1][0]:
            if kind == "divider":
                deduped[-1] = (frame, kind)
            continue
        deduped.append((frame, kind))
    return deduped, moved


# --------------------------------------------------------------------------
# Stage 6: timecode + output
# --------------------------------------------------------------------------

TIMECODE_MODE = "auto"


def _frame_to_ndf(frame_num, rate, separator=":"):
    """Non-drop-frame: a plain base-rate counter, not elapsed time.

    At 29.97 the frames field counts 0-29 and every timecode second holds
    exactly 30 frames, which is what Premiere displays. A timecode second is
    therefore 1.001 real seconds and the label falls about one frame per 33
    seconds behind the wall clock. That lag is inherent to NDF, not an error,
    and it is what keeps these timecodes lined up with the edit timeline.
    """
    total = frame_num // rate
    frames = frame_num % rate
    return (
        f"{total // 3600:02d}:{(total % 3600) // 60:02d}:"
        f"{total % 60:02d}{separator}{frames:02d}"
    )


def _frame_to_df(frame_num, rate, drop_frames=None, separator=":"):
    """Drop-frame: skip frame numbers at the start of most minutes.

    At 29.97 the labels 0 and 1 (0-3 at 59.94) are never used at the start of
    a minute, except in minutes 00, 10, 20, 30, 40 and 50. That keeps the
    displayed clock aligned with real elapsed time despite the 30/1.001
    nominal rate: after 00:00:59:29 comes 00:01:00:02, while 00:10:00:00 is a
    legal code.
    """
    # 2 frames dropped per minute at 29.97; 4 at 59.94.
    if drop_frames is None:
        drop_frames = 2 if rate == 30 else 4
    frames_per_min = rate * 60
    # 9 of every 10 minutes drop frames → 10-min block is shorter by 9*drop.
    frames_per_10min = frames_per_min * 10 - 9 * drop_frames

    tens = frame_num // frames_per_10min
    remainder = frame_num % frames_per_10min

    # Compensate for skipped numbers so integer division yields DF HH:MM:SS:FF.
    drops = tens * 9 * drop_frames
    if remainder > drop_frames:
        drops += drop_frames * (
            (remainder - drop_frames) // (frames_per_min - drop_frames)
        )

    adjusted = frame_num + drops
    return (
        f"{adjusted // (frames_per_min * 60):02d}:"
        f"{(adjusted // frames_per_min) % 60:02d}:"
        f"{(adjusted // rate) % 60:02d}{separator}{adjusted % rate:02d}"
    )


def _resolve_frame_and_fps(timecode, fps=None):
    """Accept either an integer frame + fps or a PySceneDetect FrameTimecode."""
    if fps is None:
        return int(timecode.get_frames()), float(timecode.framerate)
    return int(timecode), float(fps)


def frame_to_smpte(timecode, fps=None, mode=TIMECODE_MODE):
    """Convert a frame position to SMPTE timecode.

    ``timecode`` may be a PySceneDetect FrameTimecode or an integer frame
    number. Pass ``fps`` when supplying an integer.

    mode:
      - "auto": integer fps → NDF ``HH:MM:SS:FF``; non-integer fps → DF
        ``HH:MM:SS;FF`` (default)
      - "ndf": non-drop-frame with ``:`` separators
      - "df": drop-frame for NTSC ~29.97 / ~59.94 with ``:`` separators;
        other rates fall back to NDF

    The counter base has to be an integer because SMPTE is defined that way,
    so fps is rounded here and only here. Use frame_to_seconds for real
    elapsed time.
    """
    if mode not in ("auto", "ndf", "df"):
        raise ValueError(
            f"Unknown timecode mode: {mode!r} (use 'auto', 'ndf', or 'df')"
        )

    frame_num, framerate = _resolve_frame_and_fps(timecode, fps)
    rate = int(round(framerate))
    if rate <= 0:
        raise ValueError(f"Frame rate must be positive, got {framerate!r}")

    if mode == "auto":
        is_integer_fps = abs(framerate - rate) < 1e-3
        if is_integer_fps:
            return _frame_to_ndf(frame_num, rate, separator=":")
        drop_frames = int(round(framerate * 0.066666))
        return _frame_to_df(
            frame_num, rate, drop_frames=drop_frames, separator=";"
        )

    is_ntsc = abs(framerate - 29.97) < 0.02 or abs(framerate - 59.94) < 0.02
    if mode == "df" and is_ntsc and rate in (30, 60):
        return _frame_to_df(frame_num, rate, separator=":")
    return _frame_to_ndf(frame_num, rate, separator=":")


def frame_to_seconds(timecode, fps=None):
    """Real elapsed time, using the true frame rate with no rounding."""
    frame_num, framerate = _resolve_frame_and_fps(timecode, fps)
    return frame_num / framerate


def detect_shots(
    video_path,
    adaptive_threshold=2.5,
    detector_min_scene_len=5,
    window_width=4,
    min_content_val=20,
    output_dir=OUTPUT_DIR,
    cache_dir=FEATURE_CACHE_DIR,
    divider_boundary="both",
    flash_z_threshold=6.0,
    flash_min_abs_jump=1.5,
    flash_rise_override=10.0,
    flash_max_len=5,
    flash_run_min_abs=2.0,
    flash_return_error=0.08,
    flash_persist_max=0.08,
    edge_similar=0.60,
    edge_motion_ratio=0.80,
    edge_floor=0.30,
    settle_advance=1,
    settle_hist=0.96,
    settle_edge=0.92,
    timecode_mode=TIMECODE_MODE,
):
    """Detect shots and write the prediction JSON for one video.

    This variant does not apply a 30-frame output min-length rule.
    detector_min_scene_len is only AdaptiveDetector's internal spacing gate.

    AdaptiveDetector's copy is a pure spacing gate: once it emits a cut it
    refuses another for that many frames, and it makes that decision before
    anything in this pipeline knows what a flash is. A camera flash reads as a
    large hue/saturation change, so the detector fires on the flash frame, and
    the real cut a few frames later is then vetoed and never reaches the flash
    arbitration that would have kept it. Measured on 367803122025RU1: the cuts
    at frames 13894 and 13950 were lost to flashes at 13876 and 13935, both of
    which arbitration went on to discard as false alarms. Lowering the gate to
    5 makes the detector propose both.

    Set detector_min_scene_len=1 to get the detector's full candidate list,
    which is a superset of every larger setting. Changing detector settings
    invalidates the cached cuts and re-decodes.
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_file = os.path.join(output_dir, f"{video_name}{OUTPUT_SUFFIX}.json")

    if os.path.exists(output_file):
        print(
            f"WARNING: skipping {video_name}; output already exists: {output_file}"
        )
        return None

    started_at = time.time()
    lap = _stopwatch()

    feat = extract_features(
        video_path,
        cache_dir=cache_dir,
        adaptive_threshold=adaptive_threshold,
        min_scene_len=detector_min_scene_len,
        window_width=window_width,
        min_content_val=min_content_val,
    )
    fps = feat["fps"]
    cut_frames = feat["cut_frames"]
    features_cached = bool(feat.get("cached"))
    seconds_features = lap()

    divider_boundaries, divider_runs = detect_dividers(feat, boundary=divider_boundary)
    flashes = detect_flashes(
        feat,
        divider_runs,
        z_threshold=flash_z_threshold,
        min_abs_jump=flash_min_abs_jump,
        rise_override=flash_rise_override,
        max_len=flash_max_len,
        run_min_abs=flash_run_min_abs,
        return_error_max=flash_return_error,
    )
    seconds_dividers_flashes = lap()
    seconds_scene_detection = 0.0

    cuts, dropped = arbitrate_cuts(
        feat,
        cut_frames,
        divider_boundaries,
        divider_runs,
        flashes,
        persist_max=flash_persist_max,
        edge_similar=edge_similar,
        edge_motion_ratio=edge_motion_ratio,
        edge_floor=edge_floor,
    )
    cuts, settled = settle_boundaries(
        feat,
        cuts,
        flashes,
        max_advance=settle_advance,
        stable_hist=settle_hist,
        stable_edge=settle_edge,
    )
    cuts = [(0, "cut")] + [c for c in cuts if c[0] != 0]
    seconds_arbitration = lap()

    seconds_total = round(
        seconds_features
        + seconds_dividers_flashes
        + seconds_scene_detection
        + seconds_arbitration,
        3,
    )

    results = {
        "adaptive_threshold": adaptive_threshold,
        "min_scene_len": None,
        "detector_min_scene_len": detector_min_scene_len,
        "window_width": window_width,
        "min_content_val": min_content_val,
        "divider_boundary": divider_boundary,
        "flash_z_threshold": flash_z_threshold,
        "flash_min_abs_jump": flash_min_abs_jump,
        "flash_rise_override": flash_rise_override,
        "flash_max_len": flash_max_len,
        "flash_run_min_abs": flash_run_min_abs,
        "flash_return_error": flash_return_error,
        "flash_persist_max": flash_persist_max,
        "edge_similar": edge_similar,
        "edge_motion_ratio": edge_motion_ratio,
        "edge_floor": edge_floor,
        "settle_advance": settle_advance,
        "settle_hist": settle_hist,
        "settle_edge": settle_edge,
        "timecode_mode": timecode_mode,
        "fps": fps,
        "dividers_detected": len(divider_runs),
        "flashes_detected": len(flashes),
        "cuts_proposed": len(cut_frames),
        "cuts_dropped_as_flash": len(dropped),
        "boundaries_settled": len(settled),
        "settled_moves": [[a, b] for a, b in settled],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started_at)),
        "features_cached": features_cached,
        "processing_seconds": {
            "features": seconds_features,
            "dividers_flashes": seconds_dividers_flashes,
            "scene_detection": seconds_scene_detection,
            "arbitration": seconds_arbitration,
            "total": seconds_total,
        },
        "seconds_per_frame": round(seconds_total / max(feat["n"], 1), 5),
        "realtime_factor": round(feat["n"] / fps / max(seconds_total, 1e-9), 2),
        video_name: {
            "timecode": [frame_to_smpte(f, fps, timecode_mode) for f, _ in cuts],
            "timecode_seconds": [round(frame_to_seconds(f, fps), 4) for f, _ in cuts],
            "frames": [int(f) for f, _ in cuts],
            "cut_type": [k for _, k in cuts],
        },
    }

    os.makedirs(output_dir, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(
        f"{video_name}: {len(cuts)} shots "
        f"({len(divider_runs)} dividers, {len(flashes)} flashes, "
        f"{len(dropped)} flash cuts removed, "
        f"{len(settled)} boundaries settled)"
    )
    print(
        f"  took {seconds_total:.1f}s "
        f"(features {seconds_features:.1f}s"
        f"{' [cached]' if features_cached else ''}, "
        f"flashes {seconds_dividers_flashes:.1f}s, "
        f"arbitration {seconds_arbitration:.1f}s) "
        f"= {results['realtime_factor']}x realtime"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timecode-mode",
        choices=("auto", "ndf", "df"),
        default=TIMECODE_MODE,
        help="SMPTE counting for the timecode field: auto picks NDF for "
        "integer fps and DF for non-integer fps (default: %(default)s)",
    )
    parser.add_argument(
        "--divider-boundary",
        choices=("after", "before", "both"),
        default="both",
        help="Which end(s) of a white divider plate to emit as boundaries "
        "(default: %(default)s; the shotlists carry the WHITE FLASH plate as a "
        "shot of its own, so both ends are real boundaries)",
    )
    parser.add_argument(
        "--detector-min-scene-len",
        type=int,
        default=5,
        help="Spacing gate inside AdaptiveDetector. Keep it small so a flash "
        "mistaken for a cut cannot veto the real cut behind it; 1 proposes "
        "every candidate (default: %(default)s)",
    )
    parser.add_argument(
        "--flash-run-min-abs",
        type=float,
        default=2.0,
        help="Minimum luma rise above the quiet baseline for frames to join a "
        "flash run; prevents minor exposure drift from stretching a flash "
        "past its duration cap (default: %(default)s)",
    )
    parser.add_argument(
        "--settle-advance",
        type=int,
        default=1,
        help="Max frames a boundary may be moved forward, 0 disables "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--settle-hist",
        type=float,
        default=0.96,
        help="Histogram correlation above which a boundary counts as settled "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--settle-edge",
        type=float,
        default=0.92,
        help="Edge correlation above which a boundary counts as settled "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--videos-dir",
        default="videos",
        help="Folder to scan for videos (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Where the prediction JSON is written (default: %(default)s)",
    )
    parser.add_argument(
        "--cache-dir",
        default=FEATURE_CACHE_DIR,
        help="Feature cache directory; empty string disables caching "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Process only these clip IDs (default: all)",
    )
    args = parser.parse_args()

    videos_dir = args.videos_dir
    if not os.path.exists(videos_dir):
        print(f"Videos folder not found: {videos_dir}")
        raise SystemExit(1)

    video_extensions = {".mp4", ".mov", ".mkv", ".avi", ".mxf", ".webm", ".m4v"}
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(videos_dir, f"*{ext}")))
        video_files.extend(glob.glob(os.path.join(videos_dir, f"*{ext.upper()}")))
    video_files = sorted(set(video_files))
    if args.only:
        wanted = set(args.only)
        video_files = [
            p
            for p in video_files
            if os.path.splitext(os.path.basename(p))[0] in wanted
        ]

    if not video_files:
        print(f"No video files found in {videos_dir} folder")
        raise SystemExit(1)

    cache_dir = args.cache_dir or None
    print(f"Found {len(video_files)} video files to process")
    print(f"Timecode mode: {args.timecode_mode}")
    print(f"Divider boundary: {args.divider_boundary}")
    print(
        f"Output min scene length: disabled "
        f"(detector gate: {args.detector_min_scene_len})"
    )
    print(f"Flash run minimum rise: {args.flash_run_min_abs} luma")
    print(f"Settle advance: {args.settle_advance} frames")
    print(f"Feature cache: {cache_dir or '(disabled)'}")
    batch_started = time.perf_counter()
    per_video = []
    skipped = 0
    # for i, video_path in enumerate(video_files, 1):
    #     print(f"\n[{i}/{len(video_files)}] Processing: {video_path}")
    #     result = detect_shots(
    #         video_path=video_path,
    #         output_dir=args.output_dir,
    #         cache_dir=cache_dir,
    #         divider_boundary=args.divider_boundary,
    #         detector_min_scene_len=args.detector_min_scene_len,
    #         flash_run_min_abs=args.flash_run_min_abs,
    #         settle_advance=args.settle_advance,
    #         settle_hist=args.settle_hist,
    #         settle_edge=args.settle_edge,
    #         timecode_mode=args.timecode_mode,
    #     )
    #     if result is None:
    #         skipped += 1
    #         continue
    #     per_video.append(result["processing_seconds"]["total"])


    video_path = "test/488406072026RU1-STRUCTURED-SHOTLIST-COUPANG-DATA-4853.mp4"
    OUTPUT_DIR = "test/"
    detect_shots(
        video_path=video_path,
        output_dir=OUTPUT_DIR,
        cache_dir=cache_dir,
        divider_boundary=args.divider_boundary,
        settle_advance=args.settle_advance,
        settle_hist=args.settle_hist,
        settle_edge=args.settle_edge,
        timecode_mode=args.timecode_mode,
        )

    wall = time.perf_counter() - batch_started
    if not per_video:
        print(
            f"\nNo videos processed ({skipped} skipped); "
            f"finished in {wall / 60:.1f} min"
        )
    else:
        slowest = max(per_video)
        print(
            f"\nAll videos processed successfully in {wall / 60:.1f} min "
            f"({wall / len(per_video):.1f}s per video on average, "
            f"slowest {slowest:.1f}s"
            f"{f', {skipped} skipped' if skipped else ''})"
        )
