import subprocess
import json

VIDEO_PATH = "367503122025RU1.mp4"


def get_fps(video_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            video_path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    streams = json.loads(result.stdout).get("streams", [])
    for stream in streams:
        if stream.get("codec_type") == "video":
            r_frame_rate = stream.get("r_frame_rate", "")
            num, den = r_frame_rate.split("/")
            return float(num) / float(den)

    raise ValueError("No video stream found in the file.")


if __name__ == "__main__":
    fps = get_fps(VIDEO_PATH)
    print(f"FPS: {fps:.4f}")
