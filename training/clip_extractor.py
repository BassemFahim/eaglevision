"""
Extract labeled activity clips from downloaded videos using FFmpeg.
Edit CLIPS list below with your timestamps after reviewing the videos.
"""
import subprocess, os

# Format: (input_file, start_time, duration_seconds, label, clip_name)
CLIPS = [
    ("training/data/videos/excavator1.mp4", "00:00:10", 8, "digging",          "dig_001"),
    ("training/data/videos/excavator1.mp4", "00:00:30", 8, "swinging_loading", "swing_001"),
    ("training/data/videos/excavator1.mp4", "00:01:00", 8, "dumping",          "dump_001"),
    ("training/data/videos/excavator1.mp4", "00:02:00", 8, "waiting",          "wait_001"),
]

for src, start, dur, label, name in CLIPS:
    out_dir = f"training/data/clips/{label}"
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-i", src, "-ss", start, "-t", str(dur),
        "-c", "copy", f"{out_dir}/{name}.mp4", "-y"
    ])
    print(f"Extracted: {label}/{name}.mp4")
