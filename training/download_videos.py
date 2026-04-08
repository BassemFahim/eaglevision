"""Download YouTube training videos using yt-dlp."""
import subprocess, os


## These are the videos we will use for training. They cover a range of topics and styles. 
## Also you can add more videos to this list as needed.
## what data is used for training is very important, so choose wisely!
URLS = [
    "https://www.youtube.com/watch?v=0SlUM1anZa8",
    "https://www.youtube.com/watch?v=BKiNmPHRHJc",
    "https://www.youtube.com/watch?v=5n2bztnogZc",
    "https://www.youtube.com/watch?v=JyxxkKFc6fU",
]
OUT = "training/data/videos"
os.makedirs(OUT, exist_ok=True)

for url in URLS:
    subprocess.run([
        "yt-dlp", "-f", "bestvideo[height<=720][ext=mp4]+bestaudio/best",
        "--merge-output-format", "mp4",
        "-o", f"{OUT}/%(title)s.%(ext)s", url
    ])
