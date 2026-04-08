import os
from dotenv import load_dotenv

load_dotenv()

KAFKA_SERVERS          = os.getenv("KAFKA_SERVERS", "localhost:9092")
KAFKA_TOPIC            = os.getenv("KAFKA_TOPIC", "equipment-events")
VIDEO_PATH             = os.getenv("VIDEO_PATH", "input.mp4")
YOLO_MODEL             = os.getenv("YOLO_MODEL", "yolov8m.pt")
C3D_WEIGHTS            = os.getenv("C3D_WEIGHTS", None)
MOTION_THRESHOLD       = float(os.getenv("MOTION_THRESHOLD", "1.5"))
CLASSIFY_EVERY_N       = int(os.getenv("CLASSIFY_EVERY_N_FRAMES", "8"))
