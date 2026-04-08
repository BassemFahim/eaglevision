"""
EagleVision CV Service — main pipeline entry point.

Flow per frame:
  1. Read frame from video source
  2. YOLO detects equipment bounding boxes
  3. SimpleTracker assigns stable equipment IDs
  4. OpticalFlow + RegionAnalyzer → ACTIVE / INACTIVE + motion_source
  5. FrameBuffer accumulates ROI crops per machine
  6. C3D classifies activity every N frames
  7. TimeTracker updates working/idle counters
  8. KafkaProducer publishes JSON payload
"""
import logging
import time
import cv2

from cv_service.utils.config import (
    KAFKA_SERVERS, KAFKA_TOPIC, VIDEO_PATH,
    YOLO_MODEL, C3D_WEIGHTS, CLASSIFY_EVERY_N,
)
from cv_service.detector.yolo_detector import YOLODetector
from cv_service.detector.tracker import SimpleTracker
from cv_service.motion.optical_flow import OpticalFlowAnalyzer
from cv_service.motion.region_analyzer import RegionMotionAnalyzer
from cv_service.activity.c3d_classifier import C3DClassifier
from cv_service.activity.frame_buffer import FrameBuffer
from cv_service.producer.kafka_producer import EquipmentEventProducer
from cv_service.utils.time_tracker import MachineTimeTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cv_service.main")


def run() -> None:
    logger.info("Starting CV pipeline | video=%s", VIDEO_PATH)

    # --- Initialise components ---
    detector   = YOLODetector(YOLO_MODEL)
    tracker    = SimpleTracker()
    flow       = OpticalFlowAnalyzer()
    region     = RegionMotionAnalyzer(flow)
    c3d        = C3DClassifier(C3D_WEIGHTS)
    producer   = EquipmentEventProducer(KAFKA_SERVERS, KAFKA_TOPIC)

    # Per-machine state
    time_trackers: dict[str, MachineTimeTracker] = {}
    frame_buffers: dict[str, FrameBuffer] = {}

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_delay = 1.0 / fps
    frame_id = 0

    logger.info("Video opened | fps=%.1f", fps)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                logger.info("End of video stream at frame %d", frame_id)
                break

            # 1. Compute optical flow magnitude map
            magnitude = flow.compute(frame)

            # 2. Detect + track equipment
            detections = detector.detect(frame)
            detections = tracker.update(detections)

            for det in detections:
                eq_id    = det["equipment_id"]
                eq_class = det["class_name"]
                bbox     = det["bbox"]

                # Init per-machine state on first appearance
                if eq_id not in time_trackers:
                    time_trackers[eq_id] = MachineTimeTracker(eq_id)
                    frame_buffers[eq_id] = FrameBuffer(maxlen=16)
                    logger.info("New machine detected: %s (%s)", eq_id, eq_class)

                # 3. Motion analysis → state + motion_source
                if magnitude is not None:
                    is_active, motion_source, _ = region.analyze(magnitude, bbox)
                else:
                    is_active, motion_source = False, "none"

                state = "ACTIVE" if is_active else "INACTIVE"
                time_trackers[eq_id].update(state)

                # 4. Accumulate ROI crop for C3D
                x1, y1, x2, y2 = (int(v) for v in bbox)
                roi = frame[max(0,y1):y2, max(0,x1):x2]
                frame_buffers[eq_id].add(roi)

                # 5. Activity classification (every N frames)
                if frame_id % CLASSIFY_EVERY_N == 0 and frame_buffers[eq_id].ready():
                    activity, conf = c3d.classify(frame_buffers[eq_id].get())
                    frame_buffers[eq_id].last_activity = activity
                    frame_buffers[eq_id].last_confidence = conf
                else:
                    activity = frame_buffers[eq_id].last_activity

                # 6. Build and publish Kafka payload
                payload = EquipmentEventProducer.build_payload(
                    frame_id, eq_id, eq_class,
                    state, activity, motion_source,
                    time_trackers[eq_id],
                )
                producer.send(payload)

                logger.debug(
                    "frame=%d id=%s state=%s activity=%s motion=%s util=%.1f%%",
                    frame_id, eq_id, state, activity,
                    motion_source, time_trackers[eq_id].utilization_percent,
                )

            frame_id += 1
            time.sleep(frame_delay)   # pace to real-time

    finally:
        cap.release()
        producer.flush()
        logger.info("Pipeline finished. Total frames processed: %d", frame_id)


if __name__ == "__main__":
    run()
