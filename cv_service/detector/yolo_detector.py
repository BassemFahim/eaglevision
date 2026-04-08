import numpy as np
from ultralytics import YOLO


class YOLODetector:
    """
    Wraps YOLOv8 to detect construction equipment.
    Returns normalized detection dicts for downstream processing.
    """

    EQUIPMENT_KEYWORDS = {"excavator", "bulldozer", "truck", "crane", "loader"}

    def __init__(self, model_path: str = "yolov8m.pt", conf: float = 0.4):
        self.model = YOLO(model_path)
        self.conf = conf

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on a single frame.

        Returns:
            List of dicts with keys: bbox, class_id, class_name, conf
        """
        results = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        detections = []
        for box in results.boxes:
            class_name = self.model.names[int(box.cls)].lower()
            detections.append({
                "bbox": [round(v, 1) for v in box.xyxy[0].tolist()],
                "class_id": int(box.cls),
                "class_name": class_name,
                "conf": round(float(box.conf), 3),
            })
        return detections
