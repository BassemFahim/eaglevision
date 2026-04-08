from collections import defaultdict
import numpy as np


class SimpleTracker:
    """
    Lightweight IoU-based tracker that assigns stable IDs to detections
    across frames. No external dependency needed.
    """

    def __init__(self, iou_threshold: float = 0.3, max_lost: int = 15):
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self._next_id = 1
        self._tracks: dict[int, dict] = {}   # id -> {bbox, class_name, lost}

    @staticmethod
    def _iou(a: list, b: list) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)

    def update(self, detections: list[dict]) -> list[dict]:
        """
        Match detections to existing tracks, assign equipment_id strings.

        Returns:
            detections list enriched with 'equipment_id' key.
        """
        matched_track_ids = set()
        result = []

        for det in detections:
            best_id, best_iou = None, self.iou_threshold
            for tid, track in self._tracks.items():
                if track["class_name"] != det["class_name"]:
                    continue
                iou = self._iou(det["bbox"], track["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None:
                self._tracks[best_id]["bbox"] = det["bbox"]
                self._tracks[best_id]["lost"] = 0
                matched_track_ids.add(best_id)
                eq_id = best_id
            else:
                eq_id = self._next_id
                prefix = det["class_name"][:2].upper()
                self._tracks[eq_id] = {
                    "bbox": det["bbox"],
                    "class_name": det["class_name"],
                    "lost": 0,
                    "label": f"{prefix}-{eq_id:03d}",
                }
                self._next_id += 1

            det["equipment_id"] = self._tracks[eq_id]["label"]
            result.append(det)

        # Age unmatched tracks
        for tid in list(self._tracks.keys()):
            if tid not in matched_track_ids:
                self._tracks[tid]["lost"] += 1
                if self._tracks[tid]["lost"] > self.max_lost:
                    del self._tracks[tid]

        return result
