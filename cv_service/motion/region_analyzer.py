import numpy as np
from cv_service.motion.optical_flow import OpticalFlowAnalyzer


class RegionMotionAnalyzer:
    """
    Analyses motion inside a bounding box by splitting it into
    sub-regions (upper arm / lower tracks) to detect articulated motion.

    This solves the core challenge: an excavator arm digging while
    the tracks are completely stationary should still read as ACTIVE.
    """

    def __init__(self, flow_analyzer: OpticalFlowAnalyzer):
        self.flow = flow_analyzer

    def analyze(
        self,
        magnitude: np.ndarray,
        bbox: list[float],
    ) -> tuple[bool, str, dict]:
        """
        Args:
            magnitude: H x W flow magnitude map from OpticalFlowAnalyzer.
            bbox: [x1, y1, x2, y2] bounding box in pixel coords.

        Returns:
            (is_active, motion_source, region_stats)
            motion_source ∈ {"full", "arm_only", "tracks_only", "none"}
        """
        x1, y1, x2, y2 = (int(v) for v in bbox)
        h, w = magnitude.shape

        # Clamp to frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        roi = magnitude[y1:y2, x1:x2]
        if roi.size == 0:
            return False, "none", {}

        roi_h = roi.shape[0]
        upper = roi[: roi_h // 2, :]   # arm / bucket region
        lower = roi[roi_h // 2 :, :]   # tracks / chassis region

        mean_upper = float(np.mean(upper))
        mean_lower = float(np.mean(lower))
        mean_total = float(np.mean(roi))

        upper_active = mean_upper > self.flow.motion_threshold
        lower_active = mean_lower > self.flow.motion_threshold

        stats = {
            "mean_total": round(mean_total, 3),
            "mean_upper": round(mean_upper, 3),
            "mean_lower": round(mean_lower, 3),
        }

        if upper_active and lower_active:
            return True, "full", stats
        elif upper_active:
            return True, "arm_only", stats    # articulated motion detected
        elif lower_active:
            return True, "tracks_only", stats
        else:
            return False, "none", stats
