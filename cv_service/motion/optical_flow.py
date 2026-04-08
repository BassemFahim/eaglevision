import cv2
import numpy as np


class OpticalFlowAnalyzer:
    """
    Dense Farneback optical flow to compute per-pixel motion magnitude.
    Used to classify equipment bounding box regions as ACTIVE or INACTIVE.
    """

    def __init__(self, motion_threshold: float = 1.5):
        self.motion_threshold = motion_threshold
        self._prev_gray: np.ndarray | None = None

    def compute(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Returns a magnitude map (H x W float32) representing motion per pixel.
        Returns None on the very first frame.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None:
            self._prev_gray = gray
            return None

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        self._prev_gray = gray
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return magnitude

    def reset(self) -> None:
        self._prev_gray = None
