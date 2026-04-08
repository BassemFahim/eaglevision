from collections import deque
import numpy as np


class FrameBuffer:
    """
    Fixed-length sliding window of cropped ROI frames per machine.
    Fed into the C3D classifier every N frames.
    """

    def __init__(self, maxlen: int = 16):
        self._buf: deque[np.ndarray] = deque(maxlen=maxlen)
        self.last_activity: str = "WAITING"
        self.last_confidence: float = 0.0

    def add(self, frame: np.ndarray) -> None:
        self._buf.append(frame)

    def get(self) -> list[np.ndarray]:
        return list(self._buf)

    def ready(self) -> bool:
        return len(self._buf) >= 4   # minimum frames before classifying
