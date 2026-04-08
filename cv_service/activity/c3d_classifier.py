import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision.models.video import r3d_18, R3D_18_Weights

ACTIVITY_LABELS = ["DIGGING", "SWINGING_LOADING", "DUMPING", "WAITING"]
CLIP_LEN = 16
FRAME_SIZE = (112, 112)


class C3DClassifier:
    """
    R3D-18 (3D ResNet) fine-tuned on 4 construction activity classes.
    C3D principle: 3D convolutions capture spatio-temporal motion patterns
    that 2D CNNs miss — critical for distinguishing digging vs swinging.
    """

    def __init__(self, weights_path: str | None = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.clip_len = CLIP_LEN
        self.frame_size = FRAME_SIZE

        # Load backbone with optional pretrained weights
        self.model = r3d_18(weights=R3D_18_Weights.DEFAULT if weights_path is None else None)
        self.model.fc = nn.Linear(512, len(ACTIVITY_LABELS))

        if weights_path:
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)

        self.model.eval().to(self.device)

    def _preprocess(self, frames: list[np.ndarray]) -> torch.Tensor:
        """Resize, normalize, and stack frames into (1, C, T, H, W) tensor."""
        processed = []
        for f in frames:
            if f is None or f.size == 0:
                continue
            f = cv2.resize(f, self.frame_size)
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            f = f.astype(np.float32) / 255.0
            processed.append(f)

        # Pad to clip_len if short
        while len(processed) < self.clip_len:
            processed.insert(0, processed[0] if processed else np.zeros((*self.frame_size, 3), dtype=np.float32))

        # Use last clip_len frames
        processed = processed[-self.clip_len:]
        clip = np.stack(processed)             # (T, H, W, C)
        clip = clip.transpose(3, 0, 1, 2)     # (C, T, H, W)
        return torch.from_numpy(clip).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def classify(self, frames: list[np.ndarray]) -> tuple[str, float]:
        """
        Args:
            frames: list of BGR numpy arrays (ROI crops per machine).

        Returns:
            (activity_label, confidence_score)
        """
        if not frames:
            return "WAITING", 0.0
        try:
            clip = self._preprocess(frames)
            logits = self.model(clip)
            probs = torch.softmax(logits, dim=1)[0]
            idx = int(probs.argmax())
            return ACTIVITY_LABELS[idx], round(float(probs[idx]), 3)
        except Exception:
            return "WAITING", 0.0
