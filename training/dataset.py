import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ACTIVITY_MAP = {"digging": 0, "swinging_loading": 1, "dumping": 2, "waiting": 3}
CLIP_LEN  = 16
FRAME_SIZE = (112, 112)


class ConstructionDataset(Dataset):
    def __init__(self, root: str = "training/data/clips"):
        self.samples: list[tuple[str, int]] = []
        for label, idx in ACTIVITY_MAP.items():
            folder = os.path.join(root, label)
            if not os.path.exists(folder):
                continue
            for f in os.listdir(folder):
                if f.endswith(".mp4"):
                    self.samples.append((os.path.join(folder, f), idx))
        print(f"Dataset loaded: {len(self.samples)} clips across {len(ACTIVITY_MAP)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret or len(frames) >= CLIP_LEN:
                break
            frame = cv2.resize(frame, FRAME_SIZE)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame.astype(np.float32) / 255.0)
        cap.release()

        while len(frames) < CLIP_LEN:
            frames.insert(0, frames[0] if frames else np.zeros((*FRAME_SIZE, 3), np.float32))

        clip = np.stack(frames[-CLIP_LEN:]).transpose(3, 0, 1, 2)   # C,T,H,W
        return torch.from_numpy(clip), label
