"""
Fine-tune R3D-18 on construction activity clips.
Run AFTER downloading videos and extracting clips.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.models.video import r3d_18, R3D_18_Weights
from training.dataset import ConstructionDataset
import os

EPOCHS    = 30
LR        = 1e-4
BATCH     = 4
OUT_PATH  = "cv_service/weights/c3d_construction.pth"
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

ds = ConstructionDataset()
val_len  = max(1, int(len(ds) * 0.2))
train_ds, val_ds = random_split(ds, [len(ds) - val_len, val_len])

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=2)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=2)

model = r3d_18(weights=R3D_18_Weights.DEFAULT)
model.fc = nn.Linear(512, 4)
model = model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

best_val_acc = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for clips, labels in train_loader:
        clips, labels = clips.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(clips), labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for clips, labels in val_loader:
            clips, labels = clips.to(device), labels.to(device)
            preds = model(clips).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    val_acc = correct / total if total else 0
    scheduler.step()
    print(f"Epoch {epoch:02d}/{EPOCHS}  loss={train_loss/len(train_loader):.4f}  val_acc={val_acc:.2%}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        torch.save(model.state_dict(), OUT_PATH)
        print(f"  Saved best model → {OUT_PATH}")

print(f"\nTraining complete. Best val accuracy: {best_val_acc:.2%}")
