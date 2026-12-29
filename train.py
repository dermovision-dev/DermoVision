import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, classification_report

# ---------------- CONFIG ----------------
DATA_DIR = "data"
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
MODEL_NAME = "efficientnet_b0"   # Change to "resnet50" to compare!
IMG_SIZE = 224
BATCH_SIZE = 32                  # Lower to 16 if your laptop runs out of RAM/VRAM
EPOCHS = 10                      # Increase to 15-20 if using a GPU
LR = 1e-4
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# 7 HAM10000 Classes
CLASS_MAP = {
    "nv": 0,     # Melanocytic nevi
    "mel": 1,    # Melanoma
    "bkl": 2,    # Benign keratosis-like lesions
    "bcc": 3,    # Basal cell carcinoma
    "akiec": 4,  # Actinic keratoses
    "vasc": 5,   # Vascular lesions
    "df": 6      # Dermatofibroma
}
IDX_TO_CLASS = {v: k for k, v in CLASS_MAP.items()}


# ---------------- FOCAL LOSS ----------------
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean() if self.reduction == "mean" else focal_loss.sum()


# ---------------- DATASET ----------------
class SkinLesionDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, "path"]
        label = self.df.loc[idx, "label"]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def load_dataframe():
    meta_path = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
    df = pd.read_csv(meta_path)

    # Map image_id to actual file path across both folders
    image_paths = glob.glob(os.path.join(DATA_DIR, "*", "*.jpg"))
    path_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in image_paths}

    df["path"] = df["image_id"].map(path_dict)
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    df["label"] = df["dx"].map(CLASS_MAP)
    print(f"Loaded {len(df)} images across {df['dx'].nunique()} classes.")
    return df


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = load_dataframe()

    # Split by lesion_id so the same lesion doesn't appear in both train & val
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, val_idx = next(gss.split(df, groups=df["lesion_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    print(f"Train samples: {len(train_df)} | Val samples: {len(val_df)}")

    # Augmentations
    train_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(SkinLesionDataset(train_df, train_tfms), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(SkinLesionDataset(val_df, val_tfms), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Save val_df for evaluate.py
    val_df.to_csv(os.path.join(OUTPUT_DIR, "val_split.csv"), index=False)

    # Compute class weights for Focal Loss
    class_counts = train_df["label"].value_counts().sort_index().values
    weights = 1.0 / torch.tensor(class_counts, dtype=torch.float32)
    weights = (weights / weights.sum() * len(CLASS_MAP)).to(DEVICE)

    # Load Pre-trained Transfer Learning Model
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=len(CLASS_MAP))
    model = model.to(DEVICE)

    criterion = FocalLoss(alpha=weights, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        preds, targets = [], []
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [Val]"):
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                preds.extend(outputs.argmax(dim=1).cpu().numpy())
                targets.extend(labels.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_acc = np.mean(np.array(preds) == np.array(targets))
        val_f1 = f1_score(targets, preds, average="macro")
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(f"Epoch {epoch}: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f} | Val Acc={val_acc:.4f} | Macro F1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = os.path.join(MODEL_DIR, f"best_{MODEL_NAME}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved new best model to {save_path} (Macro F1: {best_f1:.4f})")

    # Save training curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.title("Loss Curve")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["val_acc"], label="Val Accuracy")
    plt.plot(history["val_f1"], label="Val Macro F1")
    plt.title("Validation Metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"))
    print("Training complete! Curves saved to outputs/training_curves.png")


if __name__ == "__main__":
    main()