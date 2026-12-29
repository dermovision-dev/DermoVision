import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from sklearn.metrics import classification_report, confusion_matrix
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ---------------- CONFIG ----------------
DATA_DIR = "data"
MODEL_PATH = os.path.join("models", "best_efficientnet_b0.pth")
VAL_CSV = os.path.join("outputs", "val_split.csv")
OUTPUT_DIR = "outputs"
MODEL_NAME = "efficientnet_b0"
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Map local image paths
image_paths = glob.glob(os.path.join(DATA_DIR, "**", "*.jpg"), recursive=True)
path_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in image_paths}

val_df = pd.read_csv(VAL_CSV)
val_df["path"] = val_df["image_id"].map(path_dict)
val_df = val_df.dropna(subset=["path"]).reset_index(drop=True)
print(f"Evaluating on {len(val_df)} validation images using {DEVICE}...")

tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class ValDataset(Dataset):
    def __init__(self, df):
        self.df = df
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        img = Image.open(self.df.loc[idx, "path"]).convert("RGB")
        label = int(self.df.loc[idx, "label"])
        return tfms(img), label

loader = DataLoader(ValDataset(val_df), batch_size=32, shuffle=False)

# Load model
model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE).eval()

all_preds, all_targets = [], []
with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_targets.extend(labels.numpy())

# Print classification report
print("\n--- Classification Report ---")
print(classification_report(all_targets, all_preds, target_names=CLASS_NAMES, digits=4))

# Save Confusion Matrix
cm = confusion_matrix(all_targets, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("DermoVision - Confusion Matrix (HAM10000)")
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path)
plt.close()
print(f"Saved confusion matrix to {cm_path}")

# Generate a sample Grad-CAM visualization
target_layers = [model.conv_head]
cam = GradCAM(model=model, target_layers=target_layers)

sample_row = val_df[val_df["dx"] == "mel"].iloc[0] if (val_df["dx"] == "mel").any() else val_df.iloc[0]
orig_img = Image.open(sample_row["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
rgb_img = np.float32(orig_img) / 255.0
input_tensor = tfms(orig_img).unsqueeze(0).to(DEVICE)

grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(orig_img)
plt.title(f"Original: {sample_row['dx']}")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(visualization)
plt.title("Grad-CAM Heatmap")
plt.axis("off")
plt.tight_layout()
gradcam_path = os.path.join(OUTPUT_DIR, "gradcam_sample.png")
plt.savefig(gradcam_path)
plt.close()
print(f"Saved Grad-CAM sample to {gradcam_path}")