# ============================================================
# Efficient Transformer-CNN Hybrid for Medical Image Segmentation
# Final Code: Baseline vs Parameter-Matched Hybrid
# Author: Jamal Mapp
# ============================================================

# ============================================================
# Imports
# ============================================================
!pip install -q kaggle nibabel

import os
import zipfile
import time
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


# ============================================================
# Kaggle Authentication
# ============================================================
KAGGLE_USERNAME = "jamalmapp"
KAGGLE_KEY = ""  # Personal token please do not use

os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
os.environ["KAGGLE_KEY"] = KAGGLE_KEY


# ============================================================
# Download + Extract BraTS 2020
# ============================================================
ZIP_PATH = "/content/brats20-dataset-training-validation.zip"
DATA_ROOT = "/content/brats2020"

if not os.path.exists(ZIP_PATH):
    !kaggle datasets download -d awsaf49/brats20-dataset-training-validation -p /content

if not os.path.exists(DATA_ROOT):
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(DATA_ROOT)

TRAIN_ROOT = os.path.join(
    DATA_ROOT,
    "BraTS2020_TrainingData",
    "MICCAI_BraTS2020_TrainingData"
)

print("Training cases found:", len(os.listdir(TRAIN_ROOT)))


# ============================================================
# Dataset
# ============================================================
class BraTSDataset(Dataset):
    def __init__(self, root, max_cases=5):
        self.root = root
        self.cases = sorted(os.listdir(root))[:max_cases]

    def load_nii(self, case_dir, key):
        f = [x for x in os.listdir(case_dir) if key in x][0]
        return nib.load(os.path.join(case_dir, f)).get_fdata()

    def normalize(self, x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case_dir = os.path.join(self.root, self.cases[idx])

        t1    = self.normalize(self.load_nii(case_dir, "t1.nii"))[:160, :160, :120]
        t1ce  = self.normalize(self.load_nii(case_dir, "t1ce.nii"))[:160, :160, :120]
        t2    = self.normalize(self.load_nii(case_dir, "t2.nii"))[:160, :160, :120]
        flair = self.normalize(self.load_nii(case_dir, "flair.nii"))[:160, :160, :120]

        seg = self.load_nii(case_dir, "seg.nii")[:160, :160, :120]
        seg[seg == 4] = 3

        x = np.stack([t1, t1ce, t2, flair], axis=0)
        y = seg.astype(np.int64)

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y)


# ============================================================
# Dataset Visualization
# ============================================================
def save_dataset_visual(train_root, save_path="brats_dataset_visual.png"):
    case = sorted(os.listdir(train_root))[0]
    case_dir = os.path.join(train_root, case)

    def load_nii(case_dir, key):
        f = [x for x in os.listdir(case_dir) if key in x][0]
        return nib.load(os.path.join(case_dir, f)).get_fdata()

    def normalize(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    flair = normalize(load_nii(case_dir, "flair.nii"))[:160, :160, :120]
    seg = load_nii(case_dir, "seg.nii")[:160, :160, :120]
    seg[seg == 4] = 3

    slice_idx = np.argmax(seg.sum(axis=(0, 1)))

    img = flair[:, :, slice_idx]
    mask = seg[:, :, slice_idx]

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("FLAIR MRI")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="jet")
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(img, cmap="gray")
    plt.imshow(mask, cmap="jet", alpha=0.4)
    plt.title("Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

save_dataset_visual(TRAIN_ROOT)


# ============================================================
# Dice Metric
# ============================================================
def dice_score(logits, target, eps=1e-6):
    pred = torch.argmax(logits, dim=1)
    dice = 0.0

    for c in range(1, 4):
        p = (pred == c).float()
        t = (target == c).float()
        dice += (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)

    return dice / 3


# ============================================================
# Model Building Blocks
# ============================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()

        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        skip = skip[:, :, :x.shape[2], :x.shape[3], :x.shape[4]]
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class BottleneckTransformer(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()

        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            batch_first=True
        )

    def forward(self, x):
        B, C, H, W, D = x.shape

        x_flat = x.view(B, C, -1).permute(0, 2, 1)
        x_norm = self.norm(x_flat)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)

        return attn_out.permute(0, 2, 1).view(B, C, H, W, D)


# ============================================================
# Baseline 3D U-Net
# ============================================================
class UNet3D_Baseline(nn.Module):
    def __init__(self, base=32, num_classes=4):
        super().__init__()

        self.base = base

        self.enc1 = ConvBlock(4, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)

        self.pool = nn.MaxPool3d(2)

        self.bottleneck = ConvBlock(base * 4, base * 8)

        self.dec3 = UpBlock(base * 8, base * 4, base * 4)
        self.dec2 = UpBlock(base * 4, base * 2, base * 2)
        self.dec1 = UpBlock(base * 2, base, base)

        self.final = nn.Conv3d(base, num_classes, kernel_size=1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))

        b = self.bottleneck(self.pool(s3))

        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return self.final(d1)


# ============================================================
# Parameter-Matched Hybrid U-Net + Transformer
# ============================================================
class UNet3D_Hybrid_ParamMatched(nn.Module):
    def __init__(self, base=31, num_classes=4, heads=4):
        super().__init__()

        self.base = base

        self.enc1 = ConvBlock(4, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)

        self.pool = nn.MaxPool3d(2)

        self.bottleneck = ConvBlock(base * 4, base * 8)

        self.transformer = BottleneckTransformer(
            dim=base * 8,
            heads=heads
        )

        self.dec3 = UpBlock(base * 8, base * 4, base * 4)
        self.dec2 = UpBlock(base * 4, base * 2, base * 2)
        self.dec1 = UpBlock(base * 2, base, base)

        self.final = nn.Conv3d(base, num_classes, kernel_size=1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))

        b = self.pool(s3)
        b = self.bottleneck(b)
        b = self.transformer(b)

        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return self.final(d1)


# ============================================================
# Training Function
# ============================================================
def train_model(model, loader, epochs=15, lr=1e-4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "loss": [],
        "dice": []
    }

    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        dice_sum = 0.0

        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            dice_sum += dice_score(logits.detach(), y).item()

        avg_loss = loss_sum / len(loader)
        avg_dice = dice_sum / len(loader)

        history["loss"].append(avg_loss)
        history["dice"].append(avg_dice)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"- Loss: {avg_loss:.4f} "
            f"- Mean Dice: {avg_dice:.4f}"
        )

    return history


# ============================================================
# Efficiency Metrics
# ============================================================
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_inference_time(model, x, runs=10):
    model.eval()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(3):
            _ = model(x)

    times = []

    with torch.no_grad():
        for _ in range(runs):
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            start = time.time()
            _ = model(x)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            end = time.time()
            times.append(end - start)

    return sum(times) / len(times)


def measure_gpu_memory(model, x):
    if DEVICE.type != "cuda":
        return None

    torch.cuda.reset_peak_memory_stats()

    model.eval()
    with torch.no_grad():
        _ = model(x)

    return torch.cuda.max_memory_allocated() / 1024**2


def estimate_flops(model, x):
    model.eval()

    try:
        with torch.no_grad():
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                with_flops=True,
                profile_memory=False,
                record_shapes=False
            ) as prof:
                _ = model(x)

        total_flops = 0
        for evt in prof.key_averages():
            if evt.flops is not None:
                total_flops += evt.flops

        return total_flops / 1e9

    except Exception as e:
        print("FLOPs estimate unavailable:", e)
        return None


def evaluate_efficiency(models, loader):
    x, _ = next(iter(loader))
    x = x.to(DEVICE)

    results = {}

    for name, model in models.items():
        model = model.to(DEVICE)

        params_total, params_trainable = count_parameters(model)
        inference_time = measure_inference_time(model, x)
        throughput = 1.0 / inference_time
        peak_memory = measure_gpu_memory(model, x)
        flops = estimate_flops(model, x)

        results[name] = {
            "Params (M)": params_total / 1e6,
            "Trainable Params (M)": params_trainable / 1e6,
            "Inference Time (s)": inference_time,
            "Throughput (vol/s)": throughput,
            "Peak GPU Memory (MB)": peak_memory,
            "FLOPs (G)": flops
        }

    return results


# ============================================================
# Plot Training Curves
# ============================================================
def save_training_plots(baseline_history, hybrid_history):
    epochs = np.arange(1, len(baseline_history["loss"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, baseline_history["loss"], label="Baseline U-Net")
    plt.plot(epochs, hybrid_history["loss"], label="Param-Matched Hybrid")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_loss.png", dpi=300, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, baseline_history["dice"], label="Baseline U-Net")
    plt.plot(epochs, hybrid_history["dice"], label="Param-Matched Hybrid")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Dice")
    plt.title("Mean Dice Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("mean_dice.png", dpi=300, bbox_inches="tight")
    plt.show()


# ============================================================
# Save Results Table
# ============================================================
def save_results_table(final_metrics, efficiency_results):
    rows = []

    for model_name in final_metrics:
        rows.append([
            model_name,
            final_metrics[model_name]["Final Dice"],
            final_metrics[model_name]["Final Loss"],
            efficiency_results[model_name]["Params (M)"],
            efficiency_results[model_name]["Inference Time (s)"],
            efficiency_results[model_name]["Throughput (vol/s)"],
            efficiency_results[model_name]["Peak GPU Memory (MB)"],
            efficiency_results[model_name]["FLOPs (G)"]
        ])

    columns = [
        "Model",
        "Dice ↑",
        "Loss ↓",
        "Params (M) ↓",
        "Time (s) ↓",
        "Throughput ↑",
        "Memory (MB) ↓",
        "FLOPs (G) ↓"
    ]

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.axis("off")

    cell_text = []
    for row in rows:
        cell_text.append([
            row[0],
            f"{row[1]:.4f}",
            f"{row[2]:.4f}",
            f"{row[3]:.3f}",
            f"{row[4]:.3f}",
            f"{row[5]:.3f}",
            f"{row[6]:.1f}" if row[6] is not None else "N/A",
            f"{row[7]:.2f}" if row[7] is not None else "N/A"
        ])

    table = ax.table(
        cellText=cell_text,
        colLabels=columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)

    for col in range(len(columns)):
        table[(0, col)].set_text_props(weight="bold")

    plt.title("Quantitative Comparison: Baseline vs Parameter-Matched Hybrid", weight="bold")
    plt.tight_layout()
    plt.savefig("results_table.png", dpi=300, bbox_inches="tight")
    plt.show()


# ============================================================
# Run
# ============================================================
MAX_CASES = 5
EPOCHS = 15

dataset = BraTSDataset(TRAIN_ROOT, max_cases=MAX_CASES)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

baseline = UNet3D_Baseline(base=32).to(DEVICE)

# base=31 keeps the hybrid close to baseline parameter budget:
# Baseline base=32 ≈ 5.60M params
# Hybrid base=31 ≈ 5.50M params
hybrid = UNet3D_Hybrid_ParamMatched(base=31, heads=4).to(DEVICE)

print("\n--- Parameter Counts Before Training ---")
for name, model in {
    "Baseline U-Net": baseline,
    "Param-Matched Hybrid": hybrid
}.items():
    total, trainable = count_parameters(model)
    print(f"{name}: {total/1e6:.3f}M params, {trainable/1e6:.3f}M trainable")


print("\n--- Training Baseline U-Net ---")
baseline_history = train_model(baseline, loader, epochs=EPOCHS)

print("\n--- Training Parameter-Matched Hybrid ---")
hybrid_history = train_model(hybrid, loader, epochs=EPOCHS)

print("\n--- Evaluating Efficiency ---")
models = {
    "Baseline U-Net": baseline,
    "Param-Matched Hybrid": hybrid
}

efficiency_results = evaluate_efficiency(models, loader)

for name, r in efficiency_results.items():
    print(f"\n{name}")
    for k, v in r.items():
        if v is None:
            print(f"  {k}: N/A")
        else:
            print(f"  {k}: {v:.3f}")


# ============================================================
# Visuals
# ============================================================
final_metrics = {
    "Baseline U-Net": {
        "Final Dice": baseline_history["dice"][-1],
        "Final Loss": baseline_history["loss"][-1]
    },
    "Param-Matched Hybrid": {
        "Final Dice": hybrid_history["dice"][-1],
        "Final Loss": hybrid_history["loss"][-1]
    }
}

save_training_plots(baseline_history, hybrid_history)
save_results_table(final_metrics, efficiency_results)

print("\nSaved report visuals:")
print("  brats_dataset_visual.png")
print("  training_loss.png")
print("  mean_dice.png")
print("  results_table.png")

print("\nComplete.")