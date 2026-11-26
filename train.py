#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic Segmentation on Oxford-IIIT Pet Dataset (7 349 real photos + pixel masks).
Fair equal-epoch (8 epochs each) comparison of two pretrained timm-encoder U-Net architectures:
  - Baseline: U-Net ResNet-18 (CrossEntropy loss, no augmentation)
  - Main:     U-Net ResNet-34 (Hybrid CE + Dice loss + Albumentations with fill_mask=1 background)
Evaluates mIoU, mDice, Boundary IoU, and Pixel Accuracy on the official holdout test split (3 669 images),
exports to ONNX Runtime (FP32 & Dynamic INT8), benchmarks CPU latency, and renders qualitative results.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
NUM_CLASSES = 3  # 0: pet foreground, 1: background, 2: boundary/outline
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_pet_dir() -> Path:
    candidates = [
        PROJECT_DIR / "data" / "oxford-iiit-pet",
        PROJECT_DIR.parents[2] / "data" / "oxford-iiit-pet",
        Path(r"d:\Work\resume\data\oxford-iiit-pet"),
    ]
    for p in candidates:
        if (p / "images").exists() and (p / "annotations" / "trimaps").exists():
            return p.resolve()
    raise FileNotFoundError("Could not locate oxford-iiit-pet directory.")


def load_split_names(pet_dir: Path, filename: str) -> list[str]:
    names = []
    img_dir = pet_dir / "images"
    mask_dir = pet_dir / "annotations" / "trimaps"
    for line in (pet_dir / "annotations" / filename).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        stem = line.split()[0]
        img_p = img_dir / f"{stem}.jpg"
        msk_p = mask_dir / f"{stem}.png"
        if img_p.exists() and msk_p.exists():
            names.append(stem)
    return names


def preload_resized_arrays(pet_dir: Path, stems: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Decode and resize images & trimap masks to 224x224 uint8 once in RAM for fast GPU training."""
    n = len(stems)
    imgs = np.empty((n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    masks = np.empty((n, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    img_dir = pet_dir / "images"
    mask_dir = pet_dir / "annotations" / "trimaps"
    for i, stem in enumerate(stems):
        im = cv2.imread(str(img_dir / f"{stem}.jpg"), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Failed to read {stem}.jpg")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        mk = cv2.imread(str(mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        mk = cv2.resize(mk, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        # Trimap values: 1=foreground, 2=background, 3=boundary -> remap to 0, 1, 2
        imgs[i] = im
        masks[i] = np.clip(mk.astype(np.int16) - 1, 0, 2).astype(np.uint8)
    return imgs, masks


class CachedPetSegDataset(Dataset):
    def __init__(self, imgs: np.ndarray, masks: np.ndarray, transform=None):
        self.imgs = imgs
        self.masks = masks
        self.transform = transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = self.imgs[idx]
        mask = self.masks[idx]
        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug["image"], aug["mask"]
        img_f = (img.astype(np.float32) / 255.0 - MEAN) / STD
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1))
        mask_t = torch.from_numpy(mask.astype(np.int64))
        return img_t, mask_t


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x)


class TimmUNet(nn.Module):
    """Clean U-Net decoder over pretrained timm multi-scale feature encoder."""

    def __init__(self, encoder_name: str = "resnet34", num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        self.encoder = timm.create_model(encoder_name, pretrained=pretrained, features_only=True)
        chs = self.encoder.feature_info.channels()  # [64, 64, 128, 256, 512] for resnet18/34
        self.dec4 = DecoderBlock(chs[4], chs[3], 256)
        self.dec3 = DecoderBlock(256, chs[2], 128)
        self.dec2 = DecoderBlock(128, chs[1], 64)
        self.dec1 = DecoderBlock(64, chs[0], 32)
        self.head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = self.encoder(x)
        d = self.dec4(feats[4], feats[3])
        d = self.dec3(d, feats[2])
        d = self.dec2(d, feats[1])
        d = self.dec1(d, feats[0])
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        return self.head(d)


class HybridCEDiceLoss(nn.Module):
    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets)
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        union = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (union + self.smooth)).mean()
        return self.ce_weight * ce + self.dice_weight * dice_loss


@torch.no_grad()
def evaluate_segmentation(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
        preds = logits.argmax(dim=1).cpu().numpy().ravel()
        trues = masks.numpy().ravel()
        valid = (trues >= 0) & (trues < NUM_CLASSES)
        idx = trues[valid] * NUM_CLASSES + preds[valid]
        conf += np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(axis=0) - tp
    fn = conf.sum(axis=1) - tp

    iou_per_class = tp / np.maximum(tp + fp + fn, 1.0)
    dice_per_class = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1.0)
    pixel_acc = float(tp.sum() / max(conf.sum(), 1))

    fg_tp = float(conf[0, 0] + conf[0, 2] + conf[2, 0] + conf[2, 2])
    fg_fp = float(conf[1, 0] + conf[1, 2])
    fg_fn = float(conf[0, 1] + conf[2, 1])
    fg_iou = fg_tp / max(fg_tp + fg_fp + fg_fn, 1.0)
    fg_dice = (2.0 * fg_tp) / max(2.0 * fg_tp + fg_fp + fg_fn, 1.0)

    return {
        "miou_3class": round(float(iou_per_class.mean()), 4),
        "mdice_3class": round(float(dice_per_class.mean()), 4),
        "pixel_acc": round(pixel_acc, 4),
        "pet_fg_iou": round(float(fg_iou), 4),
        "pet_fg_dice": round(float(fg_dice), 4),
        "class_iou": {
            "foreground": round(float(iou_per_class[0]), 4),
            "background": round(float(iou_per_class[1]), 4),
            "boundary": round(float(iou_per_class[2]), 4),
        },
    }


def train_unet(
    encoder_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    epochs: int,
    lr: float,
    tag: str,
) -> tuple[nn.Module, dict]:
    model = TimmUNet(encoder_name=encoder_name, num_classes=NUM_CLASSES, pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_miou = -1.0
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, masks in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
        scheduler.step()

        val_m = evaluate_segmentation(model, val_loader, device)
        avg_loss = running_loss / max(len(train_loader), 1)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(avg_loss, 4),
                "val_miou": val_m["miou_3class"],
                "val_dice": val_m["mdice_3class"],
            }
        )
        print(
            f"      [{tag}] ep {ep}/{epochs}: loss={avg_loss:.4f}, "
            f"val_mIoU={val_m['miou_3class']:.4f}, val_Dice={val_m['mdice_3class']:.4f}, "
            f"boundary_IoU={val_m['class_iou']['boundary']:.4f}"
        )
        if val_m["miou_3class"] > best_miou:
            best_miou = val_m["miou_3class"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, {
        "encoder": encoder_name,
        "epochs": epochs,
        "params_m": round(n_params / 1e6, 2),
        "train_sec": round(train_sec, 1),
        "history": history,
    }


def export_and_benchmark_onnx(model: nn.Module, test_loader: DataLoader) -> dict:
    model_cpu = model.to("cpu").eval()
    onnx_fp32_path = ARTIFACTS_DIR / "unet_resnet34_fp32.onnx"
    onnx_int8_path = ARTIFACTS_DIR / "unet_resnet34_int8.onnx"
    torch.save(model_cpu.state_dict(), ARTIFACTS_DIR / "unet_resnet34.pt")

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_fp32_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )

    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QInt8,
    )

    sample_batch, _ = next(iter(test_loader))
    sample_one = sample_batch[:1]
    sample_np = sample_one.numpy()

    # PyTorch FP32 CPU benchmark (4 threads, batch=1, 224x224)
    torch.set_num_threads(4)
    with torch.no_grad():
        pt_out = model_cpu(sample_one).numpy()
        for _ in range(10):
            _ = model_cpu(sample_one)
        pt_times = []
        for _ in range(80):
            t0 = time.perf_counter()
            _ = model_cpu(sample_one)
            pt_times.append((time.perf_counter() - t0) * 1000.0)
    del model_cpu
    gc.collect()

    def bench_ort(path: Path, arena: bool = True, runs: int = 80):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.enable_cpu_mem_arena = arena
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        out0 = sess.run(["logits"], {"image": sample_np})[0]
        for _ in range(10):
            _ = sess.run(["logits"], {"image": sample_np})
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = sess.run(["logits"], {"image": sample_np})
            ts.append((time.perf_counter() - t0) * 1000.0)
        return sess, out0, ts

    sess_fp32, ort_out, ort_fp32_times = bench_ort(onnx_fp32_path, arena=True, runs=80)
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Evaluate ONNX FP32 mIoU on 512 test images (batch<=8) to confirm quality preservation
    conf_fp32 = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    seen = 0
    for imgs, masks in test_loader:
        for start in range(0, len(imgs), 8):
            sub_x = imgs[start : start + 8].numpy()
            sub_m = masks[start : start + 8].numpy()
            logits = sess_fp32.run(["logits"], {"image": sub_x})[0]
            preds = logits.argmax(axis=1).ravel()
            trues = sub_m.ravel()
            idx = trues * NUM_CLASSES + preds
            conf_fp32 += np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
            seen += len(sub_x)
            if seen >= 512:
                break
        if seen >= 512:
            break
    del sess_fp32
    gc.collect()

    # Dynamic INT8 benchmark (fewer runs since Conv2d dynamic quantization is slow on CPU)
    sess_int8, _, ort_int8_times = bench_ort(onnx_int8_path, arena=True, runs=15)
    del sess_int8
    gc.collect()

    tp = np.diag(conf_fp32).astype(np.float64)
    fp = conf_fp32.sum(axis=0) - tp
    fn = conf_fp32.sum(axis=1) - tp
    ort_fp32_miou = float((tp / np.maximum(tp + fp + fn, 1.0)).mean())

    fp32_mb = onnx_fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = onnx_int8_path.stat().st_size / (1024 * 1024)

    return {
        "max_abs_diff_pt_vs_onnx_fp32": float(f"{max_abs_diff:.2e}"),
        "onnx_fp32_subset_miou": round(ort_fp32_miou, 4),
        "pytorch_fp32_cpu": {
            "p50_ms": round(float(np.percentile(pt_times, 50)), 2),
            "p95_ms": round(float(np.percentile(pt_times, 95)), 2),
            "fps": round(1000.0 / float(np.mean(pt_times)), 1),
            "size_mb": round(fp32_mb, 1),
        },
        "onnx_fp32_cpu": {
            "p50_ms": round(float(np.percentile(ort_fp32_times, 50)), 2),
            "p95_ms": round(float(np.percentile(ort_fp32_times, 95)), 2),
            "fps": round(1000.0 / float(np.mean(ort_fp32_times)), 1),
            "size_mb": round(fp32_mb, 1),
        },
        "onnx_int8_cpu": {
            "p50_ms": round(float(np.percentile(ort_int8_times, 50)), 2),
            "p95_ms": round(float(np.percentile(ort_int8_times, 95)), 2),
            "fps": round(1000.0 / float(np.mean(ort_int8_times)), 1),
            "size_mb": round(int8_mb, 1),
        },
        "speedup_fp32_vs_pytorch": round(
            float(np.percentile(pt_times, 50)) / float(np.percentile(ort_fp32_times, 50)), 2
        ),
        "speedup_int8_vs_pytorch": round(
            float(np.percentile(pt_times, 50)) / float(np.percentile(ort_int8_times, 50)), 2
        ),
        "size_reduction_pct": round((1.0 - int8_mb / fp32_mb) * 100.0, 1),
    }


def render_results_figure(
    model_cpu: nn.Module,
    test_imgs: np.ndarray,
    test_masks: np.ndarray,
    test_stems: list[str],
    metrics: dict,
    out_path: Path,
):
    """Plot qualitative segmentation predictions (4 real test images) + metric & ONNX FP32 latency bars."""
    fig = plt.figure(figsize=(14.5, 7.6), dpi=150)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 4, height_ratios=[0.78, 1.05], hspace=0.28, wspace=0.34)

    palette = np.array([[46, 204, 113], [30, 41, 59], [245, 158, 11]], dtype=np.uint8)
    pick_indices = [12, 520, 1450, 2600]
    model_cpu.eval()
    for col, idx in enumerate(pick_indices):
        i = idx % len(test_stems)
        stem = test_stems[i]
        img_r = test_imgs[i]
        gt_r = test_masks[i]

        inp = (img_r.astype(np.float32) / 255.0 - MEAN) / STD
        with torch.no_grad():
            pred = model_cpu(torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0)).argmax(dim=1)[0].numpy()

        overlay = (0.62 * img_r + 0.38 * palette[pred]).astype(np.uint8)
        composite = np.concatenate([img_r, palette[gt_r], overlay], axis=1)
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(composite)
        ax.set_title(f"{stem[:18]}\nВход | Маска GT | Прогноз", fontsize=8.5, fontweight="bold")
        ax.axis("off")

    # Bottom left: Quality comparison (equal 8 epochs)
    ax_q = fig.add_subplot(gs[1, :2])
    m_names = ["mIoU\n(3 класса)", "mDice\n(3 класса)", "Boundary\nIoU", "Pet FG\nIoU"]
    b_m = metrics["models"]["unet_resnet18_ce"]
    u_m = metrics["models"]["unet_resnet34_hybrid"]
    b_vals = [b_m["miou_3class"], b_m["mdice_3class"], b_m["class_iou"]["boundary"], b_m["pet_fg_iou"]]
    m_vals = [u_m["miou_3class"], u_m["mdice_3class"], u_m["class_iou"]["boundary"], u_m["pet_fg_iou"]]
    x = np.arange(len(m_names))
    w = 0.35
    b1 = ax_q.bar(x - w / 2, b_vals, w, label="Baseline: U-Net ResNet-18 (CE, 8 эп.)", color="#64748b")
    b2 = ax_q.bar(x + w / 2, m_vals, w, label="U-Net ResNet-34 (CE+Dice + Aug, 8 эп.)", color="#1f4e79")
    ax_q.set_xticks(x)
    ax_q.set_xticklabels(m_names, fontsize=9)
    ax_q.set_ylim(0.50, 1.12)
    ax_q.set_title("Качество на официальном тесте (N = 3 669 изображений)", fontsize=10.5, fontweight="bold")
    ax_q.grid(axis="y", alpha=0.3)
    ax_q.legend(frameon=False, fontsize=8.5, loc="upper left")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax_q.text(b.get_x() + b.get_width() / 2, h + 0.009, f"{h:.4f}", ha="center", va="bottom", fontsize=8)

    # Bottom right: PyTorch FP32 vs ONNX Runtime FP32 CPU Latency (p50 & p95)
    ax_l = fig.add_subplot(gs[1, 2:])
    ob = metrics["onnx_benchmark"]
    l_labels = ["PyTorch FP32 (CPU)", "ONNX Runtime FP32 (CPU)"]
    p50s = [ob["pytorch_fp32_cpu"]["p50_ms"], ob["onnx_fp32_cpu"]["p50_ms"]]
    p95s = [ob["pytorch_fp32_cpu"]["p95_ms"], ob["onnx_fp32_cpu"]["p95_ms"]]
    xl = np.arange(len(l_labels))
    w2 = 0.32
    lb1 = ax_l.bar(xl - w2 / 2, p50s, w2, color="#2563eb", label="Latency p50, мс")
    lb2 = ax_l.bar(xl + w2 / 2, p95s, w2, color="#0ea5e9", alpha=0.85, label="Latency p95, мс")
    ax_l.set_xticks(xl)
    ax_l.set_xticklabels(l_labels, fontsize=9.5)
    ax_l.set_ylabel("CPU Latency (batch = 1, 224×224), мс")
    ax_l.set_ylim(0, max(p95s) * 1.28)
    ax_l.set_title(
        f"Ускорение U-Net ResNet-34 на CPU ({ob['speedup_fp32_vs_pytorch']:.2f}× по p50)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_l.grid(axis="y", alpha=0.3)
    ax_l.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (lb1, lb2):
        for b in bars:
            h = b.get_height()
            ax_l.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f} мс", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pet_dir = resolve_pet_dir()
    print(f"[1/5] Preloading Oxford-IIIT Pet 224x224 arrays from {pet_dir} (device={device}) ...")

    trainval_stems = load_split_names(pet_dir, "trainval.txt")
    test_stems = load_split_names(pet_dir, "test.txt")

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(trainval_stems))
    val_n = int(0.15 * len(trainval_stems))
    val_stems = [trainval_stems[i] for i in perm[:val_n]]
    train_stems = [trainval_stems[i] for i in perm[val_n:]]

    t_load = time.perf_counter()
    train_imgs, train_masks = preload_resized_arrays(pet_dir, train_stems)
    val_imgs, val_masks = preload_resized_arrays(pet_dir, val_stems)
    test_imgs, test_masks = preload_resized_arrays(pet_dir, test_stems)
    print(
        f"      Loaded train={len(train_stems)}, val={len(val_stems)}, test={len(test_stems)} "
        f"in {time.perf_counter() - t_load:.1f}s"
    )

    # Note: class 1 = background -> fill_mask=1 avoids painting foreground pet (class 0) on affine borders!
    tf_aug = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.88, 1.12),
                translate_percent=(-0.06, 0.06),
                rotate=(-15, 15),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=1,
                p=0.5,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        ]
    )

    nw = 0 if os.name == "nt" else 2
    train_base_loader = DataLoader(
        CachedPetSegDataset(train_imgs, train_masks, None), batch_size=32, shuffle=True, num_workers=nw, pin_memory=True
    )
    train_aug_loader = DataLoader(
        CachedPetSegDataset(train_imgs, train_masks, tf_aug), batch_size=32, shuffle=True, num_workers=nw, pin_memory=True
    )
    val_loader = DataLoader(
        CachedPetSegDataset(val_imgs, val_masks, None), batch_size=32, shuffle=False, num_workers=nw, pin_memory=True
    )
    test_loader = DataLoader(
        CachedPetSegDataset(test_imgs, test_masks, None), batch_size=32, shuffle=False, num_workers=nw, pin_memory=True
    )

    # Equal 8 epochs for both models for a strictly fair architectural + loss/augmentation comparison
    EPOCHS = 8

    print(f"[2/5] Training Baseline U-Net (ResNet-18, CE loss, no aug, {EPOCHS} epochs) ...")
    seed_everything(42)
    base_model, base_meta = train_unet(
        encoder_name="resnet18",
        train_loader=train_base_loader,
        val_loader=val_loader,
        device=device,
        criterion=nn.CrossEntropyLoss(),
        epochs=EPOCHS,
        lr=3e-4,
        tag="ResNet18-CE",
    )
    base_test = evaluate_segmentation(base_model, test_loader, device)
    print(f"      Baseline Test: {base_test}")
    del base_model
    torch.cuda.empty_cache()

    print(f"[3/5] Training Main U-Net (ResNet-34, CE+Dice loss, Albumentations fill_mask=1, {EPOCHS} epochs) ...")
    seed_everything(42)
    main_model, main_meta = train_unet(
        encoder_name="resnet34",
        train_loader=train_aug_loader,
        val_loader=val_loader,
        device=device,
        criterion=HybridCEDiceLoss(ce_weight=0.5, dice_weight=0.5),
        epochs=EPOCHS,
        lr=3e-4,
        tag="ResNet34-Hybrid",
    )
    main_test = evaluate_segmentation(main_model, test_loader, device)
    print(f"      Main Test: {main_test}")

    print("[4/5] Exporting to ONNX FP32 + INT8 & benchmarking CPU latency ...")
    onnx_bench = export_and_benchmark_onnx(main_model, test_loader)

    metrics = {
        "dataset": "Oxford-IIIT Pet (7 349 images, 3-class pixel trimap segmentation)",
        "img_size": IMG_SIZE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "splits": {"train": len(train_stems), "val": len(val_stems), "test": len(test_stems)},
        "models": {
            "unet_resnet18_ce": {**base_meta, **base_test},
            "unet_resnet34_hybrid": {**main_meta, **main_test},
        },
        "improvements": {
            "miou_gain_pp": round((main_test["miou_3class"] - base_test["miou_3class"]) * 100.0, 2),
            "mdice_gain_pp": round((main_test["mdice_3class"] - base_test["mdice_3class"]) * 100.0, 2),
            "fg_iou_gain_pp": round((main_test["pet_fg_iou"] - base_test["pet_fg_iou"]) * 100.0, 2),
            "boundary_iou_gain_pp": round(
                (main_test["class_iou"]["boundary"] - base_test["class_iou"]["boundary"]) * 100.0, 2
            ),
        },
        "onnx_benchmark": onnx_bench,
    }

    with open(PROJECT_DIR / "segmentation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("[5/5] Rendering qualitative & quantitative visualization ...")
    render_results_figure(main_model.to("cpu"), test_imgs, test_masks, test_stems, metrics, PROJECT_DIR / "segmentation_results.png")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
