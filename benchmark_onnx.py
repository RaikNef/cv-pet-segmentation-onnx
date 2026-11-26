#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone clean-process CPU inference latency benchmark for U-Net ResNet-34
(PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime Dynamic INT8, batch=1, 224x224, 4 threads).
Updates segmentation_metrics.json and re-renders segmentation_results.png.
"""

import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from train import (
    ARTIFACTS_DIR,
    IMG_SIZE,
    MEAN,
    NUM_CLASSES,
    PROJECT_DIR,
    STD,
    TimmUNet,
    load_split_names,
    render_results_figure,
    resolve_pet_dir,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    metrics_path = PROJECT_DIR / "segmentation_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    onnx_fp32_path = ARTIFACTS_DIR / "unet_resnet34_fp32.onnx"
    onnx_int8_path = ARTIFACTS_DIR / "unet_resnet34_int8.onnx"
    pt_path = ARTIFACTS_DIR / "unet_resnet34.pt"

    pet_dir = resolve_pet_dir()
    test_stems = load_split_names(pet_dir, "test.txt")

    # Load 1 sample image for latency benchmark + 4 images for qualitative rendering
    pick_indices = [12, 520, 1450, 2600]
    sample_imgs = np.zeros((len(test_stems), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    sample_masks = np.zeros((len(test_stems), IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    for idx in sorted(set([0] + pick_indices)):
        i = idx % len(test_stems)
        stem = test_stems[i]
        im = cv2.cvtColor(cv2.imread(str(pet_dir / "images" / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        mk = cv2.imread(str(pet_dir / "annotations" / "trimaps" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        mk = cv2.resize(mk, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        sample_imgs[i] = im
        sample_masks[i] = np.clip(mk.astype(np.int16) - 1, 0, 2).astype(np.uint8)

    inp_f = ((sample_imgs[0].astype(np.float32) / 255.0) - MEAN) / STD
    sample_np = inp_f.transpose(2, 0, 1)[None, :, :, :].astype(np.float32)
    sample_pt = torch.from_numpy(sample_np)

    # 1. PyTorch FP32 CPU (clean process, 4 threads)
    torch.set_num_threads(4)
    model = TimmUNet(encoder_name="resnet34", num_classes=NUM_CLASSES, pretrained=False).eval()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    with torch.no_grad():
        pt_out = model(sample_pt).numpy()
        for _ in range(15):
            _ = model(sample_pt)
        pt_times = []
        for _ in range(80):
            t0 = time.perf_counter()
            _ = model(sample_pt)
            pt_times.append((time.perf_counter() - t0) * 1000.0)

    # Render figure before freeing model (will update after benchmark)
    def bench_ort(path: Path, runs: int = 80):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.enable_cpu_mem_arena = True
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        out0 = sess.run(["logits"], {"image": sample_np})[0]
        for _ in range(15):
            _ = sess.run(["logits"], {"image": sample_np})
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = sess.run(["logits"], {"image": sample_np})
            ts.append((time.perf_counter() - t0) * 1000.0)
        del sess
        gc.collect()
        return out0, ts

    ort_out, ort_fp32_times = bench_ort(onnx_fp32_path, runs=80)
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    _, ort_int8_times = bench_ort(onnx_int8_path, runs=10)

    fp32_mb = onnx_fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = onnx_int8_path.stat().st_size / (1024 * 1024)

    prev_subset_miou = metrics["onnx_benchmark"]["onnx_fp32_subset_miou"]
    metrics["onnx_benchmark"] = {
        "max_abs_diff_pt_vs_onnx_fp32": float(f"{max_abs_diff:.2e}"),
        "onnx_fp32_subset_miou": prev_subset_miou,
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

    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    render_results_figure(model, sample_imgs, sample_masks, test_stems, metrics, PROJECT_DIR / "segmentation_results.png")
    print(json.dumps(metrics["onnx_benchmark"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
