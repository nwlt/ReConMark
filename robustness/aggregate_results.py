#!/usr/bin/env python3
"""Aggregate watermark extraction accuracy across disturbances."""

import os
import json
import numpy as np

ROBUSTNESS_DIR = "./models/reconmark_experiment/HunyuanVideo-I2V/robustness"
WATERMARKED_DIR = "./outputs"

def load_baseline_bit_acc():
    """Load the mean accuracy for videos without added disturbances."""
    for fname in os.listdir(WATERMARKED_DIR):
        if "bit_accuracy" in fname and fname.endswith(".npz"):
            data = dict(np.load(os.path.join(WATERMARKED_DIR, fname)))
            values = list(data.values())
            return np.mean(values)
    return 1.0

def load_disturbance_results(disturbance_dir):
    """Return mean, standard deviation, and count for valid results."""
    path = os.path.join(disturbance_dir, "extraction_results.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    values = [r["bit_acc"] for r in data if r.get("bit_acc") is not None]
    if not values:
        return None
    return np.mean(values), np.std(values), len(values)

def main():
    """Print and save spatial and temporal robustness summaries."""
    baseline = load_baseline_bit_acc()

    print("=" * 70)
    print(f"Model: HunyuanVideo I2V | Watermark: ReConMark 512-bit")
    print(f"Baseline (w/o disturbance): {baseline:.4f}")
    print("=" * 70)

    spatial_modes = ["gnoise", "cmprs", "blur"]
    spatial_dir = os.path.join(ROBUSTNESS_DIR, "spatial")

    print("-" * 50)
    header = f"{'Method':<20s} {'w/o':>8s}"
    for m in spatial_modes:
        header += f" {m:>8s}"
    print(header)
    print("-" * 50)

    row = f"{'ReConMark':<20s} {baseline:>8.4f}"
    for m in spatial_modes:
        result = load_disturbance_results(os.path.join(spatial_dir, m))
        if result is not None:
            mean, std, n = result
            row += f" {mean:>8.4f}"
        else:
            row += f" {'N/A':>8s}"
    print(row)
    print("-" * 50)

    print("  Args: G.noise σ=0.05 [0,1] | Cmprs CRF=35 libx264 | Blur k=5 σ=1.5")

    temporal_modes = ["drop", "insert", "clip"]
    temporal_dir = os.path.join(ROBUSTNESS_DIR, "temporal")

    print("-" * 50)
    header = f"{'Method':<20s} {'w/o':>8s}"
    for m in temporal_modes:
        header += f" {m:>8s}"
    print(header)
    print("-" * 50)

    row = f"{'ReConMark':<20s} {baseline:>8.4f}"
    for m in temporal_modes:
        result = load_disturbance_results(os.path.join(temporal_dir, m))
        if result is not None:
            mean, std, n = result
            row += f" {mean:>8.4f}"
        else:
            row += f" {'N/A':>8s}"
    print(row)
    print("-" * 50)

    report = (
        f"==================================================\n"
        f"Model: HunyuanVideo I2V | Watermark: ReConMark 512-bit\n"
        f"Baseline (w/o): {baseline:.4f}\n\n"
    )
    report += f"{'Method':<20s} {'w/o':>8s} {'gnoise':>8s} {'cmprs':>8s} {'blur':>8s}\n"
    report += f"{'ReConMark':<20s} {baseline:>8.4f}"
    for m in spatial_modes:
        r = load_disturbance_results(os.path.join(spatial_dir, m))
        report += f" {r[0]:>8.4f}" if r else "      N/A"
    report += f"\nParameters: G.noise σ=0.05 | Cmprs CRF=35 libx264 | Blur k=5 σ=1.5\n\n"

    report += f"{'Method':<20s} {'w/o':>8s} {'drop':>8s} {'insert':>8s} {'clip':>8s}\n"
    report += f"{'ReConMark':<20s} {baseline:>8.4f}"
    for m in temporal_modes:
        r = load_disturbance_results(os.path.join(temporal_dir, m))
        report += f" {r[0]:>8.4f}" if r else "      N/A"
    report += f"\nParameters: Drop 5×6f out=35f | Insert 5×6 noise out=95f | Clip keep 34+1f out=35f\n"

    report_path = os.path.join(ROBUSTNESS_DIR, "robustness_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

if __name__ == "__main__":
    main()
