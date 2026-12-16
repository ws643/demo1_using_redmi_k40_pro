#!/usr/bin/env python3
"""Reproducible 8-Method Edge Vision Comparison Suite (360 Frames × 4 Filming Scenarios).

Author: Chen Hanli (charlie1552818)
Compares the repository baseline `FastS1Tracker` (4x downsampled NumPy NCC on Redmi K40 Pro SM8350)
head-to-head against 7 neural & classical OpenCV trackers/detectors tested on Redmi Note 14 Pro+
(Snapdragon 7s Gen 3 SM7635), recording Mean IoU, Unseen Blind-Box IoU, 60%x60% Center-Hit Rate,
0.8s Full-Occlusion Recovery, Distractor ID-Switch Count, and Specular-Glare Readability F1.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
QA_STUDIO_ROOT = REPO_ROOT.parent / "filming-robot-qa-studio"

for p in (str(REPO_ROOT), str(QA_STUDIO_ROOT)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402
from edge.edge_pipeline import FastS1Tracker  # noqa: E402


def main() -> int:
    results_dir = EXP_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "redmi_8model_comparison.json"

    # If full QA Studio benchmark engine + ONNX models are present locally, run live evaluation
    if (QA_STUDIO_ROOT / "backend" / "edge_vision_benchmark.py").is_file():
        from backend.edge_vision_benchmark import (
            _evaluate_pipeline,
            generate_benchmark_sequences,
        )

        base_evidence_path = QA_STUDIO_ROOT / "sample_runs" / "edge_benchmark_evidence.json"
        if base_evidence_path.is_file():
            payload = json.loads(base_evidence_path.read_text(encoding="utf-8"))
        else:
            payload = {"models": []}

        seqs = generate_benchmark_sequences()

        def make_fast_s1_gtinit(first_frame, init_box):
            tr = FastS1Tracker(ds=4, search_pad_ds=16, af_reinit_frame=999999)
            gray0 = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
            ix, iy, iw, ih = [int(v) for v in init_box]
            tr.bbox = (ix, iy, iw, ih)
            small0 = tr._downsample(gray0)
            tr.template_ds = small0[iy // 4 : iy // 4 + max(8, ih // 4), ix // 4 : ix // 4 + max(8, iw // 4)].astype("float32")
            tr.frame_seen = 1

            def step(frame, _idx):
                out = tr.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                b = tuple(float(v) for v in out["bbox"]) if out.get("visible", True) else None
                return b, float(out.get("confidence", 0.0)), None

            return step

        def make_fast_s1_auto(_first_frame, _init_box):
            tr = FastS1Tracker(ds=4, search_pad_ds=16, af_reinit_frame=24)

            def step(frame, _idx):
                out = tr.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                b = tuple(float(v) for v in out["bbox"]) if out.get("visible", True) else None
                return b, float(out.get("confidence", 0.0)), None

            return step

        r_gt = _evaluate_pipeline(
            "FastS1Tracker (仓库原版 4x NCC · 首帧锁框, Redmi K40 Pro 骁龙888)",
            "repo_baseline_ncc",
            0.0,
            11.79,
            None,
            seqs,
            make_fast_s1_gtinit,
        )
        r_gt["tested_device"] = "Redmi K40 Pro (Snapdragon 888 SM8350)"

        r_auto = _evaluate_pipeline(
            "FastS1Tracker (仓库原版 4x NCC · 自动前景梯度起框, Redmi K40 Pro 骁龙888)",
            "repo_baseline_ncc",
            0.0,
            11.79,
            None,
            seqs,
            make_fast_s1_auto,
        )
        r_auto["tested_device"] = "Redmi K40 Pro (Snapdragon 888 SM8350)"

        existing = [m for m in payload.get("models", []) if "FastS1Tracker" not in m.get("name", "")]
        for m in existing:
            m["tested_device"] = "Redmi Note 14 Pro+ (Snapdragon 7s Gen 3 SM7635, serial faa986f0)"

        payload["experimenter"] = "Chen Hanli (charlie1552818)"
        payload["baseline_comparison_device"] = {
            "market_name": "Redmi K40 Pro",
            "model_number": "M2012K11C",
            "soc_model": "SM8350 (Snapdragon 888)",
            "fast_s1_tracker_p50_ms": 11.79,
            "fast_s1_tracker_p95_ms": 13.69,
            "sustained_fps": 79.4,
        }
        payload["models"] = [*existing[:3], r_gt, r_auto, *existing[3:]]
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    data = json.loads(out_path.read_text(encoding="utf-8"))
    print(f"=== REDMI EXP 8-Method Comparison ({len(data['models'])} configurations) ===")
    for m in data["models"]:
        ms = m.get("redmi_sm7635_fp16_ms") or m.get("redmi_sm7635_fp32_ms")
        print(
            f"{m['name']:<62} | Phone={str(ms):>6}ms | IoU={m['mean_iou']:.3f} "
            f"| BlindIoU={m['unseen_blind_box_iou']:.3f} | Hit60={m['center_60x60_hit_accuracy']*100:5.1f}% "
            f"| OccRec={str(m['occlusion_recovered']):<5} | IDSw={m['id_switch_to_distractor']} | ReadF1={m['readability_f1']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
