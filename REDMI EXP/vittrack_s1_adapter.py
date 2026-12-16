#!/usr/bin/env python3
"""Drop-in VitTrack + Anti-Glare Readability Adapter for `edge/edge_pipeline.py`.

Author: Chen Hanli (charlie1552818)
Matches `FastS1Tracker.update()`'s exact output dictionary schema while upgrading:
1. 3D viewpoint rotation & unseen W4 blind-box robustness via OpenCV 5.x `TrackerVit` (0.68 MB ONNX);
2. Specular glare & motion-blur false-positive rejection via inner-ROI highlight saturation + stroke density;
3. Closed-loop proportional gimbal/arm servo delta `(yaw_delta_deg, pitch_delta_deg)` for ESP32 UDP/Serial;
4. Automatic zero-crash fallback to `FastS1Tracker` (4x NumPy NCC) when running in pure-NumPy Termux without cv2.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edge.edge_pipeline import FastS1Tracker, detect_initial_roi, laplacian_variance  # noqa: E402

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False


class VitTrackS1Tracker:
    """Drop-in replacement for `FastS1Tracker` supporting BGR or grayscale frames."""

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        kp_yaw_deg: float = -28.0,
        kp_pitch_deg: float = -18.0,
    ) -> None:
        self.kp_yaw_deg = kp_yaw_deg
        self.kp_pitch_deg = kp_pitch_deg
        self._fallback = FastS1Tracker()
        self._vit: Any = None
        self._initialized = False
        self._last_good_box: Optional[Tuple[int, int, int, int]] = None
        self.backend_name = "FastS1Tracker-NumPy-Fallback"

        candidates = [
            onnx_path or "",
            os.environ.get("FILMING_VITTRACK_ONNX", ""),
            str(Path(__file__).resolve().parent / "models" / "vittrack_fp32.onnx"),
            str(REPO_ROOT.parent / "filming-robot-qa-studio" / "models_cache" / "vittrack_fp32.onnx"),
        ]
        resolved = next((p for p in candidates if p and os.path.isfile(p)), "")
        if HAS_CV2 and hasattr(cv2, "TrackerVit_create") and resolved:
            params = cv2.TrackerVit_Params()
            params.net = resolved
            self._vit = cv2.TrackerVit_create(params)
            self.backend_name = f"VitTrack-ONNX ({os.path.basename(resolved)})"

    def init_target(self, frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None) -> Tuple[int, int, int, int]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if (HAS_CV2 and frame.ndim == 3) else frame
        box = roi or detect_initial_roi(gray)
        if self._vit is not None:
            bgr = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            self._vit.init(bgr, tuple(int(v) for v in box))
            self._initialized = True
        self._last_good_box = tuple(int(v) for v in box)  # type: ignore[assignment]
        return self._last_good_box  # type: ignore[return-value]

    def update(self, frame: np.ndarray, init_roi: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """Return a dict 100% compatible with `edge/edge_pipeline.py` FastS1Tracker.update()."""
        if self._vit is None or not HAS_CV2:
            gray = frame if frame.ndim == 2 else frame[:, :, 0]
            out = self._fallback.update(gray)
            cx, cy = out["center_norm"]
            out["backend"] = self.backend_name
            out["glare_ratio"] = 0.0
            out["readable"] = bool(out["visible"] and out["in_center_60"] and out["laplacian_var"] >= 45.0)
            out["servo_delta_deg"] = {
                "yaw_delta": round(self.kp_yaw_deg * (cx - 0.5), 3),
                "pitch_delta": round(self.kp_pitch_deg * (cy - 0.5), 3),
            }
            return out

        bgr = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        if not self._initialized or init_roi is not None:
            self.init_target(bgr, roi=init_roi)

        ok, raw_box = self._vit.update(bgr)
        conf = float(self._vit.getTrackingScore()) if hasattr(self._vit, "getTrackingScore") else (0.85 if ok else 0.0)
        visible = bool(ok and conf >= 0.42)

        if visible:
            x = max(0, min(w - 8, int(raw_box[0])))
            y = max(0, min(h - 8, int(raw_box[1])))
            bw = max(8, min(w - x, int(raw_box[2])))
            bh = max(8, min(h - y, int(raw_box[3])))
            self._last_good_box = (x, y, bw, bh)
        else:
            x, y, bw, bh = self._last_good_box or (w // 3, h // 3, w // 3, h // 3)

        roi_gray = gray[y : y + bh, x : x + bw]
        sharp = laplacian_variance(roi_gray)

        # Inner-ROI anti-glare saturation & stroke density check
        ih, iw = roi_gray.shape[:2]
        inner = roi_gray[max(1, ih // 6) : max(2, ih - ih // 6), max(1, iw // 6) : max(2, iw - iw // 6)]
        glare_ratio = float((inner > 246).mean()) if inner.size > 0 else 1.0
        edges = cv2.Canny(inner, 60, 160) if inner.size > 16 else np.zeros_like(inner)
        stroke_density = float((edges > 0).mean()) if edges.size > 0 else 0.0

        cx_norm = (x + bw * 0.5) / max(1, w)
        cy_norm = (y + bh * 0.5) / max(1, h)
        in_center_60 = bool(visible and (0.20 <= cx_norm <= 0.80) and (0.20 <= cy_norm <= 0.80))
        readable = bool(in_center_60 and sharp >= 45.0 and glare_ratio < 0.45 and stroke_density >= 0.015)

        err_x = cx_norm - 0.50
        err_y = cy_norm - 0.50
        yaw_delta = round(self.kp_yaw_deg * err_x, 3) if (visible and abs(err_x) > 0.04) else 0.0
        pitch_delta = round(self.kp_pitch_deg * err_y, 3) if (visible and abs(err_y) > 0.04) else 0.0

        return {
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "center_norm": [round(float(cx_norm), 4), round(float(cy_norm), 4)],
            "in_center_60": in_center_60,
            "confidence": round(conf, 4),
            "visible": visible,
            "laplacian_var": round(sharp, 2),
            "glare_ratio": round(glare_ratio, 4),
            "stroke_density": round(stroke_density, 4),
            "readable": readable,
            "backend": self.backend_name,
            "servo_delta_deg": {"yaw_delta": yaw_delta, "pitch_delta": pitch_delta},
        }


if __name__ == "__main__":
    sample = np.full((360, 640, 3), 232, dtype=np.uint8)
    if HAS_CV2:
        cv2.rectangle(sample, (240, 120), (400, 240), (68, 96, 168), -1)
        cv2.rectangle(sample, (254, 136), (386, 170), (250, 246, 238), -1)
        cv2.putText(sample, "FEICHU-309", (260, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2)
    tracker = VitTrackS1Tracker()
    res = tracker.update(sample, init_roi=(240, 120, 160, 120))
    print("VitTrackS1Tracker smoke test OK:", res)
