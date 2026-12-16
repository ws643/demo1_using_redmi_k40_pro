import csv
import json
import pathlib
import shutil
import subprocess
import sys
import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJ = pathlib.Path(r"C:\Users\Charl\Desktop\05_Coursework\Sophomore_Fall\Feichu_Tech\nanotrack_v2_cpp_repro")
BRAIN = pathlib.Path(r"C:\Users\Charl\.gemini\antigravity\brain\b3c4ca22-9e74-4003-99fd-326c7ba24898")
SCRATCH = BRAIN / "scratch"
EXE = PROJ / "nanotrack_v2_tracker.exe"
RES = PROJ / "results"
RES.mkdir(parents=True, exist_ok=True)

hand_mp4 = SCRATCH / "live_handheld_720p.mp4"
shutil.copy2(hand_mp4, RES / "sample_handheld_silica_720p.mp4")


def build_real_lux_pan_video(out_avi: pathlib.Path) -> tuple[tuple[int, int, int, int], list[dict]]:
    """Reconstruct clean real LUX soap-box photo (inpainting old HUD) and generate 90-frame 720p gimbal pan/zoom."""
    src_jpg = BRAIN / ".user_uploaded" / "media_1797411704883_22b21a51.jpg"
    raw = cv2.imread(str(src_jpg))
    assert raw is not None
    # Crop below window title/HUD bar (top 72 px)
    scene = raw[72:, :, :].copy()
    # Inpaint old bright green rectangle, cyan dashed lines, and red center dot
    b, g, r = cv2.split(scene)
    green_mask = ((g.astype(np.int16) - r.astype(np.int16) > 85) & (g > 150)).astype(np.uint8) * 255
    cyan_mask = ((b.astype(np.int16) - r.astype(np.int16) > 55) & (g.astype(np.int16) - r.astype(np.int16) > 55)).astype(np.uint8) * 255
    red_dot = ((r > 215) & (g < 45) & (b < 45)).astype(np.uint8) * 255
    # Restrict red_dot mask around old green dot region so rose petals aren't touched
    rd_clean = np.zeros_like(red_dot)
    rd_clean[140:260, 320:430] = red_dot[140:260, 320:430]
    mask = cv2.bitwise_or(cv2.bitwise_or(green_mask, cyan_mask), rd_clean)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    clean_scene = cv2.inpaint(scene, mask, 5, cv2.INPAINT_TELEA)
    clean_scene = cv2.resize(clean_scene, (1440, 810), interpolation=cv2.INTER_CUBIC)

    # True LUX soap box coordinates on 1440x810 clean_scene
    # (On original 1000x528 cropped scene, LUX box is x=325..676, y=132..406 -> scaled to 1440x810: x=468..973, y=202..623)
    gt_full = (468, 202, 505, 421)

    w_out, h_out = 1280, 720
    writer = cv2.VideoWriter(str(out_avi), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w_out, h_out))
    gt = []
    init_roi = None
    for k in range(90):
        # Smooth 2-DOF gimbal panning + slight zoom across 90 frames
        pan_x = int(80 + 75 * np.sin(k * 0.085))
        pan_y = int(45 + 36 * np.cos(k * 0.070))
        crop = clean_scene[pan_y : pan_y + h_out, pan_x : pan_x + w_out].copy()
        bx = gt_full[0] - pan_x
        by = gt_full[1] - pan_y
        bw, bh = gt_full[2], gt_full[3]
        if k == 0:
            init_roi = (bx, by, bw, bh)
        writer.write(crop)
        gt.append({"frame": k, "bbox": (bx, by, bw, bh), "occluded": False})
    writer.release()
    assert init_roi is not None
    return init_roi, gt


def detect_clean_manual_roi(video_path: pathlib.Path, frame_idx: int) -> tuple[int, int, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    f = None
    for _ in range(frame_idx + 1):
        ok, f = cap.read()
        if not ok:
            break
    cap.release()
    assert f is not None
    h, w, _ = f.shape
    return int(w * 0.14), int(h * 0.10), int(w * 0.72), int(h * 0.78)


def build_occlusion_stress_video(out_avi: pathlib.Path) -> tuple[tuple[int, int, int, int], list[dict]]:
    """Build 120-frame 1280x720 deterministic total-occlusion & separated distractor sequence."""
    w, h = 1280, 720
    writer = cv2.VideoWriter(str(out_avi), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
    gt = []
    init_roi = None
    for k in range(120):
        canvas = np.full((h, w, 3), (226, 231, 238), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 480), (w, h), (155, 182, 208), -1)

        bw, bh = 250, 185
        cx = int(360 + 480 * (k / 119.0) + 22 * np.sin(k * 0.10))
        cy = int(340 + 20 * np.cos(k * 0.08))
        bx, by = cx - bw // 2, cy - bh // 2
        if k == 0:
            init_roi = (bx, by, bw, bh)

        occluded = 50 <= k <= 73
        if not occluded:
            # Target two-tone product box
            cv2.rectangle(canvas, (bx, by), (bx + bw // 2, by + bh), (18, 98, 238), -1)
            cv2.rectangle(canvas, (bx + bw // 2, by), (bx + bw, by + bh), (246, 247, 249), -1)
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (42, 52, 68), 2)
            cv2.putText(canvas, "FEICHU 400G", (bx + 32, by + 102), cv2.FONT_HERSHEY_DUPLEX, 0.82, (25, 32, 48), 2)
        else:
            # Large uniform opaque gray occluder completely hiding target
            cv2.rectangle(canvas, (bx - 90, by - 75), (bx + bw + 90, by + bh + 75), (124, 128, 134), -1)

        # Separated distractor box above-right (outside occluder, tests post-occlusion ID retention)
        if 20 <= k <= 100:
            dx = int(980 - (k - 20) * 8)
            dy = 95
            cv2.rectangle(canvas, (dx, dy), (dx + 190, dy + 130), (24, 106, 230), -1)
            cv2.rectangle(canvas, (dx, dy), (dx + 190, dy + 130), (60, 65, 72), 2)

        writer.write(canvas)
        gt.append({"frame": k, "bbox": (bx, by, bw, bh), "occluded": occluded})
    writer.release()
    assert init_roi is not None
    return init_roi, gt


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


def run_cpp_case(tag: str, video: pathlib.Path, roi: tuple[int, int, int, int], backend: str, start_frame: int = 0, score_thresh: float = 0.52) -> dict:
    case_dir = RES / tag
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    roi_str = f"{roi[0]},{roi[1]},{roi[2]},{roi[3]}"
    out_avi = case_dir / f"{tag}.avi"
    out_csv = case_dir / f"{tag}.csv"
    out_json = case_dir / f"{tag}.json"
    kf_dir = case_dir / "keyframes"

    cmd = [
        str(EXE),
        "--video",
        str(video),
        "--start-frame",
        str(start_frame),
        "--roi",
        roi_str,
        "--backend",
        backend,
        "--score-thresh",
        f"{score_thresh:.2f}",
        "--headless",
        "--save-video",
        str(out_avi),
        "--save-keyframes",
        str(kf_dir),
        "--save-csv",
        str(out_csv),
        "--save-json",
        str(out_json),
    ]
    proc = subprocess.run(cmd, cwd=str(PROJ), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=40)
    if proc.returncode != 0:
        raise RuntimeError(f"C++ binary failed on {tag}:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}")
    print(proc.stdout.strip())
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    summary["tag"] = tag
    summary["csv_path"] = str(out_csv)
    summary["video_path"] = str(out_avi)
    summary["keyframes_dir"] = str(kf_dir)
    return summary


lux_avi = RES / "sample_lux_720p.avi"
lux_roi, lux_gt = build_real_lux_pan_video(lux_avi)
hand_roi = detect_clean_manual_roi(hand_mp4, 5)
occ_avi = RES / "occlusion_stress_720p.avi"
occ_roi, occ_gt = build_occlusion_stress_video(occ_avi)

runs = {}
for b in ("opencv", "explicit", "vittrack"):
    runs[f"lux_{b}"] = run_cpp_case(f"lux_{b}", lux_avi, lux_roi, b, start_frame=0)
    lux_rows = list(csv.DictReader(open(runs[f"lux_{b}"]["csv_path"], encoding="utf-8")))
    runs[f"lux_{b}"]["mean_iou"] = round(
        float(np.mean([box_iou((int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])), g["bbox"]) for r, g in zip(lux_rows, lux_gt)])),
        4,
    )

    runs[f"handheld_{b}"] = run_cpp_case(f"handheld_{b}", hand_mp4, hand_roi, b, start_frame=5)

    runs[f"occlusion_{b}"] = run_cpp_case(f"occlusion_{b}", occ_avi, occ_roi, b, start_frame=0, score_thresh=0.52)
    rows = list(csv.DictReader(open(runs[f"occlusion_{b}"]["csv_path"], encoding="utf-8")))
    vis_ious, post_ious, occ_scores = [], [], []
    occ_fp = 0
    occ_total = 0
    for r, g in zip(rows, occ_gt):
        pbox = (int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]))
        vis_flag = int(r["visible"]) == 1
        sc = float(r["score"])
        if g["occluded"]:
            occ_total += 1
            occ_scores.append(sc)
            if vis_flag:
                occ_fp += 1
        else:
            iou_v = box_iou(pbox, g["bbox"])
            vis_ious.append(iou_v)
            if g["frame"] >= 76:
                post_ious.append(iou_v)
    runs[f"occlusion_{b}"]["visible_mean_iou"] = round(float(np.mean(vis_ious)), 4)
    runs[f"occlusion_{b}"]["post_occlusion_recovery_iou"] = round(float(np.mean(post_ious)), 4)
    runs[f"occlusion_{b}"]["occlusion_mean_score"] = round(float(np.mean(occ_scores)), 4)
    runs[f"occlusion_{b}"]["occlusion_false_positive_rate"] = round(occ_fp / max(1, occ_total), 4)


def grab_video_frame(avi_path: str, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(avi_path)
    f = None
    for _ in range(idx + 1):
        ok, cur = cap.read()
        if not ok:
            break
        f = cur
    cap.release()
    assert f is not None
    return cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA)


tiles = [
    grab_video_frame(runs["lux_opencv"]["video_path"], 48),
    grab_video_frame(runs["handheld_opencv"]["video_path"], 62),
    grab_video_frame(runs["occlusion_opencv"]["video_path"], 60),
    grab_video_frame(runs["lux_explicit"]["video_path"], 48),
    grab_video_frame(runs["handheld_explicit"]["video_path"], 62),
    grab_video_frame(runs["occlusion_vittrack"]["video_path"], 60),
]
grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
proof_path = RES / "cpp_nanotrack_v2_repro_proof.jpg"
cv2.imwrite(str(proof_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
print("SAVED_PROOF_GRID=", proof_path)

report_path = RES / "cpp_benchmark_report.json"
report_path.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
print("SAVED_REPORT=", report_path)
