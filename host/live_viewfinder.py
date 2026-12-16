#!/usr/bin/env python3
"""
Interactive live viewfinder for Redmi K40 Pro (camera-id=0, 1280x720 H.264 via scrcpy-server raw_stream).

Behavior requested by user:
  - PREVIEW mode (before recording): displays real-time GREEN tracking box, red center dot,
    60% safe-zone guide, and live ROI Laplacian sharpness + dx/dy offset.
    Supports pressing 'R' to auto re-lock or mouse click-drag to manually select target.
  - RECORDING mode (press SPACE to start): GREEN box & all overlays IMMEDIATELY DISAPPEAR
    from the preview window while clean, unmodified H.264 frames are written to MP4.
  - Press SPACE again to stop recording (green box returns).
  - Supports single-face mode or automatic front -> side sequence mode, plus optional
    automatic Snapdragon 888 on-device produce + 10-check QA right after closing.
"""

from __future__ import annotations

import argparse
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"


def find_scrcpy_assets() -> Tuple[str, Path, str]:
    """Return (adb_exe, scrcpy_server_path, scrcpy_version)."""
    import shutil

    adb_exe = shutil.which("adb") or ""
    scrcpy_exe = shutil.which("scrcpy") or ""
    server_path: Optional[Path] = None
    version = "5.0.1"

    # 1. Check next to scrcpy in PATH (covers manual zip installs & macOS/Linux)
    if scrcpy_exe:
        sdir = Path(scrcpy_exe).resolve().parent
        cand = sdir / "scrcpy-server"
        if cand.exists():
            server_path = cand
        if not adb_exe and (sdir / "adb.exe").exists():
            adb_exe = str(sdir / "adb.exe")

    # 2. Check Windows WinGet Packages & Android SDK / scrcpy local directories
    if not adb_exe or not server_path:
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        sdk_adb = local_app / "Android" / "platform-tools" / "adb.exe"
        if not adb_exe and sdk_adb.exists():
            adb_exe = str(sdk_adb)
        for search_root in [
            local_app / "Microsoft" / "WinGet" / "Packages",
            local_app / "Android" / "scrcpy",
        ]:
            if not search_root.exists():
                continue
            for p in search_root.rglob("adb.exe"):
                if not adb_exe:
                    adb_exe = str(p)
                    break
            for p in search_root.rglob("scrcpy-server"):
                if not server_path:
                    server_path = p
                    break

    # Detect actual scrcpy version dynamically so server version always matches
    if scrcpy_exe or server_path:
        exe = scrcpy_exe or str(server_path.parent / "scrcpy.exe")
        if Path(exe).exists():
            r = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False)
            first_line = (r.stdout or "").splitlines()[0] if r.stdout else ""
            parts = first_line.split()
            if len(parts) >= 2 and parts[0].lower() == "scrcpy":
                version = parts[1].strip()

    if not adb_exe or not server_path:
        raise FileNotFoundError(
            "Could not find adb and scrcpy-server. Install scrcpy via 'winget install Genymobile.scrcpy' or add scrcpy folder to PATH."
        )
    return adb_exe, server_path, version


def detect_serial(adb: str, preferred: str = "") -> str:
    if preferred:
        return preferred
    r = subprocess.run([adb, "devices"], capture_output=True, text=True, check=True)
    for line in r.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    raise RuntimeError("No authorized Android device connected via adb.")


def detect_foreground_roi(gray: np.ndarray) -> Tuple[int, int, int, int]:
    h, w = gray.shape
    cx0, cy0 = int(w * 0.25), int(h * 0.20)
    cx1, cy1 = int(w * 0.90), int(h * 0.96)
    crop = gray[cy0:cy1, cx0:cx1].astype(np.float32)

    gx = np.abs(crop[:, 1:] - crop[:, :-1])
    gy = np.abs(crop[1:, :] - crop[:-1, :])
    grad = gx[:-1, :] + gy[:, :-1]
    gh, gw = grad.shape
    yy, xx = np.mgrid[0:gh, 0:gw]
    gx_norm = (xx + cx0) / float(w)
    gy_norm = (yy + cy0) / float(h)
    center_weight = np.exp(-(((gx_norm - 0.55) / 0.28) ** 2 + ((gy_norm - 0.58) / 0.30) ** 2))
    weighted = grad * center_weight

    win_w, win_h = int(w * 0.34), int(h * 0.44)
    if float(np.mean(weighted)) < 1.5 and float(np.std(weighted)) < 1.5:
        return (w - win_w) // 2, (h - win_h) // 2, win_w, win_h

    best_e = -1.0
    best_x, best_y = (w - win_w) // 2, (h - win_h) // 2
    for y in range(cy0, max(cy0 + 1, cy1 - win_h + 1), 16):
        for x in range(cx0, max(cx0 + 1, cx1 - win_w + 1), 16):
            patch = weighted[y - cy0 : y - cy0 + win_h, x - cx0 : x - cx0 + win_w]
            if patch.size == 0:
                continue
            e = float(np.mean(patch))
            if e > best_e:
                best_e = e
                best_x, best_y = x, y
    return best_x, best_y, win_w, win_h


sys.path.insert(0, str(PROJECT_ROOT))
from edge.edge_pipeline import FastS1Tracker, default_vittrack_model_path, propose_tight_product_box_bgr
from host.external_api import ExternalBridgeServer


class LiveBoxTracker:
    """
    Asynchronous Zero-Lag S1 Tracker (VitTrack ONNX 698 KB primary + CIE-Lab Full-Box Tight Init).

    Runs inference in a dedicated background thread consuming ONLY the newest camera frame
    (ring-buffer size = 1, stale frames dropped in O(1)), so the `cv2.imshow` UI loop never
    stalls or accumulates buffer latency when moving the product box.
    """

    def __init__(self) -> None:
        self._core = FastS1Tracker(model_path=default_vittrack_model_path(), work_max_w=640)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_seq: int = 0
        self._consumed_seq: int = 0
        self.dropped_stale_frames: int = 0
        self.s2_source: str = "local_lab_tight_init"
        self.s2_readable: Optional[bool] = None
        self._latest_info: dict = {
            "bbox": (420, 200, 440, 320),
            "dx": 0.0,
            "dy": 0.0,
            "in_center": False,
            "sharpness": 0.0,
            "conf": 0.0,
            "visible": False,
            "backend": self._core.backend_name,
            "s2_source": self.s2_source,
            "s2_readable": None,
            "infer_ms": 0.0,
        }
        self._stop = False
        self._worker = threading.Thread(target=self._loop, name="AsyncVitTrackWorker", daemon=True)
        self._worker.start()

    def reset(
        self,
        custom_bbox: Optional[Tuple[int, int, int, int]] = None,
        s2_source: str = "manual_or_relock",
        s2_readable: Optional[bool] = None,
    ) -> None:
        with self._cond:
            self._core.reset(custom_bbox)
            self.s2_source = s2_source
            if s2_readable is not None:
                self.s2_readable = s2_readable

    def submit_and_peek(self, bgr: np.ndarray, seq: int) -> dict:
        """Non-blocking O(1) frame handoff: returns latest tracked box immediately without waiting."""
        with self._cond:
            if self._pending_seq > self._consumed_seq:
                self.dropped_stale_frames += 1
            self._pending_frame = bgr
            self._pending_seq = seq
            self._cond.notify()
            return dict(self._latest_info)

    def update(self, bgr: np.ndarray) -> dict:
        """Synchronous single-frame call (used by `--smoke-test` or offline evaluation)."""
        t0 = time.perf_counter()
        res = self._core.update(bgr)
        dt = (time.perf_counter() - t0) * 1000.0
        bx, by, bw, bh = res["bbox"]
        info = {
            "bbox": (bx, by, bw, bh),
            "dx": float(res["dx"]),
            "dy": float(res["dy"]),
            "in_center": bool(res["in_center_60"]),
            "sharpness": float(res["laplacian_var"]),
            "conf": float(res["confidence"]),
            "visible": bool(res["visible"]),
            "backend": res.get("backend", self._core.backend_name),
            "s2_source": self.s2_source,
            "s2_readable": self.s2_readable,
            "infer_ms": round(dt, 2),
        }
        with self._lock:
            self._latest_info = info
        return info

    def _loop(self) -> None:
        while not self._stop:
            with self._cond:
                if self._pending_seq <= self._consumed_seq and not self._stop:
                    self._cond.wait(timeout=0.1)
                if self._stop or self._pending_frame is None or self._pending_seq <= self._consumed_seq:
                    continue
                frm = self._pending_frame
                self._consumed_seq = self._pending_seq
            self.update(frm)

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=1.0)


def draw_dashed_rect(img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color, thickness: int = 1, dash: int = 14) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def draw_preview_overlay(frame: np.ndarray, info: dict, next_label: str, drag_rect: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Central 60%x60% safe zone (dashed cyan)
    draw_dashed_rect(vis, (int(w * 0.20), int(h * 0.20)), (int(w * 0.80), int(h * 0.80)), (255, 220, 0), 1, 14)

    # Green tracking box
    x, y, bw, bh = drag_rect if drag_rect is not None else info["bbox"]
    box_color = (0, 255, 0) if info["sharpness"] >= 20.0 else (0, 215, 255)
    cv2.rectangle(vis, (x, y), (x + bw, y + bh), box_color, 3)

    # Corner accents + red target center dot
    cx, cy = x + bw // 2, y + bh // 2
    cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)
    cv2.circle(vis, (cx, cy), 12, (0, 255, 0), 2)

    # Top translucent HUD bar
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)

    sharp = info["sharpness"]
    sharp_tag = "CLEAR" if sharp >= 20.0 else "LOW"
    ctr_tag = "OK" if info["in_center"] else "OFF"
    btag = "VitTrack" if info.get("backend") == "vittrack_onnx" else "NCC"
    status = (
        f"PREVIEW [{next_label}] [{btag} {info.get('conf', 0.0):.2f} {info.get('infer_ms', 0.0):.0f}ms]  "
        f"Sharp:{sharp:5.1f}({sharp_tag})  "
        f"Center:{ctr_tag} (dx={info['dx']:+.2f}, dy={info['dy']:+.2f})  |  "
        f"SPACE:Record  R:Relock  Drag:Box  Q:Quit"
    )
    cv2.putText(vis, status, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 255, 240), 2, cv2.LINE_AA)
    return vis


class CleanMp4Recorder:
    """Encodes clean BGR frames into standard H.264 yuv420p MP4 using PyAV."""

    def __init__(self, out_path: Path, width: int, height: int, fps: int = 30) -> None:
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(out_path), mode="w")
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.codec_context.width = width
        self.stream.codec_context.height = height
        self.stream.codec_context.pix_fmt = "yuv420p"
        self.stream.codec_context.options = {"preset": "ultrafast", "crf": "20"}
        self.start_ts = time.perf_counter()
        self.frame_count = 0
        self.closed = False

    def write(self, bgr: np.ndarray) -> None:
        if self.closed:
            return
        vf = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        for packet in self.stream.encode(vf):
            self.container.mux(packet)
        self.frame_count += 1

    def close(self) -> float:
        if self.closed:
            return 0.0
        self.closed = True
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        return time.perf_counter() - self.start_ts


class PhoneCameraStream:
    """Starts scrcpy-server in camera raw_stream mode and decodes live H.264 over USB TCP."""

    def __init__(self, adb: str, server_path: Path, version: str, serial: str, camera_id: int = 0, size: str = "1280x720", port: int = 27183) -> None:
        self.adb = adb
        self.server_path = server_path
        self.version = version
        self.serial = serial
        self.camera_id = camera_id
        self.size = size
        self.port = port

        self.proc: Optional[subprocess.Popen] = None
        self.sock: Optional[socket.socket] = None
        self.stop_event = threading.Event()
        self.frame_lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_seq = 0
        self.record_queue: Optional[queue.Queue] = None
        self.error: Optional[str] = None
        self.thread: Optional[threading.Thread] = None

    def start(self) -> None:
        subprocess.run(
            [self.adb, "-s", self.serial, "push", str(self.server_path), "/data/local/tmp/scrcpy-server.jar"],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [self.adb, "-s", self.serial, "forward", f"tcp:{self.port}", "localabstract:scrcpy"],
            check=True,
            capture_output=True,
        )
        server_cmd = (
            f"CLASSPATH=/data/local/tmp/scrcpy-server.jar app_process / com.genymobile.scrcpy.Server "
            f"{self.version} tunnel_forward=true video_source=camera camera_id={self.camera_id} "
            f"camera_size={self.size} video_codec=h264 video_bit_rate=6000000 "
            f"audio=false control=false raw_stream=true"
        )
        self.proc = subprocess.Popen(
            [self.adb, "-s", self.serial, "shell", server_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Wait until scrcpy-server finishes opening the camera and actually streams bytes
        deadline = time.time() + 10.0
        connected: Optional[socket.socket] = None
        first_chunk = b""
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                out = self.proc.stdout.read().decode("utf-8", errors="replace") if self.proc.stdout else ""
                raise RuntimeError(f"scrcpy-server exited early: {out}\n{err}")
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(2.0)
            try:
                s.connect(("127.0.0.1", self.port))
                chunk = s.recv(4096)
                if chunk:
                    connected = s
                    first_chunk = chunk
                    break
                s.close()
            except OSError:
                s.close()
            time.sleep(0.2)

        if connected is None:
            raise RuntimeError("Timed out waiting for scrcpy-server H.264 camera bytes.")
        connected.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connected.settimeout(5.0)
        self.sock = connected
        self._first_chunk = first_chunk
        self.thread = threading.Thread(target=self._decode_loop, daemon=True)
        self.thread.start()

    def _decode_loop(self) -> None:
        assert self.sock is not None
        try:
            codec = av.CodecContext.create("h264", "r")
            codec.thread_type = "AUTO"
            pending = getattr(self, "_first_chunk", b"")
            while not self.stop_event.is_set():
                if pending:
                    chunk = pending
                    pending = b""
                else:
                    chunk = self.sock.recv(65536)
                    if not chunk:
                        break
                for packet in codec.parse(chunk):
                    for frame in codec.decode(packet):
                        if self.stop_event.is_set():
                            break
                        bgr = frame.to_ndarray(format="bgr24")
                        with self.frame_lock:
                            self.latest_frame = bgr
                            self.latest_seq += 1
                            rq = self.record_queue
                        if rq is not None:
                            try:
                                rq.put_nowait(bgr)
                            except queue.Full:
                                pass
        except Exception as e:
            if not self.stop_event.is_set():
                self.error = str(e)

    def get_latest(self) -> Tuple[int, Optional[np.ndarray]]:
        with self.frame_lock:
            if self.latest_frame is None:
                return 0, None
            return self.latest_seq, self.latest_frame.copy()

    def set_record_queue(self, q: Optional[queue.Queue]) -> None:
        with self.frame_lock:
            self.record_queue = q

    def stop(self) -> None:
        self.stop_event.set()
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        subprocess.run(
            [self.adb, "-s", self.serial, "forward", "--remove", f"tcp:{self.port}"],
            capture_output=True,
            check=False,
        )


def main() -> int:
    p = argparse.ArgumentParser(description="Interactive Green-Box Preview + Clean H.264 Recorder")
    p.add_argument("--task-id", required=True, help="Task ID, e.g. box02")
    p.add_argument(
        "--face",
        choices=["front", "side", "both"],
        default="both",
        help="'both' records front first, then side in one session",
    )
    p.add_argument("--serial", default="", help="ADB serial")
    p.add_argument("--camera-id", type=int, default=0)
    p.add_argument("--size", default="1280x720")
    p.add_argument("--auto-produce", action="store_true", help="Auto-run Snapdragon 888 produce + QA after recording both")
    p.add_argument("--smoke-test", action="store_true", help="Headless 3s smoke test to verify stream + clean MP4 encoding")
    p.add_argument("--http-api-port", type=int, default=8790, help="HTTP REST external command API port (0 to disable)")
    p.add_argument("--udp-cmd-port", type=int, default=9876, help="Inbound UDP JSON command port")
    p.add_argument("--udp-target", default="", help="Optional external ESP32/gimbal host:port for 30Hz servo_delta UDP push")
    args = p.parse_args()

    adb, server_path, version = find_scrcpy_assets()
    serial = detect_serial(adb, args.serial)
    task_dir = RUNS_DIR / args.task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    faces = ["front", "side"] if args.face == "both" else [args.face]
    face_idx = 0

    stream = PhoneCameraStream(adb, server_path, version, serial, camera_id=args.camera_id, size=args.size)
    print(f"[Viewfinder] Connecting to {serial} camera-id={args.camera_id} ({args.size} H.264)...")
    stream.start()

    try:
        # Wait for first decoded frame
        t0 = time.time()
        frame = None
        while time.time() - t0 < 8.0:
            _, frame = stream.get_latest()
            if frame is not None:
                break
            if stream.error:
                raise RuntimeError(f"Camera stream error: {stream.error}")
            time.sleep(0.05)
        if frame is None:
            raise RuntimeError("No frames decoded from Redmi K40 Pro camera within 8 seconds.")

        h, w = frame.shape[:2]
        print(f"[Viewfinder] Live camera ready: {w}x{h}")

        if args.smoke_test:
            tracker = LiveBoxTracker()
            try:
                # Warm up over 8 frames so Camera2 AE/AF settles
                info = tracker.update(frame)
                for _ in range(8):
                    time.sleep(0.06)
                    _, f_next = stream.get_latest()
                    if f_next is not None:
                        info = tracker.update(f_next)
                print(
                    f"[SmokeTest] Preview overlay ready ({info.get('backend')}): "
                    f"bbox={info['bbox']}, conf={info['conf']:.3f}, sharpness={info['sharpness']:.2f}, infer={info['infer_ms']:.2f}ms"
                )
                test_mp4 = task_dir / "smoke_clean.mp4"
                rec = CleanMp4Recorder(test_mp4, w, h, fps=30)
                q: queue.Queue = queue.Queue(maxsize=120)
                stream.set_record_queue(q)
                end_t = time.time() + 2.0
                while time.time() < end_t:
                    try:
                        f = q.get(timeout=0.2)
                        rec.write(f)
                    except queue.Empty:
                        pass
                stream.set_record_queue(None)
                dur = rec.close()
                print(f"[SmokeTest] Clean MP4 saved: {test_mp4} ({rec.frame_count} frames, {dur:.2f}s, {test_mp4.stat().st_size} bytes)")
            finally:
                tracker.close()
            return 0

        win_name = "Redmi K40 Pro Live Viewfinder"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1080, 608)

        tracker = LiveBoxTracker()
        drag_state = {"dragging": False, "x0": 0, "y0": 0, "rect": None}

        def on_mouse(event, mx, my, flags, param):
            if recording:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                drag_state["dragging"] = True
                drag_state["x0"], drag_state["y0"] = mx, my
                drag_state["rect"] = (mx, my, 10, 10)
            elif event == cv2.EVENT_MOUSEMOVE and drag_state["dragging"]:
                x0, y0 = drag_state["x0"], drag_state["y0"]
                rx, ry = min(x0, mx), min(y0, my)
                rw, rh = max(20, abs(mx - x0)), max(20, abs(my - y0))
                drag_state["rect"] = (rx, ry, rw, rh)
            elif event == cv2.EVENT_LBUTTONUP and drag_state["dragging"]:
                drag_state["dragging"] = False
                if drag_state["rect"] is not None:
                    rx, ry, rw, rh = drag_state["rect"]
                    if rw >= 30 and rh >= 30:
                        tracker.reset((rx, ry, rw, rh))
                drag_state["rect"] = None

        cv2.setMouseCallback(win_name, on_mouse)

        recording = False
        recorder: Optional[CleanMp4Recorder] = None
        rec_queue: Optional[queue.Queue] = None
        rec_writer_thread: Optional[threading.Thread] = None
        rec_stop_event = threading.Event()
        rec_start_time = 0.0
        recorded_faces = []

        def writer_worker(q: queue.Queue, rec: CleanMp4Recorder, stop_ev: threading.Event):
            while not stop_ev.is_set() or not q.empty():
                try:
                    f = q.get(timeout=0.05)
                    rec.write(f)
                except queue.Empty:
                    continue

        pending_remote_toggle: List[str] = []

        def on_external_action(act: str, payload: dict) -> dict:
            if act == "init_box":
                b = payload.get("bbox", [0, 0, 100, 100])
                tracker.reset(tuple(int(v) for v in b), s2_source="external_init_box")
                return {"ok": True, "bbox": b}
            if act == "relock_auto":
                tracker.reset(None, s2_source="external_relock_auto")
                return {"ok": True}
            if act == "inject_s2_grounding":
                b = payload.get("bbox")
                cb = tuple(int(v) for v in b) if isinstance(b, (list, tuple)) and len(b) == 4 else None
                tracker.reset(
                    cb,
                    s2_source=str(payload.get("model", "s2_vlm_grounding")),
                    s2_readable=payload.get("readable") if isinstance(payload.get("readable"), bool) else None,
                )
                return {"ok": True, "s2_source": tracker.s2_source}
            if act == "start_record":
                if not recording:
                    pending_remote_toggle.append("start")
                return {"ok": True, "scheduled": "start_record"}
            if act == "stop_record":
                if recording:
                    pending_remote_toggle.append("stop")
                return {"ok": True, "scheduled": "stop_record"}
            return {"ok": True}

        bridge: Optional[ExternalBridgeServer] = None
        if args.http_api_port > 0:
            bridge = ExternalBridgeServer(
                task_id=args.task_id,
                http_port=args.http_api_port,
                udp_cmd_port=args.udp_cmd_port,
                udp_target=args.udp_target,
                on_action_hook=on_external_action,
            )
            hp, up = bridge.start()
            print(f"[ExternalAPI] HTTP REST: http://127.0.0.1:{hp}/api/v1  |  UDP Cmd Port: {up}  |  UDP Target: {args.udp_target or 'none'}")

        print("\n=== 操作说明 ===")
        print("  [预览中] VitTrack 异步绿框实时跟踪（零队列积压），按 R 重锁目标，或鼠标拖画绿框")
        print("  [外部API] 支持 HTTP POST /api/v1/command 与 UDP :9876 发送 One-by-One Step 闭环命令 / 订阅 30Hz UDP servo_delta")
        print("  [空格 SPACE] 开始录制（绿框立刻消失，录制 100% 干净原片）")
        print("  [再按 SPACE] 停止录制并保存（绿框恢复，自动切到下一个面）")
        print("  [Q 或 ESC]   退出窗口\n")

        last_seq = -1
        while True:
            if stream.error:
                raise RuntimeError(f"Camera stream interrupted: {stream.error}")
            seq, cur = stream.get_latest()
            if cur is None or seq == last_seq:
                key = cv2.waitKey(5) & 0xFF
            else:
                last_seq = seq
                cur_face_role = "front_logo" if faces[min(face_idx, len(faces) - 1)] == "front" else "right_texture"
                info = tracker.submit_and_peek(cur, seq)
                if bridge is not None:
                    bridge.update_telemetry(
                        seq=seq,
                        info=info,
                        phase=cur_face_role,
                        recording=recording,
                        dropped_frames=tracker.dropped_stale_frames,
                    )
                if recording:
                    # Clean live display with ZERO green box or overlay
                    elapsed = time.perf_counter() - rec_start_time
                    cur_face = faces[min(face_idx, len(faces) - 1)]
                    cv2.setWindowTitle(
                        win_name,
                        f"[REC {cur_face.upper()} {elapsed:.1f}s] Clean Recording - Press SPACE to STOP",
                    )
                    cv2.imshow(win_name, cur)
                else:
                    next_label = (
                        f"NEXT:{faces[face_idx].upper()}"
                        if face_idx < len(faces)
                        else "DONE (SPACE to re-record last, Q to finish)"
                    )
                    cv2.setWindowTitle(
                        win_name,
                        f"Redmi K40 Pro Viewfinder - PREVIEW ({next_label}) - Press SPACE to Record",
                    )
                    vis = draw_preview_overlay(cur, info, next_label, drag_state["rect"])
                    cv2.imshow(win_name, vis)
                key = cv2.waitKey(1) & 0xFF

            if pending_remote_toggle:
                req_act = pending_remote_toggle.pop(0)
                if (req_act == "start" and not recording) or (req_act == "stop" and recording):
                    key = 32

            # Handle window closed with X button
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            elif key in (ord("r"), ord("R")) and not recording:
                tracker.reset(None)
                print("[Viewfinder] Re-locking green box on foreground target...")
            elif key == 32:  # SPACE toggle recording
                if not recording:
                    target_face = faces[min(face_idx, len(faces) - 1)]
                    out_mp4 = task_dir / f"{target_face}_raw.mp4"
                    rec_stop_event.clear()
                    rec_queue = queue.Queue(maxsize=240)
                    recorder = CleanMp4Recorder(out_mp4, w, h, fps=30)
                    stream.set_record_queue(rec_queue)
                    rec_writer_thread = threading.Thread(
                        target=writer_worker, args=(rec_queue, recorder, rec_stop_event), daemon=True
                    )
                    rec_writer_thread.start()
                    rec_start_time = time.perf_counter()
                    recording = True
                    print(f"[REC START] Green box hidden -> recording clean {target_face} video: {out_mp4}")
                else:
                    recording = False
                    stream.set_record_queue(None)
                    rec_stop_event.set()
                    if rec_writer_thread is not None:
                        rec_writer_thread.join(timeout=5)
                    assert recorder is not None
                    dur = recorder.close()
                    target_face = faces[min(face_idx, len(faces) - 1)]
                    print(
                        f"[REC STOP] Saved clean {target_face} video: {recorder.out_path} "
                        f"({recorder.frame_count} frames, {dur:.2f}s)"
                    )
                    recorded_faces.append(target_face)
                    if face_idx < len(faces):
                        face_idx += 1
                    tracker.reset(None)

        # Clean up if user closed while still recording
        if recording and recorder is not None:
            stream.set_record_queue(None)
            rec_stop_event.set()
            if rec_writer_thread is not None:
                rec_writer_thread.join(timeout=5)
            dur = recorder.close()
            print(f"[REC STOP] Saved on exit: {recorder.out_path} ({dur:.2f}s)")

        if bridge is not None:
            bridge.stop()
        tracker.close()
        cv2.destroyAllWindows()
    finally:
        stream.stop()

    if args.auto_produce and (task_dir / "front_raw.mp4").exists() and (task_dir / "side_raw.mp4").exists():
        print("\n[Auto-Produce] Pushing front & side clips to Redmi K40 Pro (Snapdragon 888)...")
        runner = PROJECT_ROOT / "host" / "phone_runner.py"
        return subprocess.run(
            [sys.executable, str(runner), "produce", "--task-id", args.task_id, "--clip-seconds", "6.0"],
            check=False,
        ).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
