#!/usr/bin/env python3
"""
Bidirectional External Command & Telemetry Bridge for Redmi Filming Robot Viewfinder / Edge Runner.

Separates the THREE distinct data formats clearly:
1. Online High-Level Closed-Loop Control (`One-by-One Step` JSON Request -> Receipt):
   - Transport: HTTP REST `POST /api/v1/command` or Inbound UDP Command Socket (`0.0.0.0:9876`)
   - Enforces hard closed-loop preconditions (`composition_ready` before `record_clip`).
2. Online Low-Level 30Hz Servo & Framing Stream (`servo_delta` single-line JSON over UDP):
   - Transport: Non-blocking UDP push (`--udp-target host:port`, e.g. ESP32 2-DOF gimbal)
   - Carries latest-frame `seq, dx, dy, cmd_pan_deg, cmd_tilt_deg, bbox, confidence, sharpness`.
3. Offline Imitation-Learning Trajectory Export (`RLDS` `rlds_episode.jsonl`, optional):
   - Written to disk ONLY on export (`{observation, action, reward, discount, is_first, is_last, is_terminal}`).
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


class UDPServoPublisher:
    """Non-blocking UDP JSON sender for 30Hz gimbal control (`dx, dy, cmd_pan_deg, cmd_tilt_deg`)."""

    def __init__(self, target: str = "") -> None:
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._target: Optional[Tuple[str, int]] = None
        self.packets_sent = 0
        if target and ":" in target:
            host, port_s = target.rsplit(":", 1)
            self._target = (host.strip(), int(port_s))

    def set_target(self, host: str, port: int) -> None:
        with self._lock:
            self._target = (host.strip(), int(port))

    def publish(self, payload: Dict[str, Any]) -> bool:
        with self._lock:
            tgt = self._target
        if tgt is None:
            return False
        raw = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self._sock.sendto(raw, tgt)
            self.packets_sent += 1
            return True
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


class ExternalBridgeServer:
    """HTTP REST (`/api/v1/*`) + UDP JSON (`:9876`) external command & telemetry bridge."""

    def __init__(
        self,
        task_id: str,
        http_host: str = "127.0.0.1",
        http_port: int = 8790,
        udp_cmd_port: int = 9876,
        udp_target: str = "",
        on_action_hook: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self.task_id = task_id
        self.http_host = http_host
        self.http_port = http_port
        self.udp_cmd_port = udp_cmd_port
        self.on_action_hook = on_action_hook
        self.udp_pub = UDPServoPublisher(udp_target)

        self._lock = threading.Lock()
        self._start_ts = time.perf_counter()
        self.latest_telemetry: Dict[str, Any] = {
            "schema": "filming_edge.servo.v1.1",
            "msg_type": "servo_delta",
            "task_id": task_id,
            "seq": 0,
            "phase": "front_logo",
            "recording": False,
            "visible": False,
            "in_center": False,
            "composition_ready": False,
            "dx": 0.0,
            "dy": 0.0,
            "bbox": [0, 0, 0, 0],
            "confidence": 0.0,
            "sharpness": 0.0,
            "infer_ms": 0.0,
            "cmd_pan_deg": 0.0,
            "cmd_tilt_deg": 0.0,
        }
        self.step_events: List[Dict[str, Any]] = []
        self.rlds_steps: List[Dict[str, Any]] = []

        self._httpd: Optional[ThreadingHTTPServer] = None
        self._udp_sock: Optional[socket.socket] = None
        self._running = False

    def update_telemetry(
        self,
        seq: int,
        info: Dict[str, Any],
        phase: str,
        recording: bool,
        dropped_frames: int = 0,
        pan_gain_deg: float = -28.0,
        tilt_gain_deg: float = -22.0,
    ) -> Dict[str, Any]:
        visible = bool(info.get("visible", False))
        in_center = bool(info.get("in_center", False))
        sharp = float(info.get("sharpness", 0.0))
        conf = float(info.get("conf", 0.0))
        dx = round(float(info.get("dx", 0.0)), 4)
        dy = round(float(info.get("dy", 0.0)), 4)
        s2_read = info.get("s2_readable")
        readable = bool(visible and sharp >= 20.0 and (True if s2_read is None else s2_read))
        comp_ready = bool(visible and in_center and readable)
        cmd_pan = round(dx * pan_gain_deg, 2) if visible else 0.0
        cmd_tilt = round(dy * tilt_gain_deg, 2) if visible else 0.0
        bbox = list(info.get("bbox", (0, 0, 0, 0)))

        pkt = {
            "schema": "filming_edge.servo.v1.1",
            "msg_type": "servo_delta",
            "task_id": self.task_id,
            "seq": seq,
            "ts_ms": int(time.time() * 1000),
            "timestamp_sec": round(time.perf_counter() - self._start_ts, 3),
            "phase": phase,
            "recording": recording,
            "backend": info.get("backend", "vittrack_onnx"),
            "s2_source": info.get("s2_source", "local_lab_tight_init"),
            "visible": visible,
            "in_center": in_center,
            "readable": readable,
            "composition_ready": comp_ready,
            "dx": dx,
            "dy": dy,
            "bbox": bbox,
            "confidence": round(conf, 3),
            "sharpness": round(sharp, 2),
            "infer_ms": round(float(info.get("infer_ms", 0.0)), 2),
            "dropped_stale_frames": dropped_frames,
            "cmd_pan_deg": cmd_pan,
            "cmd_tilt_deg": cmd_tilt,
        }
        with self._lock:
            self.latest_telemetry = pkt
            self.rlds_steps.append(
                {
                    "episode_id": self.task_id,
                    "step_idx": len(self.rlds_steps),
                    "is_first": len(self.rlds_steps) == 0,
                    "is_last": False,
                    "is_terminal": False,
                    "observation": {
                        "phase": phase,
                        "visible": visible,
                        "bbox_xywh": bbox,
                        "dx_dy": [dx, dy],
                        "sharpness": round(sharp, 2),
                        "confidence": round(conf, 3),
                    },
                    "action": {
                        "cmd_pan_deg": cmd_pan,
                        "cmd_tilt_deg": cmd_tilt,
                        "recording": recording,
                    },
                    "reward": 1.0 if comp_ready else 0.0,
                    "discount": 1.0,
                }
            )
        self.udp_pub.publish(pkt)
        return pkt

    def log_step_event(self, action: str, state: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ev = {
            "timestamp_sec": round(time.perf_counter() - self._start_ts, 3),
            "action": action,
            "state": state,
            "meta": meta or {},
        }
        with self._lock:
            self.step_events.append(ev)
        return ev

    def handle_command(self, cmd_obj: Dict[str, Any]) -> Dict[str, Any]:
        """Execute inbound JSON command (One-by-One Step or ROI/S2 control) and return JSON receipt."""
        cmd = str(cmd_obj.get("cmd", "")).strip()
        step_id = str(cmd_obj.get("step_id", f"STEP_{int(time.time()*1000)%100000}"))

        with self._lock:
            tel = dict(self.latest_telemetry)

        if cmd in ("ping", "query_state"):
            return {"ok": True, "cmd": cmd, "step_id": step_id, "telemetry": tel}

        if cmd == "set_udp_target":
            host = str(cmd_obj.get("host", "127.0.0.1"))
            port = int(cmd_obj.get("port", 9877))
            self.udp_pub.set_target(host, port)
            return {"ok": True, "cmd": cmd, "step_id": step_id, "udp_target": f"{host}:{port}"}

        if cmd == "export_rlds":
            out_file = Path(str(cmd_obj.get("path", f"runs/{self.task_id}/rlds_episode.jsonl")))
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                steps = [dict(s) for s in self.rlds_steps]
            if steps:
                steps[-1]["is_last"] = True
                steps[-1]["is_terminal"] = True
            with out_file.open("w", encoding="utf-8") as f:
                for s in steps:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            return {"ok": True, "cmd": cmd, "step_id": step_id, "rlds_path": str(out_file), "steps": len(steps)}

        if cmd in ("init_box", "relock_auto", "inject_s2_grounding", "set_phase"):
            if self.on_action_hook is not None:
                res = self.on_action_hook(cmd, cmd_obj)
                return {"ok": bool(res.get("ok", True)), "cmd": cmd, "step_id": step_id, **res}
            return {"ok": False, "cmd": cmd, "step_id": step_id, "error": "no_tracker_hook"}

        if cmd == "step_action":
            action = str(cmd_obj.get("action", "")).strip()
            if action == "verify_composition":
                ready = bool(tel.get("composition_ready"))
                st = "composition_ready" if ready else ("target_lost" if not tel.get("visible") else "adjusting_framing")
                ev = self.log_step_event("verify_composition", st, {"step_id": step_id, "dx": tel.get("dx"), "dy": tel.get("dy")})
                return {"ok": ready, "step_id": step_id, "action": action, "state": st, "event": ev, "telemetry": tel}

            if action == "record_clip":
                if not bool(tel.get("composition_ready")) and not bool(cmd_obj.get("force", False)):
                    return {
                        "ok": False,
                        "step_id": step_id,
                        "action": action,
                        "state": "blocked_precondition",
                        "reason": "composition_not_ready",
                        "telemetry": tel,
                    }
                if self.on_action_hook is not None:
                    hres = self.on_action_hook("start_record", cmd_obj)
                    ev = self.log_step_event("record_clip", "recording", {"step_id": step_id, **hres})
                    return {"ok": True, "step_id": step_id, "action": action, "state": "recording", "event": ev}
                return {"ok": False, "step_id": step_id, "action": action, "error": "recorder_unavailable"}

            if action == "stop_record":
                if self.on_action_hook is not None:
                    hres = self.on_action_hook("stop_record", cmd_obj)
                    ev = self.log_step_event("stop_record", "stopped", {"step_id": step_id, **hres})
                    return {"ok": True, "step_id": step_id, "action": action, "state": "stopped", "event": ev}
                return {"ok": False, "step_id": step_id, "action": action, "error": "recorder_unavailable"}

        return {"ok": False, "cmd": cmd, "step_id": step_id, "error": f"unknown_cmd:{cmd}"}

    def start(self) -> Tuple[int, int]:
        if self._running:
            assert self._httpd is not None and self._udp_sock is not None
            return int(self._httpd.server_address[1]), int(self._udp_sock.getsockname()[1])

        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, body: Dict[str, Any]) -> None:
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.startswith("/api/v1/health"):
                    self._send(200, {"ok": True, "task_id": bridge.task_id, "udp_sent": bridge.udp_pub.packets_sent})
                elif self.path.startswith("/api/v1/telemetry"):
                    with bridge._lock:
                        t = dict(bridge.latest_telemetry)
                    self._send(200, {"ok": True, "telemetry": t})
                elif self.path.startswith("/api/v1/events"):
                    with bridge._lock:
                        evs = list(bridge.step_events)
                    self._send(200, {"ok": True, "events": evs})
                else:
                    self._send(404, {"ok": False, "error": "not_found"})

            def do_POST(self) -> None:
                if not self.path.startswith("/api/v1/command"):
                    self._send(404, {"ok": False, "error": "not_found"})
                    return
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    body = json.loads((self.rfile.read(n) if n > 0 else b"{}").decode("utf-8"))
                    res = bridge.handle_command(body)
                    self._send(200 if res.get("ok") else 400, res)
                except Exception as exc:
                    self._send(400, {"ok": False, "error": str(exc)})

        self._httpd = ThreadingHTTPServer((self.http_host, self.http_port), _Handler)
        self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp_sock.bind((self.http_host, self.udp_cmd_port))
        self._udp_sock.settimeout(0.2)
        self._running = True

        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self._udp_loop, daemon=True).start()
        return int(self._httpd.server_address[1]), int(self._udp_sock.getsockname()[1])

    def _udp_loop(self) -> None:
        assert self._udp_sock is not None
        while self._running:
            try:
                data, addr = self._udp_sock.recvfrom(8192)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                res = self.handle_command(json.loads(data.decode("utf-8").strip()))
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            try:
                self._udp_sock.sendto((json.dumps(res, ensure_ascii=False) + "\n").encode("utf-8"), addr)
            except Exception:
                pass

    def stop(self) -> None:
        self._running = False
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except Exception:
                pass
        self.udp_pub.close()
