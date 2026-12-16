#!/usr/bin/env python3
"""
Windows host controller for Redmi K40 Pro (Snapdragon 888) on-device filming & QA pipeline.
Uses ONLY Python standard library + scrcpy/adb + built-in Windows OpenSSH (no pip bloat).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_DIR = PROJECT_ROOT / "edge"
RUNS_DIR = PROJECT_ROOT / "runs"
KEYS_DIR = PROJECT_ROOT / "keys"
KEY_PRIVATE = KEYS_DIR / "id_ed25519"
KEY_PUBLIC = KEYS_DIR / "id_ed25519.pub"
REMOTE_DIR = "~/filming_robot_edge"


def find_scrcpy_and_adb() -> Tuple[str, str]:
    adb = shutil.which("adb")
    scrcpy = shutil.which("scrcpy")
    if not adb or not scrcpy:
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        sdk_adb = local_app / "Android" / "platform-tools" / "adb.exe"
        if not adb and sdk_adb.exists():
            adb = str(sdk_adb)
        for root in [local_app / "Microsoft" / "WinGet" / "Packages", local_app / "Android" / "scrcpy"]:
            if not root.exists():
                continue
            for p in root.rglob("adb.exe"):
                if not adb:
                    adb = str(p)
                    break
            for p in root.rglob("scrcpy.exe"):
                if not scrcpy:
                    scrcpy = str(p)
                    break
    if not adb or not scrcpy:
        raise FileNotFoundError("Could not locate adb.exe / scrcpy.exe. Install Genymobile.scrcpy first.")
    return adb, scrcpy


def run_cmd(cmd: List[str], check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(
        cmd,
        check=False,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and res.returncode != 0:
        if res.stdout:
            print(res.stdout)
        if res.stderr:
            print(res.stderr, file=sys.stderr)
        raise subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
    return res


def detect_serial(adb: str, preferred: str = "") -> str:
    if preferred:
        return preferred
    res = run_cmd([adb, "devices"])
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    raise RuntimeError("No authorized Android device found via adb devices.")


def get_device_telemetry(adb: str, serial: str) -> Dict[str, Any]:
    props = [
        ("model", "ro.product.model"),
        ("market_name", "ro.product.marketname"),
        ("soc_model", "ro.soc.model"),
        ("board_platform", "ro.board.platform"),
        ("android_version", "ro.build.version.release"),
        ("hyperos_version", "ro.mi.os.version.incremental"),
    ]
    info: Dict[str, Any] = {"serial": serial}
    for key, prop in props:
        r = run_cmd([adb, "-s", serial, "shell", "getprop", prop], check=False)
        info[key] = r.stdout.strip()

    bat = run_cmd([adb, "-s", serial, "shell", "dumpsys", "battery"], check=False).stdout
    for line in bat.splitlines():
        s = line.strip()
        if s.startswith("level:"):
            info["battery_level_pct"] = int(s.split(":", 1)[1].strip())
        elif s.startswith("temperature:"):
            info["battery_temp_c"] = round(int(s.split(":", 1)[1].strip()) / 10.0, 1)
    return info


def ensure_ssh_key() -> Path:
    KEYS_DIR.mkdir(parents=True, exist_ok=True)
    if not KEY_PRIVATE.exists():
        run_cmd(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(KEY_PRIVATE)])
    return KEY_PUBLIC


def setup_usb_ssh_forward(adb: str, serial: str, port: int = 8022) -> None:
    run_cmd([adb, "-s", serial, "forward", f"tcp:{port}", "tcp:8022"])


def ssh_base_args(port: int = 8022) -> List[str]:
    args = [
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={os.devnull}",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
    ]
    if KEY_PRIVATE.exists():
        args += ["-i", str(KEY_PRIVATE)]
    return args


def ssh_exec(remote_cmd: str, port: int = 8022, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["ssh"] + ssh_base_args(port) + ["127.0.0.1", remote_cmd]
    return run_cmd(cmd, check=check)


def scp_to_phone(local_path: Path, remote_path: str, port: int = 8022) -> None:
    args = [
        "-P",
        str(port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={os.devnull}",
        "-o",
        "BatchMode=yes",
    ]
    if KEY_PRIVATE.exists():
        args += ["-i", str(KEY_PRIVATE)]
    run_cmd(["scp"] + args + [str(local_path), f"127.0.0.1:{remote_path}"])


def scp_from_phone(remote_path: str, local_path: Path, port: int = 8022) -> None:
    args = [
        "-P",
        str(port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={os.devnull}",
        "-o",
        "BatchMode=yes",
    ]
    if KEY_PRIVATE.exists():
        args += ["-i", str(KEY_PRIVATE)]
    run_cmd(["scp"] + args + [f"127.0.0.1:{remote_path}", str(local_path)])


def record_camera_scrcpy(
    scrcpy: str,
    serial: str,
    out_mp4: Path,
    seconds: int = 7,
    camera_id: int = 0,
    size: str = "1280x720",
    show_window: bool = True,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        scrcpy,
        "-s",
        serial,
        "--video-source=camera",
        f"--camera-id={camera_id}",
        f"--camera-size={size}",
        "--video-codec=h264",
        "--no-audio",
        f"--record={out_mp4}",
        f"--time-limit={seconds}",
    ]
    if not show_window:
        cmd.append("--no-window")
    print(f"[scrcpy] Recording {seconds}s from camera-id={camera_id} ({size} H.264) -> {out_mp4}")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"scrcpy recording failed (exit={res.returncode})")


def cmd_init_phone(args: argparse.Namespace) -> int:
    """Generate local SSH key if needed, inject public key into termux_setup.sh, and push to phone."""
    adb, _ = find_scrcpy_and_adb()
    serial = detect_serial(adb, args.serial)
    pub_path = ensure_ssh_key()
    pub_key = pub_path.read_text(encoding="utf-8").strip()

    script = (
        "#!/data/data/com.termux/files/usr/bin/bash\n"
        "set -e\n\n"
        'echo "[1/4] Switching Termux mirror to Tsinghua TUNA..."\n'
        'if [ -f "$PREFIX/etc/termux/mirrors/chinese_mainland/mirrors.tuna.tsinghua.edu.cn" ]; then\n'
        '    ln -sf "$PREFIX/etc/termux/mirrors/chinese_mainland/mirrors.tuna.tsinghua.edu.cn" "$PREFIX/etc/termux/chosen_mirrors"\n'
        "fi\n"
        'echo "deb https://mirrors.tuna.tsinghua.edu.cn/termux/apt/termux-main stable main" > "$PREFIX/etc/apt/sources.list"\n'
        'for f in "$PREFIX"/etc/apt/sources.list.d/*.list; do\n'
        '    [ -f "$f" ] && sed -i \'s|https://mirror\\.textcord\\.xyz/termux|https://mirrors.tuna.tsinghua.edu.cn/termux/apt|g\' "$f" || true\n'
        "done\n\n"
        'echo "[2/4] Installing openssh, python, python-numpy, ffmpeg via apt-get..."\n'
        "apt-get update -y\n"
        'DEBIAN_FRONTEND=noninteractive apt-get install -y -o Dpkg::Options::="--force-confold" openssh python python-numpy ffmpeg\n\n'
        'echo "[3/4] Trying optional opencv-python..."\n'
        'DEBIAN_FRONTEND=noninteractive apt-get install -y -o Dpkg::Options::="--force-confold" opencv-python || echo "Using fast vectorized ffmpeg+numpy backend."\n\n'
        'echo "[4/4] Authorizing this PC USB-SSH key and starting sshd..."\n'
        "mkdir -p ~/.ssh ~/filming_robot_edge/bench ~/filming_robot_edge/runs\n"
        "chmod 700 ~/.ssh\n"
        f"PUBKEY='{pub_key}'\n"
        "touch ~/.ssh/authorized_keys\n"
        'grep -qxF "$PUBKEY" ~/.ssh/authorized_keys || echo "$PUBKEY" >> ~/.ssh/authorized_keys\n'
        "chmod 600 ~/.ssh/authorized_keys\n\n"
        "pkill sshd 2>/dev/null || true\n"
        "sshd\n"
        'echo "READY! Termux sshd is running on port 8022."\n'
    )
    setup_file = EDGE_DIR / "termux_setup.sh"
    setup_file.write_bytes(script.encode("utf-8"))
    run_cmd([adb, "-s", serial, "push", str(setup_file), "/sdcard/Download/termux_setup.sh"])
    print("Pushed customized termux_setup.sh to /sdcard/Download/termux_setup.sh")
    print("Now open Termux on the phone and run:")
    print("  1) termux-setup-storage   (if not granted yet)")
    print("  2) bash /sdcard/Download/termux_setup.sh")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    adb, _ = find_scrcpy_and_adb()
    serial = detect_serial(adb, args.serial)
    info = get_device_telemetry(adb, serial)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_check_ssh(args: argparse.Namespace) -> int:
    adb, _ = find_scrcpy_and_adb()
    serial = detect_serial(adb, args.serial)
    setup_usb_ssh_forward(adb, serial, args.port)
    res = ssh_exec(
        "echo ARCH=$(uname -m); which python3 ffmpeg ffprobe; python3 -c 'import numpy; print(\"numpy:\", numpy.__version__)' ; python3 -c 'import cv2; print(\"cv2:\", cv2.__version__)' 2>&1 || true",
        port=args.port,
        check=False,
    )
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def cmd_deploy(args: argparse.Namespace) -> int:
    adb, _ = find_scrcpy_and_adb()
    serial = detect_serial(adb, args.serial)
    setup_usb_ssh_forward(adb, serial, args.port)
    ssh_exec(f"mkdir -p {REMOTE_DIR}/bench {REMOTE_DIR}/runs {REMOTE_DIR}/models", port=args.port)
    scp_to_phone(EDGE_DIR / "edge_pipeline.py", f"{REMOTE_DIR}/edge_pipeline.py", port=args.port)
    scp_to_phone(EDGE_DIR / "qa_validator.py", f"{REMOTE_DIR}/qa_validator.py", port=args.port)
    vit_onnx = EDGE_DIR / "models" / "object_tracking_vittrack_2023sep.onnx"
    if vit_onnx.exists():
        scp_to_phone(vit_onnx, f"{REMOTE_DIR}/models/object_tracking_vittrack_2023sep.onnx", port=args.port)
    ssh_exec(f"chmod +x {REMOTE_DIR}/edge_pipeline.py {REMOTE_DIR}/qa_validator.py", port=args.port)
    print(f"Deployed edge scripts to Redmi K40 Pro ({serial}): {REMOTE_DIR}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    adb, scrcpy = find_scrcpy_and_adb()
    serial = detect_serial(adb, args.serial)
    setup_usb_ssh_forward(adb, serial, args.port)

    bench_dir = RUNS_DIR / "benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = bench_dir / "bench_raw.mp4"
    dev_json = bench_dir / "device_info.json"

    dev_before = get_device_telemetry(adb, serial)
    record_camera_scrcpy(
        scrcpy,
        serial,
        raw_mp4,
        seconds=args.seconds,
        camera_id=0,
        size="1280x720",
        show_window=args.preview,
    )
    dev_after = get_device_telemetry(adb, serial)
    dev_before["battery_temp_after_c"] = dev_after.get("battery_temp_c")
    dev_before["battery_temp_delta_c"] = round(
        (dev_after.get("battery_temp_c") or 0.0) - (dev_before.get("battery_temp_c") or 0.0), 1
    )
    dev_json.write_text(json.dumps(dev_before, ensure_ascii=False, indent=2), encoding="utf-8")

    ssh_exec(f"mkdir -p {REMOTE_DIR}/bench", port=args.port)
    scp_to_phone(raw_mp4, f"{REMOTE_DIR}/bench/bench_raw.mp4", port=args.port)
    scp_to_phone(dev_json, f"{REMOTE_DIR}/bench/device_info.json", port=args.port)

    print("[Termux / Snapdragon 888] Running on-device S1 tracking + Laplacian benchmark...")
    res = ssh_exec(
        f"python3 {REMOTE_DIR}/edge_pipeline.py benchmark "
        f"--video {REMOTE_DIR}/bench/bench_raw.mp4 "
        f"--device-json {REMOTE_DIR}/bench/device_info.json "
        f"--output-json {REMOTE_DIR}/bench/bench_result.json",
        port=args.port,
    )
    local_result = bench_dir / "bench_result.json"
    scp_from_phone(f"{REMOTE_DIR}/bench/bench_result.json", local_result, port=args.port)
    print(res.stdout)
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    adb, scrcpy = find_scrcpy_and_adb()
    serial = detect_serial(adb, args.serial)
    task_dir = RUNS_DIR / args.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = task_dir / f"{args.face}_raw.mp4"
    record_camera_scrcpy(
        scrcpy,
        serial,
        out_mp4,
        seconds=args.seconds,
        camera_id=0,
        size="1280x720",
        show_window=not args.no_window,
    )
    print(f"Captured {args.face} clip -> {out_mp4}")
    return 0


def cmd_produce(args: argparse.Namespace) -> int:
    adb, _ = find_scrcpy_and_adb()
    serial = detect_serial(adb, args.serial)
    setup_usb_ssh_forward(adb, serial, args.port)

    task_dir = RUNS_DIR / args.task_id
    front_mp4 = task_dir / "front_raw.mp4"
    side_mp4 = task_dir / "side_raw.mp4"
    if not front_mp4.exists() or not side_mp4.exists():
        raise FileNotFoundError(f"Missing front_raw.mp4 or side_raw.mp4 in {task_dir}")

    dev_before = get_device_telemetry(adb, serial)
    dev_json = task_dir / "device_info.json"
    dev_json.write_text(json.dumps(dev_before, ensure_ascii=False, indent=2), encoding="utf-8")

    remote_task_dir = f"{REMOTE_DIR}/runs/{args.task_id}"
    ssh_exec(f"mkdir -p {remote_task_dir}", port=args.port)
    scp_to_phone(front_mp4, f"{remote_task_dir}/front_raw.mp4", port=args.port)
    scp_to_phone(side_mp4, f"{remote_task_dir}/side_raw.mp4", port=args.port)
    scp_to_phone(dev_json, f"{remote_task_dir}/device_info.json", port=args.port)

    print(f"[Termux / Snapdragon 888] Running full S1 tracking + ffmpeg editing for {args.task_id}...")
    prod = ssh_exec(
        f"python3 {REMOTE_DIR}/edge_pipeline.py produce "
        f"--task-id {args.task_id} "
        f"--front {remote_task_dir}/front_raw.mp4 "
        f"--side {remote_task_dir}/side_raw.mp4 "
        f"--device-json {remote_task_dir}/device_info.json "
        f"--out-dir {remote_task_dir} "
        f"--clip-seconds {args.clip_seconds}",
        port=args.port,
    )
    print(prod.stdout)

    dev_after = get_device_telemetry(adb, serial)
    print(
        f"[Telemetry] Battery temp: {dev_before.get('battery_temp_c')}C -> {dev_after.get('battery_temp_c')}C"
    )

    print("[Termux / Snapdragon 888] Running 10-check QA Validator V1.1...")
    qa = ssh_exec(
        f"python3 {REMOTE_DIR}/qa_validator.py "
        f"--contract {remote_task_dir}/contract_{args.task_id}.json "
        f"--output-json {remote_task_dir}/qa_report_{args.task_id}.json",
        port=args.port,
        check=False,
    )
    print(qa.stdout)

    # Pull back final video, contract, and QA report
    scp_from_phone(
        f"{remote_task_dir}/final_{args.task_id}.mp4",
        task_dir / f"final_{args.task_id}.mp4",
        port=args.port,
    )
    scp_from_phone(
        f"{remote_task_dir}/contract_{args.task_id}.json",
        task_dir / f"contract_{args.task_id}.json",
        port=args.port,
    )
    scp_from_phone(
        f"{remote_task_dir}/qa_report_{args.task_id}.json",
        task_dir / f"qa_report_{args.task_id}.json",
        port=args.port,
    )
    print(f"Pulled all artifacts to {task_dir}")
    return qa.returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Redmi K40 Pro USB Edge Filming Runner")
    p.add_argument("--serial", default="", help="ADB device serial")
    p.add_argument("--port", type=int, default=8022, help="Local forwarded SSH port")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-phone").set_defaults(func=cmd_init_phone)
    sub.add_parser("info").set_defaults(func=cmd_info)
    sub.add_parser("check-ssh").set_defaults(func=cmd_check_ssh)
    sub.add_parser("deploy").set_defaults(func=cmd_deploy)

    b = sub.add_parser("bench")
    b.add_argument("--seconds", type=int, default=5)
    b.add_argument("--preview", action="store_true")
    b.set_defaults(func=cmd_bench)

    c = sub.add_parser("capture")
    c.add_argument("--task-id", required=True)
    c.add_argument("--face", choices=["front", "side"], required=True)
    c.add_argument("--seconds", type=int, default=7)
    c.add_argument("--no-window", action="store_true")
    c.set_defaults(func=cmd_capture)

    pr = sub.add_parser("produce")
    pr.add_argument("--task-id", required=True)
    pr.add_argument("--clip-seconds", type=float, default=6.0)
    pr.set_defaults(func=cmd_produce)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
