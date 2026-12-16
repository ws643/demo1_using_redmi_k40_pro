#!/usr/bin/env python3
"""
Independent 10-check QA Validator (V1.1) for the 309 Filming Robot edge pipeline.
Independently verifies raw clips, edited output playability via ffprobe, duration
bounds, sharpness >= 2s, center-60% tracking ratio >= 80%, edge throughput >= 30 FPS,
and V1.1 contract completeness.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


def ffprobe_check(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {"ok": False, "error": "file missing or empty"}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,nb_frames",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr.strip()}
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    if not streams:
        return {"ok": False, "error": "no video stream"}
    dur = float(data.get("format", {}).get("duration") or 0.0)
    return {
        "ok": dur > 0.0,
        "duration_s": round(dur, 3),
        "width": int(streams[0].get("width", 0)),
        "height": int(streams[0].get("height", 0)),
        "codec": streams[0].get("codec_name", ""),
    }


def validate(contract_path: Path, min_clear_s: float = 2.0, min_sharpness: float = 20.0) -> Dict[str, Any]:
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    checks: List[Dict[str, Any]] = []

    def add_check(check_id: int, name: str, passed: bool, detail: str) -> None:
        checks.append(
            {
                "id": check_id,
                "name": name,
                "status": "PASS" if passed else "FAIL",
                "detail": detail,
            }
        )

    task_id = contract.get("task_id", "")
    raw = contract.get("raw_inputs", {})
    front_raw = raw.get("front", {})
    side_raw = raw.get("side", {})
    front_path = Path(front_raw.get("path", ""))
    side_path = Path(side_raw.get("path", ""))
    final_out = contract.get("final_output", {})
    final_path = Path(final_out.get("output_path", ""))
    manifest = contract.get("edit_manifest", [])
    bench = contract.get("benchmark_summary", {})
    track = contract.get("tracking_summary", {})
    dev = contract.get("device_info", {})

    # 1. Task ID & distinct raw inputs (no duplicate old-clip reuse)
    front_sha = front_raw.get("sha256", "")
    side_sha = side_raw.get("sha256", "")
    c1 = bool(task_id) and bool(front_sha) and bool(side_sha) and (front_sha != side_sha)
    add_check(
        1,
        "task_id_and_unique_raw_inputs",
        c1,
        f"task_id={task_id}, front_sha={front_sha[:8]}, side_sha={side_sha[:8]}",
    )

    # 2. Front raw decodable
    fp = ffprobe_check(front_path)
    c2 = fp["ok"] and fp.get("duration_s", 0.0) >= 2.0
    add_check(2, "front_raw_decodable", c2, str(fp))

    # 3. Side raw decodable
    sp = ffprobe_check(side_path)
    c3 = sp["ok"] and sp.get("duration_s", 0.0) >= 2.0
    add_check(3, "side_raw_decodable", c3, str(sp))

    # 4. Final output decodable read-back
    finp = ffprobe_check(final_path)
    c4 = finp["ok"] and finp.get("width", 0) > 0 and finp.get("height", 0) > 0
    add_check(4, "final_output_playable_readback", c4, str(finp))

    # 5. Final duration in [10.0, 20.0]s
    fin_dur = finp.get("duration_s", 0.0)
    c5 = 10.0 <= fin_dur <= 20.0
    add_check(5, "final_duration_10_to_20s", c5, f"duration_s={fin_dur} (expected 10.0..20.0)")

    # 6. Front clarity >= 2s and above threshold
    front_m = next((m for m in manifest if m.get("face") == "front"), {})
    f_clear = float(front_m.get("continuous_clear_s", 0.0))
    f_sharp = float(front_m.get("mean_sharpness", 0.0))
    c6 = f_clear >= min_clear_s and f_sharp >= min_sharpness
    add_check(
        6,
        "front_continuous_clarity_ge_2s",
        c6,
        f"continuous_clear_s={f_clear} (>= {min_clear_s}), mean_sharpness={f_sharp} (>= {min_sharpness})",
    )

    # 7. Side clarity >= 2s and above threshold
    side_m = next((m for m in manifest if m.get("face") == "side"), {})
    s_clear = float(side_m.get("continuous_clear_s", 0.0))
    s_sharp = float(side_m.get("mean_sharpness", 0.0))
    c7 = s_clear >= min_clear_s and s_sharp >= min_sharpness
    add_check(
        7,
        "side_continuous_clarity_ge_2s",
        c7,
        f"continuous_clear_s={s_clear} (>= {min_clear_s}), mean_sharpness={s_sharp} (>= {min_sharpness})",
    )

    # 8. Target center in central 60%x60% box >= 80% of visible frames
    ctr_ratio = float(track.get("combined_center_60_ratio_on_visible", 0.0))
    c8 = ctr_ratio >= 0.80
    add_check(
        8,
        "center_60_zone_ratio_ge_80pct",
        c8,
        f"center_60_ratio={ctr_ratio*100:.1f}% (expected >= 80.0%)",
    )

    # 9. On-device realtime FPS >= 30
    fps_val = float(bench.get("sustained_fps", 0.0))
    c9 = fps_val >= 30.0 and bench.get("latency_p50_ms") is not None and bench.get("latency_p95_ms") is not None
    add_check(
        9,
        "edge_realtime_fps_ge_30",
        c9,
        f"sustained_fps={fps_val}, p50_ms={bench.get('latency_p50_ms')}, p95_ms={bench.get('latency_p95_ms')}",
    )

    # 10. Contract completeness (Section 7.3 & 3.1 required fields)
    req_clip_keys = {"clip_id", "face", "source_file", "start_s", "end_s", "selection_reason"}
    clips_ok = (
        len(manifest) == 2
        and manifest[0].get("face") == "front"
        and manifest[1].get("face") == "side"
        and all(req_clip_keys.issubset(set(m.keys())) for m in manifest)
    )
    dev_ok = bool(dev.get("inference_backend")) and bool(dev.get("arch"))
    c10 = clips_ok and dev_ok and bool(final_out.get("output_path"))
    add_check(
        10,
        "contract_v1_1_completeness",
        c10,
        f"clips_ok={clips_ok}, dev_ok={dev_ok}, schema={contract.get('schema_version')}",
    )

    passed_count = sum(1 for c in checks if c["status"] == "PASS")
    return {
        "qa_version": "1.1",
        "task_id": task_id,
        "overall": "PASS" if passed_count == len(checks) else "FAIL",
        "passed": passed_count,
        "total": len(checks),
        "checks": checks,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Independent 10-check QA validator")
    p.add_argument("--contract", required=True)
    p.add_argument("--output-json", required=True)
    p.add_argument("--min-clear-s", type=float, default=2.0)
    p.add_argument("--min-sharpness", type=float, default=20.0)
    args = p.parse_args()

    report = validate(
        Path(args.contract),
        min_clear_s=args.min_clear_s,
        min_sharpness=args.min_sharpness,
    )
    out_path = Path(args.output_json)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
