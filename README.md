# 309 方向二｜具身智能拍片机器人：高通端侧 S1 跟踪与自动拍剪流水线

本项目用于在 **高通安卓手机端侧（Termux / `aarch64`）** 验证 309 四周考核核心软件闭环：
* **实时绿框交互取景**：预览期实时叠加绿色跟踪框、红点中心、60% 居中安全区与拉普拉斯清晰度；按 `SPACE` 开拍后绿框立即隐藏，录制 100% 干净原片（`1280×720 H.264`）；
* **100% 端侧跟踪与选段**：在手机芯片上逐帧执行 S1 轻量跟踪与 ROI 拉普拉斯清晰度评估，记录均值 / P50 / P95 延迟与 FPS，并自动跳过开机自动对焦模糊段挑选正/侧面最清晰片段；
* **端侧 `ffmpeg` 自动剪辑与 10 项独立 QA 验收**：自动按 `正面 → 右侧面` 顺序拼接导出 12 秒级成片，输出 V1.1 JSON 契约，并由独立脚本调用 `ffprobe` 回读核验全部 10 项验收指标。

> 已在 **Redmi K40 Pro（高通骁龙 888 `SM8350` / Android 14）** 实测跑通：`79.4 FPS`（`P50 = 11.79 ms`、`P95 = 13.69 ms`），成片 `11.867s`，独立 QA **`10/10 PASS`**。完整实测与排错记录见 [DELIVERY_REPORT.md](./DELIVERY_REPORT.md)。

---

## 一、目录结构

```text
filming_robot_edge/
├── edge/
│   ├── edge_pipeline.py    # 跑在手机端侧：S1 向量化跟踪 + 拉普拉斯清晰度 + 滑窗选段 + ffmpeg 剪辑 + V1.1 契约
│   ├── qa_validator.py     # 跑在手机端侧：10 项独立 QA 验收脚本（基于 ffprobe 回读解码校验）
│   └── termux_setup.sh     # 手机端 Termux 换清华源、装依赖、配 USB-SSH 脚本（init-phone 自动生成）
├── host/
│   ├── phone_runner.py     # 电脑端总控：初始化手机、部署代码、端侧测速、拉取成片与 QA 报告
│   └── live_viewfinder.py  # 电脑端实时绿框取景器（预览跳绿框，按空格开拍绿框消失并录干净 MP4）
├── DELIVERY_REPORT.md      # 首轮真机实测结果与真实故障排错记录
└── .gitignore              # 忽略 keys/ 私钥与 runs/ 大视频，提交 Git 仓库前无需手动清理
```

---

## 二、队友新电脑 3 分钟上手步骤（Windows 10/11）

### 前置条件
* **电脑端**：Windows 10/11（自带 `ssh`/`scp`），已装 **Python 3.10+**；
* **手机端**：Android 12+ 手机（需高通芯片测端侧），打开 **开发者选项 → USB 调试**，已安装 **Termux**（F-Droid 版），USB 数据线连电脑并点击“允许 USB 调试”。

### 第 1 步：安装电脑端依赖（仅 2 行）

```powershell
# 1. 安装 scrcpy（内置 adb，用于 USB 调试与摄像头 H.264 实时流；装完重开一下终端生效）
winget install --id Genymobile.scrcpy --exact

# 2. 安装实时取景器依赖（若只跑 phone_runner.py 无需执行此行）
python -m pip install opencv-python av
```

### 第 2 步：一键初始化手机 Termux（每台新手机只需做 1 次）

在项目根目录打开 PowerShell：

```powershell
# 自动为你本机生成临时 SSH 密钥并推送定制好的 termux_setup.sh 到手机下载目录
python host/phone_runner.py init-phone
```

然后打开手机上的 **`Termux`** App（手机保持联网），依次执行：

```bash
termux-setup-storage                  # 若弹出文件权限弹窗请点允许；已有权限输 y 回车
bash /sdcard/Download/termux_setup.sh # 自动切清华源装 openssh/python/numpy/ffmpeg 并启动 sshd
```

看到 **`READY! Termux sshd is running on port 8022.`** 即初始化完成。

### 第 3 步：部署端侧代码并跑芯片首测

```powershell
# 验证设备信息与 USB-SSH 连通性
python host/phone_runner.py info
python host/phone_runner.py check-ssh

# 将 edge/ 脚本部署到手机 ~/filming_robot_edge/
python host/phone_runner.py deploy

# 跑 5 秒后置主摄真实芯片测速
python host/phone_runner.py bench --seconds 5
```

### 第 4 步：开始拍商品盒（两种方式任选）

#### 方式 A（推荐）：实时绿框交互取景器 + 自动出片验收

```powershell
python host/live_viewfinder.py --task-id box02 --face both --auto-produce
```

* **预览态**：实时显示绿色跟踪框、中心红点、60% 居中框与清晰度（按 `R` 自动重锁，或鼠标直接框选目标）；
* **按 `空格 (SPACE)` 开始录正面**：绿框与文字立即隐藏，录制 100% 干净原片（建议录 ≥ 7 秒）；
* **再按 `空格` 停止**：自动保存正面，绿框恢复并切换至 `NEXT:SIDE`；
* **将商品盒旋转 90°**，再按 `空格` 录侧面、再按 `空格` 停止；
* **按 `Q` 或 `ESC` 关窗**：因带 `--auto-produce`，自动推回手机端侧完成跟踪、剪出 12 秒成片并跑 10 项 QA 验收，成品自动拉回 `runs/box02/`！

#### 方式 B（备用）：定长 7 秒免交互录剪（不依赖 OpenCV/PyAV）

```powershell
python host/phone_runner.py capture --task-id box02 --face front --seconds 7
python host/phone_runner.py capture --task-id box02 --face side --seconds 7
python host/phone_runner.py produce --task-id box02 --clip-seconds 6.0
```

---

## 三、给视觉组 & 云台控制组的接口说明（方便跨模块联调）

1. **契约与 QA 对齐（对接 5.2 / 5.1）**：
   每次 `produce` 都会在 `runs/<task_id>/` 下生成：
   * `final_<task_id>.mp4`：12 秒级 `1280×720 H.264 30fps` 干净成片；
   * `contract_<task_id>.json`：V1.1 契约，含 `task_id`、`device_info`（型号/SoC/Android/温升）、`benchmark_summary`（均值/P50/P95/FPS）、`tracking_summary`、`edit_manifest`（`clip_id/face/source_file/start_s/end_s/selection_reason`）与 `final_output`；
   * `qa_report_<task_id>.json`：10 项独立 QA 核查明细。
2. **替换视觉模型（对接 7.1 视觉组）**：
   当前端侧在 `edge/edge_pipeline.py` 的 `FastS1Tracker.update(gray)` 中运行纯 `numpy` 向量化 NCC 跟踪器（无需 GPU/神经网络权重）。若接入 NanoDet-Plus / YOLO 模型，仅需替换 `update()` 返回同格式字典：
   ```json
   {"bbox": [x, y, w, h], "center_norm": [cx, cy], "in_center_60": true, "confidence": 0.95, "visible": true, "laplacian_var": 320.5}
   ```
3. **接入云台 / ESP32 控制（对接 6.3 / 5.3 控制组）**：
   `live_viewfinder.py` 与 `edge_pipeline.py` 均输出归一化目标中心偏移量 `dx = cx - 0.5`、`dy = cy - 0.5`（左负右正、上负下正），后续可直接通过局域网 UDP/HTTP 或串口发给 ESP32 执行云台 PID 闭环追拍。

---

## 四、常见问题排查

* **SSH 报 `Connection refused`**：大概率是手机晃动导致 USB 瞬时重连、`adb forward` 断开，或手机重启后 Termux 未开 `sshd`。先确认 `adb devices` 在线，再在手机 Termux 敲一次 `sshd` 即可恢复。
* **Termux 安装报 `429 Too Many Requests`**：已在本项目 `init-phone` 生成的 `termux_setup.sh` 中自动切换为清华国内源（`mirrors.tuna.tsinghua.edu.cn`），直接运行该脚本即可解决。
* **分享代码给队友注意**：如果打包发微信群或推 Git，**请不要打包 `keys/` 和 `runs/`**（`.gitignore` 已自动排除），队友在自己电脑运行一次 `python host/phone_runner.py init-phone` 即可生成专属密钥。
