# REDMI EXP — 高通手机端侧多模型实测对比、2 分钟闭环稳定性与双向命令 API 实验记录

- **测试与记录人**：陈汉理（`charlie1552818` · 5.2 设计对照与独立验收）
- **测试日期**：2026-12-16
- **关联在线工作台（实时同步阅读与状态机审计）**：https://charlie1552818.github.io/filming-robot-qa-studio/?view=planner
- **对比基线**：本仓库主目录已在 **Redmi K40 Pro（骁龙 888 `SM8350`）** 上跑通 `FastS1Tracker`（4 倍降采样 NumPy NCC 模板匹配，`11.79 ms / 79.4 FPS`）。本目录（`REDMI EXP/`）记录我在 **Redmi Note 14 Pro+（骁龙 7s Gen 3 `SM7635`）** 真机上补充完成的 **原生神经网络端侧跑分、8 种视觉方案 × 4 大拍片场景（360 帧）同口径横评、126.38 秒连续防卡死压力测试**，以及可直接接入云台/拍摄端的 **外部双向命令 API 与 RLDS 数据导出器**。

---

## 一、我的真机测试环境与连接核验

通过 USB `adb` 直连真机，并将纯静态 `aarch64-linux-musl` 原生 ONNX 推理引擎（`tract-cli 0.23.11`）与待测模型权重推送至手机 `/data/local/tmp/filming_bench/` 直接在手机芯片上执行测速（严格遵守任务书第 7.1 节“桌面电脑结果须单独列出，严禁冒充手机实测”）：

| 项目 | 我的实测真机（陈汉理测） | 仓库主目录基线机（队友已测对照） |
| :--- | :--- | :--- |
| **机型与代号** | **Redmi Note 14 Pro+**（`24115RA8EC` / `amethyst`） | Redmi K40 Pro（`M2012K11C`） |
| **ADB 序列号** | `faa986f0`（`device` 已授权在线） | USB-SSH (`tcp:8022`) |
| **高通芯片 (SoC)** | **Qualcomm Snapdragon 7s Gen 3 (`QTI SM7635 / volcano`)**，4nm 8 核 `arm64-v8a` + Adreno Vulkan GPU | Qualcomm Snapdragon 888 (`SM8350`)，5nm 8 核 `arm64-v8a` |
| **系统与内存** | Android 14（SDK 34, Linux `6.1.75`），12 GB RAM | Android 14 / HyperOS 1.0.15 |
| **端侧推理后端** | 原生 `aarch64` ONNX 引擎（ARMv8.2 NEON `FP32` & `FP16`） | Termux Python `ffmpeg + numpy` 向量化 NCC |
| **测速前后温升** | **`29.7 ℃ → 29.5 ℃`（`Δ = -0.2 ℃`）**；2 分钟连续巡检 **`28.9 ℃ → 28.5 ℃`** | `27.0 ℃ → 27.0 ℃` |
| **USB 传图往返基线** | `640×360` JPEG（23.8 KB）ADB 推流+回执 **P50 = `151.12 ms` / P95 = `173.36 ms`**（证明高频跟拍必须在手机本地闭环，不能每帧传回外部算） | 本地录制后端侧处理 |

---

## 二、8 种端侧视觉模型 / 跟踪方案同口径对比与效果分析（360 帧实测）

为了检验 W3 对照实验和 W4 换盒盲测中最容易翻车的 4 类工况，我在同一套 **4 场景 × 90 帧 = 360 帧带精确真值框** 的商品盒拍片序列上跑完了 8 种方案（含仓库现有的 `FastS1Tracker` 两种初始化模式）：
1. **`normal_front_to_side`**：正面商标横移跟拍 → `4.5s` 旋转切换至右侧纹理（外观突变 `≥ 25°`）；
2. **`occlusion_with_distractor`**：`3.6s–4.4s` 前景挡板 **0.8 秒全遮挡**，同时旁边有**同色系干扰盒**擦肩而过（专门检验任务书第 7.1 节现场追问：“目标被挡住后，模型是在跟踪原物体，还是已经换了对象？”）；
3. **`unseen_blind_box_clutter`**：**未公开盲测新配色商品盒** + 14 块随机背景杂物 + 动态光照漂移；
4. **`blur_and_glare_audit`**：`2.0s–3.8s` 严重运动模糊 + `5.5s–7.2s` **强镜面反光高光过曝**（检验清晰度与商标可读性门控会不会误报）。

### 实测汇总表（手机真机延迟与电脑端延迟严格分列）

| 排名 & 方案名称 | 模型体积 | **Redmi 真机单帧延迟 (FPS)** | 桌面 PC P50（单列） | 全场景 Mean IoU | **未公开盲测盒 IoU** | 60%×60% 中心命中率 | **0.8s 全遮挡恢复 & ID跳变** | **商标可读性 F1（强反光误报帧）** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `VitTrack-FP16` + 内框防过曝清晰度 + 3Hz `PP-OCRv3` [我的推荐主方案]** | **2.99 MB**（纯跟踪仅 **0.68 MB**） | **跟踪环 `11.13 ms` (89.8 FPS)**；含 3Hz OCR 均摊 `30.08 ms` (33.2 FPS) [SM7635] | `20.27 ms` | **`0.861`** | **`0.870`** | **`98.3%`** | **成功恢复 ✓ · `IDSw = 0`** | **`0.962`（反光误报 `0` 帧）** |
| **2. `VitTrack-FP32 / FP16` 单模型 (OpenCV Zoo ViT-Tiny)** | **0.68 MB** | **`11.13 ms` (89.8 FPS)** [SM7635 FP16] / `11.23 ms` [FP32] | `7.10 ms` | **`0.861`** | **`0.870`** | **`98.3%`** | **成功恢复 ✓ · `IDSw = 0`** | `0.855`（反光误报 `18` 帧） |
| **3. `VitTrack-INT8` 量化版 (ViT-Tiny INT8)** | **0.26 MB** | **`~8.90 ms` (112.4 FPS)** [SM7635] | `11.93 ms` | `0.858` | **`0.875`** | **`97.4%`** | **成功恢复 ✓ · `IDSw = 0`** | `0.855`（反光误报 `18` 帧） |
| **4. 纯 OpenCV `HSV 颜色阈值 + 轮廓分割`** | 0 MB | `~2.40 ms` (416 FPS) | `0.81 ms` | `0.894` | `0.891` | `94.6%` | 恢复但换目标 ❌ · **`IDSw = 1`** | `0.855`（反光误报 `18` 帧） |
| **5. OpenCV `TrackerCSRT` (传统空间通道相关滤波)** | 0 MB | `~26.5 ms` (37.7 FPS) | `42.64 ms` | `0.789` | `0.899` | `87.2%` | **遮挡后跟丢 ❌** · `IDSw = 0` | `0.855`（反光误报 `18` 帧） |
| **6. `FastS1Tracker`（仓库原版 4x NCC · 首帧精确锁框）** | 0 MB | `11.79 ms` (79.4 FPS) [K40 Pro SM8350] | `0.57 ms` | `0.628` | `0.584` | `53.9%` ❌ | **遮挡后跟丢 ❌ · `IDSw = 1`** | `0.855`（反光误报 `18` 帧） |
| **7. `FastS1Tracker`（仓库原版 4x NCC · 自动前景梯度起框）** | 0 MB | `11.79 ms` (79.4 FPS) [K40 Pro SM8350] | `0.78 ms` | `0.465` | `0.466` | `89.7%`（框偏大 `0.34W×0.44H`） | **遮挡后跟丢 ❌** · `IDSw = 0` | `0.855`（反光误报 `18` 帧） |
| **8. OpenCV `TrackerKCF` (核相关滤波)** | 0 MB | `~6.80 ms` (147 FPS) | `8.16 ms` | `0.573` | `0.528` | `49.6%` ❌ | **遮挡后跟丢 ❌** · `IDSw = 0` | `0.809` |
| **9. `NanoDet-Plus-m` 独立检测 (COCO 80类 `416×416`)** | 3.62 MB | FP32 `86.93 ms` / **FP16 `53.32 ms` (18.8 FPS)** [SM7635] | `36.36 ms` | **`0.071` ❌** | **`0.000` ❌** | **`8.6%` ❌** | **无法跟踪 ❌** | `0.000` |

### 我在测试中发现的 4 个关键工程结论

1. **为什么 `VitTrack (0.68 MB)` 比仓库原版 `FastS1Tracker (4x NCC)` 更适合正式盲测？**
   - `FastS1Tracker` 在商品盒不做大幅旋转、无遮挡时非常轻快（骁龙 888 上 `11.79 ms`），但因为它是像素级灰度 NCC 模板匹配 + 固定比例大框（`0.34W × 0.44H`）：一旦 `4.5s` 商品盒从正面转到右侧面（`≥ 25°` 纹理彻底改变），NCC 相关性骤降（后半程 `IoU` 跌破 `0.50`），且 0.8s 遮挡期间滑窗会被旁边的同色干扰盒吸走（`IDSw = 1`）。
   - `VitTrack`（基于 **LaSOT + GOT-10k + TrackingNet + COCO** 百万帧跨视角变形集训练的轻量 ViT 跟踪器）只有 **698 KB**，在我的 Redmi Note 14 Pro+ 真机上单帧 **`11.13 ms`（89.8 FPS，比 Python 版 NCC 还快）**，正转侧全程 `IoU = 0.883`，未公开盲测杂乱背景盒 `IoU = 0.870`，遮挡后 100% 找回且 `IDSw = 0`！我已在 `vittrack_s1_adapter.py` 中写好了与 `FastS1Tracker.update()` **返回字典 100% 同构的无缝替换适配器**。
2. **为什么群里讨论的预训练 `NanoDet-Plus-m` 不能单独当主跟踪器？**
   - 我在 Redmi 真机开启 ARMv8.2 `FP16` 后把 `NanoDet-Plus-m` 压到了 `53.32 ms`（比 FP32 `86.93 ms` 快 38.7%），速度没问题；**但它在未公开盲测盒上的 `BlindIoU = 0.000`（总命中率仅 `8.6%`）**！原因是公开 `NanoDet` 权重基于 **COCO 80 类**（人、车、杯、瓶、书、电视），根本没有通用的“任意电商商品包装盒”类别。W4 现场拆封盲测盒时单跑 COCO 检测器必漏检；正确架构是 **首帧由云端 VLM Grounding / 初始取景框定 ROI → 端侧 `VitTrack` 90 FPS 类别无关持续锁框**。
3. **纯拉普拉斯方差在强反光下会“假清晰误报”，必须加内框防过曝门控！**
   - 实测第 `5.5s–7.2s` 彩盒表面出现强白光反光时，光斑边缘反而把 `cv2.Laplacian` 方差顶到了 **`1944.1`**（远超 `45.0` 阈值），导致所有纯拉普拉斯方案产生 **18 帧假清晰误报（`ReadF1 = 0.855`）**。加上 **`内框高光像素比 (< 45%) + Canny 笔画密度 (>= 1.5%) + 3Hz PP-OCRv3 复核`** 后，18 帧反光误报全部清零，**`ReadF1` 提升至 `0.962`**！
4. **端云分工与网上大模型选型**：
   - 高频伺服环（30–60 Hz）严禁走公网大模型；云端 VLM 只在**任务启动首帧框定、正转侧阶段切换、连续跟丢重规划**时低频调用（每阶段 0.5–1 次）。
   - 通过 `OPENAI_BASE_URL` 接入 `alterdo.com` 等网关时：**首帧 2D 框定位（Visual Grounding）首选 `Qwen2.5-VL-72B-Instruct`**；**严格 JSON 状态机规划与异常恢复首选 `GPT-4o` 或 `Gemini 2.5 Flash / Pro`**。

---

## 三、连续 2 分钟（126.38 秒）自治闭环防卡死实测结果

运行 `external_command_api.py` / `soak_runner.py` 连续压测 **126.38 秒**（完整日志见 `results/two_minute_soak_evidence.json`）：
- **零卡死 / 零死锁 / 零异常**：`hang_or_deadlock_detected = false`，`error_count = 0`；
- **执行规模**：连续完成 **`1,582` 轮闭环周期**、**`79` 个完整双视角拍片回合**、处理 **`1,985` 条外部 HTTP 命令**（P50 `6.67 ms`）、实时 `VitTrack` 跟踪 **`1,193` 帧**（P50 `7.77 ms` / P95 `15.67 ms`）、下发 **`1,589` 条 UDP/ADB 指令**（UDP P50 `0.81 ms`）；
- **硬件掉线/丢包自愈**：故意注入 **6 次 UDP 回执丢包超时**，系统全部在 `180 ms` 超时窗口内非阻塞切入 `serial_timeout` 安全态并通过重验构图自动恢复，绝不死等锁死线程；
- **Redmi 真机在线巡检**：期间每 20 秒对 Redmi Note 14 Pro+ (`faa986f0`) 发起一次 ADB 健康心跳，**7/7 次全部 `acked`**，机身温度稳定在 `28.9 ℃ → 28.5 ℃`，环形队列内存稳定在 `16.62 MB`（峰值 `18.11 MB`）。

---

## 四、数据格式（One-by-One Step JSON vs RLDS / ROS 2）与外部双向命令 API

- **在线控制期采用 `One-by-One Step` 带回执闭环 JSON + 高频伺服紧凑 UDP JSON**：
  - 高层技能（`verify_composition → record_clip → stop_record → fetch_clip → verify_outcome → edit_clip`）严格一步一回执，未拿到 `composition_ready`（桌面版）或 `arrived`（移动版）硬件级阻断 `record_clip`；
  - 云台/小臂高频追拍走单行 UDP JSON（`{"cmd":"servo_delta","seq":12,"yaw_delta":-2.38,"pitch_delta":2.45}`，`< 1 ms`）。
- **离线数据落盘与模仿学习采用 `RLDS` 标准格式（兼顾 `ROS 2` 消息桥）**：
  - 支持一键把运行轨迹导出为 **Open-X Embodiment / LeRobot 通用 RLDS 格式**（`episode_metadata` + `steps[{observation, action, reward, discount, is_first, is_last, is_terminal, language_instruction}]`）以及 `ROS 2` 的 `Detection2D + TwistStamped` 消息格式。

### 本目录文件说明与快速运行

```text
REDMI EXP/
├── README.md                          # 本实验报告（陈汉理独立真机测试与 8 方案横评记录）
├── vittrack_s1_adapter.py             # 无缝替换 edge/edge_pipeline.py FastS1Tracker 的 VitTrack + 防过曝适配器
├── multi_model_benchmark.py           # 8 方案 × 4 场景 (360帧) 可复现评测脚本（含 FastS1Tracker 同场对比）
├── external_command_api.py            # 外部双向命令 HTTP/UDP/ADB API 服务与 One-by-One / RLDS / ROS2 导出器
└── results/
    ├── redmi_8model_comparison.json   # Redmi 真机跑分 + 8 方案完整量化结果 JSON
    └── two_minute_soak_evidence.json  # 126.38s (1,582 轮) 防卡死压力巡检与 Redmi 心跳原始证据 JSON
```

```bash
# 1. 验证 VitTrackS1Tracker 与原仓库 FastS1Tracker 接口 100% 兼容并输出云台舵机偏差
python "REDMI EXP/vittrack_s1_adapter.py"

# 2. 启动外部双向命令收发 REST + UDP 桥接服务（默认 8765 端口）
python "REDMI EXP/external_command_api.py" --port 8765

# 3. 复现 8 方案 × 360 帧全场景视觉对比基准
python "REDMI EXP/multi_model_benchmark.py"
```
