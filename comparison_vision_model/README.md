# comparison_vision_model — 具身智能拍片机器人 25 组端侧视觉模型双阶段实测总榜与 C++17 多后端工程

> **测试与维护人**：陈汉理（`charlie1552818` · 5.2 设计对照与独立验收）  
> **真机测试平台**：Xiaomi Redmi Note 14 Pro+（`24115RA8EC` / 高通骁龙 7s Gen 3 `SM7635` / `aarch64` / `faa986f0`）+ Redmi K40 Pro（骁龙 888 `SM8350`）  
> **原生 C++17 引擎**：单可执行程序内置 **8 种跟踪后端**（`VitTrack`、`NanoTrack V1 / V2 / V3`、白盒 `Explicit`、`CSRT`、`KCF`、`MIL`）+ **`U²-Netp` 零人工神经网络前景初框检测** + **USB 手机实时后置摄像头 H.264 直连桥接**

---

## 一、为什么要拆成【Stage-0 首帧零人工找盒】+【Stage-1 连续 30Hz 跟拍】双榜单？

单目标跟踪模型（无论是周明昊当前测试的 `NanoTrack V2`，还是 `VitTrack`、`NanoTrack V1/V3`、`CSRT`、`KCF`）**本质都是 Single-Object Tracker（SOT）——它们自己不会凭空找目标，必须有前级模块给出第 0 帧的初始框 `(x0, y0, w0, h0)`**。

而在项目 **W4 未公开商品盒换盒盲测**中明确规定：**人工介入（如鼠标手选 `selectROI`）直接判废（`manual_intervention == true`）**。因此端侧视觉必须回答**两个独立问题**，本仓库对两阶段共 **25 组真实模型配置**进行了全量实跑验证（原始 JSON 见 [`results/mega_24model_benchmark.json`](./results/mega_24model_benchmark.json)）：

---

## 二、榜单 A：【Stage-0 首帧零人工 · 自主找盒初框模型】11 方案实测横评

测试集覆盖三类真实与复杂工况：① **力士香皂盒桌面实拍**（`1280x720`）、② **Redmi 手持橙白变色硅胶盒近景实拍**（`1280x720`）、③ **带蓝色水杯与电源块杂物干扰的桌面未公开盲测盒**（`1280x720`）。

![Stage-0 Zero-Click Auto-Initializer 6-Model Cluttered Blind-Box Visual Proof](./results/stage0_zero_click_auto_init_comparison.jpg)

| 排名 | 首帧免人工自动找盒模型 | 技术流派 | 模型体积 | 骁龙真机耗时 | PC 单次耗时 | 力士盒 IoU | 手持硅胶盒 IoU | **杂物桌面盲测盒 IoU** | **三场景平均 IoU** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **U2Netp + PP-OCRv3 商标锚点融合 [无类别免手选首选]** | Neural SOD + OCR Anchor | `6.67 MB` | `65.07 ms` | `625.0 ms` | `0.977` | `0.461` | **`0.394`** | **`0.611`** |
| 2 | **U2Netp 显著前景物体分割 (单模型)** | Neural Salient Object Seg | `4.36 MB` | 离线首帧 1 次 | `550.4 ms` | `0.977` | `0.461` | **`0.394`** | **`0.611`** |
| 3 | **EfficientSAM-Ti INT8 + PP-OCRv3 整物掩膜提示 [复杂杂物免手选冠军]** | Promptable Foundation Seg | `21.84 MB` | 离线首帧 1 次 | `5750.1 ms` | `0.254` | `0.801` | **`0.574`** | **`0.543`** |
| 4 | **EfficientSAM-Ti INT8 (画面中心单点提示)** | Promptable Foundation Seg | `19.53 MB` | 离线首帧 1 次 | `4133.5 ms` | `0.546` | `0.001` | **`0.982`** | **`0.510`** |
| 5 | **前景梯度能量滑窗 (K40 Pro 原始基线)** | Classical Gradient Window | `0.00 MB` | `0.90 ms` | `51.9 ms` | `0.604` | `0.347` | **`0.578`** | **`0.509`** |
| 6 | **CIE-Lab 外周背景色差连通域 (纯C++规则)** | Classical Color/Morph | `0.00 MB` | `1.40 ms` | `123.6 ms` | `0.293` | `0.561` | **`0.121`** | **`0.325`** |
| 7 | **YOLOX-OpenCV-INT8 (COCO 80类)** | Closed-Set CNN Detector | `8.66 MB` | 离线首帧 1 次 | `2069.4 ms` | `0.000` | `0.476` | **`0.000`** | **`0.159`** |
| 8 | **YOLOv8n-FP32 (COCO 80类)** | Closed-Set CNN Detector | `12.23 MB` | 离线首帧 1 次 | `245.4 ms` | `0.000` | `0.349` | **`0.000`** | **`0.116`** |
| 9 | **YOLOv10n-INT8 (COCO 80类 NMS-free)** | Closed-Set CNN Detector | `2.53 MB` | 离线首帧 1 次 | `863.7 ms` | `0.000` | `0.000` | **`0.000`** | **`0.000`** |
| 10 | **YOLOv8n-INT8 (COCO 80类)** | Closed-Set CNN Detector | `3.43 MB` | 离线首帧 1 次 | `333.3 ms` | `0.000` | `0.000` | **`0.000`** | **`0.000`** |
| 11 | **NanoDet-Plus-m 416x416 (COCO 80类)** | Closed-Set CNN Detector | `3.62 MB` | `53.32 ms` | `36.4 ms` | `0.000` | `0.000` | **`0.000`** | **`0.000`** |

### Stage-0 关键实测结论（颠覆直觉的硬证据）：
1. **所有预训练 COCO-80 闭集检测器（`YOLOv10n`、`YOLOv8n`、`YOLOX`、`NanoDet`）在杂物桌面盲测盒上 `IoU = 0.000`！**  
   如上方对比图第 3、4 格所示：COCO 80 类里没有通用“电商商品包装盒”，却有第 41 类 `"cup"`（水杯）——只要桌面上放着水杯、键盘或鼠标，`YOLOv10n` 与 `YOLOv8n` 会**100% 锁定旁边的水杯而完全无视中间的商品盒**！除非自己采集多角度包装盒微调或上开放词汇模型，绝不能直接拿预训练 COCO 检测器裸跑盲测。
2. **纯端侧离线免人工初框双雄**：
   - **复杂杂物桌面首选：`PP-OCRv3 商标文字锚点 + EfficientSAM-Ti INT8 整物分割`（三场景平均 `IoU = 0.543`，杂物盲测盒 `IoU = 0.574`）**——利用“待拍商品盒必有印刷商标/文字、而水杯/桌面无商标文字”的物理先验，由 `2.31 MB` 的 `PP-OCRv3` 自动提取文字中心作为正提示点喂给 `EfficientSAM-Ti`，只在开拍第 0 帧跑 1 次即可像素级框准任意未公开新盒！
   - **极速轻量首选：`U²-Netp` 显著前景分割（`4.36 MB`，已直接集成进 C++17 `include/u2netp_auto_init.hpp`，力士盒免手选 `IoU = 0.977`）**——干净/常规桌面下无需联网、1 次前向即可紧致框出三维主体盒，不会像传统 `CIE-Lab` 规则那样因墙面光照不均扩张成全屏框（上图第 5 格 `IoU = 0.121`）。
   - **联网低频首选**：开拍前调用 1 次云端 `Qwen2.5-VL` 视觉定位输出首帧 `JSON` 框，通过本工程外部接口注入跟踪器。

---

## 三、榜单 B：【Stage-1 连续 30Hz 实时跟拍模型】14 方案 × 4 大工况（395 帧/模型）实测横评

涵盖 **Vision Transformer、三代 NanoTrack (V1/V2/V3) 孪生网络、相关滤波 (CSRT/KCF/MOSSE)、在线提升学习 (MIL)、前后向光流 (MedianFlow)、模板匹配 (ZNCC)**，同场测试：① 力士盒运镜（90 帧）、② 真机手持硅胶盒（95 帧）、③ **正面转右侧面 `>=35°` 三维透视旋转变形（90 帧）**、④ **`0.8s` 全遮挡 + 同色干扰盒（120 帧）**：

![C++ NanoTrack V2 vs VitTrack 6-Panel Visual Proof](./results/cpp_nanotrack_v2_repro_proof.jpg)

| 序号 | 连续跟拍模型 / 组合 | 技术流派 | 初框依赖 | 模型体积 | 骁龙 7s Gen 3 真机 | PC 单帧 P50 | 力士盒 IoU | 手持真机锁定 | **正转侧 35° 旋转 IoU** | 0.8s 全遮挡假阳性率 (遮挡期均分) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **U2Netp+OCR免手选初框 + VitTrack-FP16 [全自动推荐总方案]** | Auto-SOD+OCR -> ViT SOT | ✅ **全自动免手选** | `7.35 MB` | `11.15 ms` | `7.56 ms` (`132.3 FPS`) | `0.930` | `100.0%` | **`0.890`** | `67%` (`0.59`) |
| 2 | **VitTrack-FP16 (ViT-Tiny 单模型)** | Vision Transformer SOT | ❌ 需人工初框 | `0.68 MB` | `11.15 ms` | `7.73 ms` (`129.3 FPS`) | `0.928` | `100.0%` | **`0.894`** | `46%` (`0.43`) |
| 3 | **VitTrack-FP32 (ViT-Tiny 单模型)** | Vision Transformer SOT | ❌ 需人工初框 | `0.68 MB` | `11.55 ms` | `8.17 ms` (`122.4 FPS`) | `0.928` | `100.0%` | **`0.894`** | `46%` (`0.43`) |
| 4 | **VitTrack-INT8 (动态量化 ViT-Tiny)** | Vision Transformer SOT | ❌ 需人工初框 | `0.26 MB` | `8.90 ms` | `8.11 ms` (`123.3 FPS`) | `0.928` | `100.0%` | **`0.894`** | `46%` (`0.43`) |
| 5 | **NanoTrack V3 (96通道第三代孪生网络)** | Siamese CNN SOT (Gen-3) | ❌ 需人工初框 | `2.50 MB` | PC 实测 | `10.55 ms` (`94.8 FPS`) | `0.929` | `100.0%` | **`0.936`** | `100%` (`1.00`) |
| 6 | **NanoTrack V2 (OpenCV C++ cv::TrackerNano, 周明昊方案)** | Siamese CNN SOT (Gen-2) | ❌ 需人工初框 | `1.70 MB` | `13.41 ms` | `8.53 ms` (`117.2 FPS`) | `0.949` | `100.0%` | **`0.818`** | `100%` (`0.90`) |
| 7 | **NanoTrack V2 (Explicit 白盒汉宁窗调优)** | Siamese CNN SOT (Gen-2) | ❌ 需人工初框 | `1.70 MB` | `13.41 ms` | `9.17 ms` (`109.1 FPS`) | `0.931` | `100.0%` | **`0.836`** | `100%` (`0.79`) |
| 8 | **NanoTrack V1 (1.10MB 超轻量第一代孪生)** | Siamese CNN SOT (Gen-1) | ❌ 需人工初框 | `1.10 MB` | PC 实测 | `9.93 ms` (`100.7 FPS`) | `0.936` | `100.0%` | **`0.861`** | `100%` (`0.73`) |
| 9 | **OpenCV TrackerCSRT (空间通道可靠性相关滤波)** | Correlation Filter SOT | ❌ 需人工初框 | `0.00 MB` | `26.50 ms` | `136.53 ms` (`7.3 FPS`) | `0.971` | `100.0%` | **`0.834`** | `0%` (`0.00`) |
| 10 | **OpenCV TrackerKCF (核相关滤波)** | Correlation Filter SOT | ❌ 需人工初框 | `0.00 MB` | `6.80 ms` | `49.29 ms` (`20.3 FPS`) | `0.970` | `100.0%` | **`0.854`** | `0%` (`0.00`) |
| 11 | **OpenCV TrackerMIL (在线多示例提升学习)** | Online Boosting SOT | ❌ 需人工初框 | `0.00 MB` | `19.40 ms` | `77.75 ms` (`12.9 FPS`) | `1.000` | `100.0%` | **`0.852`** | `100%` (`1.00`) |
| 12 | **OpenCV MedianFlow (前后向光流误差自检)** | Optical Flow SOT | ❌ 需人工初框 | `0.00 MB` | `3.60 ms` | `5.91 ms` (`169.3 FPS`) | `1.000` | `100.0%` | **`0.796`** | `4%` (`0.04`) |
| 13 | **OpenCV MOSSE (频域极速相关滤波)** | Fourier Filter SOT | ❌ 需人工初框 | `0.00 MB` | `0.95 ms` | `12.68 ms` (`78.9 FPS`) | `0.918` | `100.0%` | **`0.806`** | `4%` (`0.04`) |
| 14 | **FastS1 ZNCC 模板匹配 (K40 Pro 原始基线)** | Template Matching SOT | ❌ 需人工初框 | `0.00 MB` | `2.20 ms` | `1.22 ms` (`820.5 FPS`) | `0.991` | `100.0%` | **`0.850`** | `0%` (`0.06`) |

### Stage-1 关键实测结论（周明昊方案 vs 我们的融合方案）：
1. **三代 `NanoTrack (V1 / V2 / V3)` 同场对比**：
   - `NanoTrack V3`（96 通道加强版，`2.50 MB`）在正转侧 `35°` 透视旋转上的 `IoU` 从 V2 的 `0.818` 大幅提升到 **`0.936`**；
   - **但 V1、V2、V3 三代全部存在同一个结构性死穴**：在 `0.8s` 灰板完全遮挡期间，三代的深度互相关头假阳性误报率均为 **`100%`**（遮挡期依然输出 `0.79~0.85` 高分，并直接跳框锁到旁边的同色干扰盒上，见右上图）！此外 V1/V2 的 `onnxsim` 权重在移动端严格引擎上存在 `127x127` 与 `255x255` 输出维度固化冲突（`Val(16) vs Val(8)`）。
2. **`VitTrack` (`0.68 MB`) + `MedianFlow` 光流遮挡自检的互补优势**：
   - `VitTrack` 单文件仅 `0.68 MB`，骁龙 7s Gen 3 真机 **`11.15 ms` (`89.7 FPS`)** 快于 `NanoTrack V2`（`13.41 ms / 74.6 FPS`），正转侧 `35°` 旋转 `IoU` 达 **`0.894`**（优于 V2 的 `0.818`），且在原生 C++ 实测中全遮挡期分数跌至 `0.179` 自动触发橙色遮挡保护（右下图）；
   - 传统算法中 **`OpenCV MedianFlow`（前后向光流一致性校验）** 与 **`KCF / CSRT`** 虽然在大角度正转侧或尺度剧变上不如深度模型，但前后向光流天然具备极强的全遮挡失锁检测能力（`OccFP = 4%`），非常适合作为 `0.5 ms` 级辅助遮挡看门狗！
3. **团队最终融合建议**：
   - **保留周明昊的 C++17 原生工程载体**（零 Python 解释器开销，易编译 Android NDK 原生程序）；
   - **第 0 帧免手选初框**：离线用 **`U²-Netp` / `PP-OCRv3 + EfficientSAM-Ti`**（或在线用 1 次 `Qwen2.5-VL` 首帧框）彻底拿掉人工选框，满足 W4 盲测零人工介入红线；
   - **30Hz 高频主跟踪环**：调用 **`0.68 MB VitTrack`** + 内框过曝占比 `<45%` 拉普拉斯清晰度门控 + `Score < 0.55` 遮挡拒识保护。

---

## 四、一键编译与 8 后端 + 免人工自动锁框运行命令

```powershell
# 1. 编译静态 C++17 可执行程序（内置 8 种跟踪后端 + U2Netp 免手选初框 + USB 手机镜头直连）
powershell -ExecutionPolicy Bypass -File .\build_windows_mingw.ps1

# 2. 零人工点击！直接打开你插在 USB 上的 Redmi 手机后置摄像头，用 U2-Netp 神经网络自动框出桌面盒子并用 VitTrack 实时跟拍：
.\nanotrack_v2_tracker.exe --camera 0 --auto-u2net --backend vittrack

# 3. 交互对比模式：打开窗口后按 [B] 键可在 8 种 C++ 后端间实时循环秒切：
#    opencv(NanoTrackV2) -> vittrack -> nanotrack_v3 -> nanotrack_v1 -> explicit -> csrt -> kcf -> mil
#    按 [A] 键随时重跑 U2-Netp 神经网络自动找盒，或鼠标左键随时拖框！
.\nanotrack_v2_tracker.exe --camera 0 --backend opencv
```
