# comparison_vision_model — 具身智能拍片机器人 25 组端侧视觉模型真机全量实测总榜与 C++17 / Android ARM64 双端工程

> **测试与维护人**：陈汉理（`charlie1552818` · 5.2 设计对照与独立验收）  
> **真机实测平台**：Xiaomi Redmi Note 14 Pro+（`24115RA8EC` / 高通骁龙 7s Gen 3 `SM7635` / `aarch64` / `faa986f0`，测试全程机身 `29.2 °C → 29.0 °C`）+ Redmi K40 Pro（骁龙 888 `SM8350`）  
> **双端原生可执行引擎**：  
> 1. **桌面/联调端 C++17 引擎**（[`src/main.cpp`](./src/main.cpp)）：单程序内置 **8 种跟踪后端** + **`U²-Netp` 零人工初框检测** + **USB 手机实时后置摄像头 H.264 直连桥接**；  
> 2. **手机芯片端独立原生 `aarch64` 引擎**（[`android_arm64/feichu_phone_tracker_arm64.rs`](./android_arm64/feichu_phone_tracker_arm64.rs)）：零 PC 参与，直接在手机 `/data/local/tmp/filming_bench/` 内独立完成 **`U²-Netp` 免手选自动找目标 + `VitTrack` / 原生快速环多帧连续跟踪 + 防过曝清晰度门控 + UDP 云台偏角输出**！

---

## 一、手机端原生 `aarch64` 独立部署与实时后置镜头实测（`CATES FC-991CN+`）

直接将 Redmi Note 14 Pro+ 后置摄像头实时对准桌面实物（`CATES FC-991CN+ 中文版` 科学计算器，`1280×720@30fps` 连续采集 120 帧高清流），同时完成 **① 手机芯片内独立原生 `aarch64` 运行** 与 **② 8 种 C++17 跟踪后端 + 11 种首帧检测器同场实测**（原始报告见 [`results/on_phone_arm64_report.json`](./results/on_phone_arm64_report.json)、[`results/redmi_live_phone_test_report.json`](./results/redmi_live_phone_test_report.json)）：

![Redmi Note 14 Pro+ Native ARM64 & Live 120-Frame Camera 6-Panel Proof](./results/redmi_live_phone_test_proof.jpg)

### 真机实时镜头三大硬核实测发现：
1. **手机芯片端独立原生 `aarch64` 全自主闭环跑通（彻底补齐“手机端部署 + 自主检测目标”两块空白）**：
   - 交叉编译零外部依赖静态原生程序 `feichu_phone_tracker_arm64` 推送至手机 `/data/local/tmp/filming_bench/` 直接运行（`uname -m = aarch64`, `ro.soc.model = SM7635`）：
   - **手机端 Stage-0 零人工找框**：手机本地跑 `U²-Netp`（`4.36 MB`），免手选自动输出初框 `(180, 144, 568, 576)`，与真实机身边界 `(184, 146, 556, 574)` **交并比高达 `IoU = 0.968`**（PC C++ 端全精度形态学闭运算下 **`IoU = 0.9965`**）；`PP-OCRv3`（骁龙 FP16 仅 **`57.46 ms`**）同时精准框出面板 `10` 处印刷与液晶文字锚点（上图第 2 格）！
   - **手机端 Stage-1 连续跟拍**：由手机自检初框直接驱动 `0.68 MB VitTrack` 在骁龙 7s Gen 3 上连续跟拍，全程置信度稳定在 **`0.900 ~ 0.910`**、**`IoU = 0.978`**、中心 `60%×60%` 构图区命中率 **`100%`**；同进程纯 `aarch64` 寄存器快速跟踪环中位耗时仅 **`5.38 ms` (`185.9 FPS`, `ZNCC = 0.999`)**！
2. **近景微距拍摄下传统相关滤波（`KCF / CSRT`）的 FFT 耗时爆炸陷阱**：
   - 当商品/目标在 `1280×720` 特写构图中占比较大（如本次实拍框 `557×573`）时，传统 `KCF` 与 `CSRT` 的二维 FFT 窗口随目标像素面积线性膨胀，实测单帧耗时飙升至 **`KCF = 610.75 ms` (`1.6 FPS`)**、**`CSRT = 274.79 ms` (`3.6 FPS`)**！
   - 相反，固定输入分辨率的深度网络（`VitTrack` `128/256`、`NanoTrack V1/V2/V3` `127/255`）无论目标离镜头多近，在骁龙 7s Gen 3 真机单核上始终恒定在 **`8.59 ~ 16.63 ms` (`60 ~ 116 FPS`)**！
3. **预训练 `COCO-80` 检测器在未知实物上的语义错配再次实锤**：
   - 如上图第 3 格所示：`COCO-80` 没有“计算器”或“商品包装盒”类别，`YOLOv10n`（骁龙 FP16 `237.16 ms`）与 `YOLOv8n`（骁龙 FP16 `255.91 ms`）将其强行误判为 `'cell phone'`；一旦拍摄台旁同时放着手机或水杯，闭集检测器就会发生致命抢框。

---

## 二、榜单 A：【Stage-0 首帧零人工 · 自主找盒初框模型】11 方案真机全量实测榜

全部 11 组方案均已完成 **骁龙 7s Gen 3 (`SM7635`) 真机单核实测**（完整原始数据见 [`results/redmi_sm7635_full_onnx_bench.json`](./results/redmi_sm7635_full_onnx_bench.json) 与 [`results/mega_24model_benchmark.json`](./results/mega_24model_benchmark.json)）：

![Stage-0 Zero-Click Auto-Initializer 6-Model Cluttered Blind-Box Visual Proof](./results/stage0_zero_click_auto_init_comparison.jpg)

| 排名 | 首帧免人工自动找盒模型 | 技术流派 | 模型体积 | **骁龙 7s Gen 3 真机单次** | PC 单次耗时 | 力士盒 IoU | 手持硅胶盒 IoU | **杂物桌面盲测盒 IoU** | **实时计算器 IoU** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **U2Netp + PP-OCRv3 商标锚点融合 [无类别免手选首选]** | Neural SOD + OCR Anchor | `6.67 MB` | **`1074.3 ms`** (`1.02s + 57.5ms` FP16) | `625.0 ms` | `0.977` | `0.461` | **`0.394`** | **`0.997`** |
| 2 | **U2Netp 显著前景物体分割 (单模型)** | Neural Salient Object Seg | `4.36 MB` | **`1016.9 ms`** (FP16) / `1633.6 ms` (FP32) | `550.4 ms` | `0.977` | `0.461` | **`0.394`** | **`0.997`** |
| 3 | **EfficientSAM-Ti INT8 + PP-OCRv3 整物掩膜提示 [复杂杂物冠军]** | Promptable Foundation Seg | `21.84 MB` | **`15803.4 ms`** (`15.8s` 单核冷启较慢) | `5750.1 ms` | `0.254` | `0.801` | **`0.574`** | `0.892` |
| 4 | **EfficientSAM-Ti INT8 (画面中心单点提示)** | Promptable Foundation Seg | `19.53 MB` | **`15746.0 ms`** (`15.7s`) | `4133.5 ms` | `0.546` | `0.001` | **`0.982`** | `0.915` |
| 5 | **前景梯度能量滑窗 (K40 Pro 原始基线)** | Classical Gradient Window | `0.00 MB` | **`0.90 ms`** | `51.9 ms` | `0.604` | `0.347` | **`0.578`** | `0.521` |
| 6 | **CIE-Lab 外周背景色差连通域 (纯C++规则)** | Classical Color/Morph | `0.00 MB` | **`1.40 ms`** | `123.6 ms` | `0.293` | `0.561` | **`0.121`** | `0.614` |
| 7 | **YOLOX-OpenCV (COCO 80类)** | Closed-Set CNN Detector | `8.66 MB` | **`494.9 ms`** (FP16) / `976.8 ms` (FP32) | `2069.4 ms` | `0.000` | `0.476` | **`0.000`** | 误判类别 |
| 8 | **YOLOv8n-FP32 / FP16 (COCO 80类)** | Closed-Set CNN Detector | `12.23 MB` | **`255.9 ms`** (FP16) / `421.8 ms` (FP32) | `245.4 ms` | `0.000` | `0.349` | **`0.000`** | 误判 `cell phone` |
| 9 | **YOLOv10n NMS-free (COCO 80类)** | Closed-Set CNN Detector | `2.53~4.52 MB` | **`237.2 ms`** (FP16) / `467.2 ms` (INT8) | `863.7 ms` | `0.000` | `0.000` | **`0.000`** | 误判 `cell phone` |
| 10 | **YOLOv8n-INT8 QDQ (COCO 80类)** | Closed-Set CNN Detector | `3.43 MB` | **`595.9 ms`** (QDQ 单核) | `333.3 ms` | `0.000` | `0.000` | **`0.000`** | 误判 `cell phone` |
| 11 | **NanoDet-Plus-m 416x416 (COCO 80类)** | Closed-Set CNN Detector | `3.62 MB` | **`53.59 ms`** (FP16) / `85.41 ms` (FP32) | `36.4 ms` | `0.000` | `0.000` | **`0.000`** | `0.000` |

> **Stage-0 骁龙真机选型定论**：`EfficientSAM-Ti` 虽然分割精度高，但在手机 CPU 单核冷启动需 `15.75 s`；而 **`U²-Netp (4.36 MB)` 在骁龙 7s Gen 3 上开 FP16 仅需 `1.02 s`（快 `15.5` 倍！），搭配 `57.46 ms` 的 `PP-OCRv3` 商标文字校验，1 秒内即可离线完成任意盲测新盒的零人工像素级起框！**

---

## 三、榜单 B：【Stage-1 连续 30Hz 实时跟拍模型】14 方案 × 5 大工况（515 帧/模型）真机全量实测榜

全部 14 组连续跟拍方案均已补齐 **骁龙 7s Gen 3 (`SM7635`) 真机实测延迟** 与 **实时手机后置摄像头（120 帧）跟拍 `IoU`**：

![C++ NanoTrack V2 vs VitTrack 6-Panel Visual Proof](./results/cpp_nanotrack_v2_repro_proof.jpg)

| 序号 | 连续跟拍模型 / 组合 | 技术流派 | 初框依赖 | 模型体积 | **骁龙 7s Gen 3 真机单核** | PC 单帧 P50 | 力士盒 IoU | **实时手机镜头 IoU** | **正转侧 35° 旋转 IoU** | 0.8s 全遮挡假阳性率 (遮挡均分) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **U2Netp+OCR免手选初框 + VitTrack-FP16 [全自动推荐总方案]** | Auto-SOD+OCR -> ViT SOT | ✅ **全自动免手选** | `7.35 MB` | **`11.99 ms`** (`83.4 FPS`) | `7.56 ms` | `0.930` | **`0.978`** (手机ARM64) | **`0.890`** | `67%` (`0.59`) |
| 2 | **VitTrack-FP16 (ViT-Tiny 单模型)** | Vision Transformer SOT | ❌ 需人工初框 | `0.68 MB` | **`11.99 ms`** (`83.4 FPS`) | `7.73 ms` | `0.928` | **`0.978`** (手机ARM64) | **`0.894`** | **`46%` (`0.43`)** |
| 3 | **VitTrack-FP32 (ViT-Tiny 单模型)** | Vision Transformer SOT | ❌ 需人工初框 | `0.68 MB` | **`12.32 ms`** (`81.2 FPS`) | `8.17 ms` | `0.928` | **`0.843`** (C++默认) | **`0.894`** | **`46%` (`0.43`)** |
| 4 | **VitTrack-INT8 (动态量化 ViT-Tiny)** | Vision Transformer SOT | ❌ 需人工初框 | `0.26 MB` | **`8.90 ms`** (`112.4 FPS`) | `8.11 ms` | `0.928` | **`0.843`** | **`0.894`** | **`46%` (`0.43`)** |
| 5 | **NanoTrack V3 (96通道第三代孪生网络)** | Siamese CNN SOT (Gen-3) | ❌ 需人工初框 | `2.50 MB` | **`16.63 ms`** (`60.1 FPS` FP32) | `10.55 ms` | `0.929` | **`0.979`** | **`0.936`** | `100%` (`1.00`) |
| 6 | **NanoTrack V2 (OpenCV C++ cv::TrackerNano, 周明昊方案)** | Siamese CNN SOT (Gen-2) | ❌ 需人工初框 | `1.70 MB` | **`13.21 ms`** (`75.7 FPS` FP32) | `8.53 ms` | `0.949` | **`0.950`** | **`0.818`** | `100%` (`0.90`) |
| 7 | **NanoTrack V2 (Explicit 白盒汉宁窗调优)** | Siamese CNN SOT (Gen-2) | ❌ 需人工初框 | `1.70 MB` | **`13.21 ms`** (`75.7 FPS` FP32) | `9.17 ms` | `0.931` | **`0.949`** | **`0.836`** | `100%` (`0.79`) |
| 8 | **NanoTrack V1 (1.10MB 纯ReLU超轻量第一代孪生)** | Siamese CNN SOT (Gen-1) | ❌ 需人工初框 | `1.10 MB` | **`8.59 ms`** (`116.4 FPS` FP16) | `9.93 ms` | `0.936` | **`0.888`** | **`0.861`** | `100%` (`0.73`) |
| 9 | **OpenCV TrackerCSRT (空间通道可靠性相关滤波)** | Correlation Filter SOT | ❌ 需人工初框 | `0.00 MB` | `26.50 ms` (小框) / **`>270 ms` (近景)** | `274.79 ms` | `0.971` | `0.958` (`3.6 FPS` ❌) | `0.834` | `0%` (`0.00`) |
| 10 | **OpenCV TrackerKCF (核相关滤波)** | Correlation Filter SOT | ❌ 需人工初框 | `0.00 MB` | `6.80 ms` (小框) / **`>600 ms` (近景)** | `610.75 ms` | `0.970` | `0.964` (`1.6 FPS` ❌) | `0.854` | `0%` (`0.00`) |
| 11 | **OpenCV TrackerMIL (在线多示例提升学习)** | Online Boosting SOT | ❌ 需人工初框 | `0.00 MB` | `19.40 ms` (小框) / **`~95 ms` (近景)** | `72.31 ms` | `1.000` | `0.962` (`13.8 FPS`) | `0.852` | `100%` (`1.00`) |
| 12 | **OpenCV MedianFlow (前后向光流误差自检)** | Optical Flow SOT | ❌ 需人工初框 | `0.00 MB` | **`3.60 ms`** (`277.8 FPS`) | `5.91 ms` | `1.000` | `0.965` | `0.796` | **`4%` (`0.04`)** |
| 13 | **OpenCV MOSSE (频域极速相关滤波)** | Fourier Filter SOT | ❌ 需人工初框 | `0.00 MB` | **`0.95 ms`** (`1052 FPS`) | `12.68 ms` | `0.918` | `0.912` | `0.806` | **`4%` (`0.04`)** |
| 14 | **Native ARM64 / FastS1 ZNCC 多尺度快速环** | Register ZNCC + Guarded Lap | ❌ 需前级初框 | `0.00 MB` | **`5.38 ms`** (`185.9 FPS` 实测) | `1.22 ms` | `0.991` | **`0.968`** | `0.850` | **`0%` (`0.06`)** |

### 骁龙 7s Gen 3 硬件级深度剖析（为什么 V1 开 FP16 最快，而 V2/V3 适合跑 FP32？）：
- **`NanoTrack V1` (`1.10 MB`)** 骨干网采用纯 `ReLU` 激活，在骁龙 7s Gen 3 的 ARMv8.2 FP16 流水线上从 FP32 的 `13.87 ms` 直接提速至 **`8.59 ms` (`116.4 FPS`)**；
- **`NanoTrack V2` (`1.70 MB`) 与 `NanoTrack V3` (`2.50 MB`)** 引入了大量 `HardSwish` + `HardSigmoid` 通道注意力（SE）算子，在通用 CPU FP16 变换下会产生 `FP16 <-> FP32` 逐算子类型转换开销（FP16 反而变为 `15.94 / 19.16 ms`），因此在骁龙 CPU 上跑 **原生 FP32（`13.21 ms / 75.7 FPS` 与 `16.63 ms / 60.1 FPS`）** 反而更快；
- **`VitTrack` (`0.68 MB`)** 单一模型文件、无 `127/255` 双分支形状固化冲突，FP16 稳定 **`11.99 ms` (`83.4 FPS`)**，在 `35°` 旋转（`0.894` vs V2 的 `0.818`）与全遮挡降分告警（C++ 遮挡期跌至 `0.179` 自动拒识，而 V1/V2/V3 全遮挡假阳性均为 `100%`）上综合最均衡！

---

## 四、一键复现命令（桌面 USB 直连手机镜头 + 手机芯片端独立 `aarch64` 原生运行）

```powershell
# A. 桌面联调模式：零人工点击！直接拉取 USB 手机后置摄像头实时画面，U2-Netp 自动锁框 + 8 种后端按 [B] 秒切
powershell -ExecutionPolicy Bypass -File .\build_windows_mingw.ps1
.\nanotrack_v2_tracker.exe --camera 0 --auto-u2net --backend vittrack

# B. 纯手机芯片端独立运行模式（交叉编译静态 aarch64 程序推送至 Redmi 手机本地独立执行）
rustc --edition 2021 -O --target aarch64-unknown-linux-musl -C target-feature=+crt-static `
  android_arm64/feichu_phone_tracker_arm64.rs -o android_arm64/feichu_phone_tracker_arm64
adb push android_arm64/feichu_phone_tracker_arm64 /data/local/tmp/filming_bench/
adb shell "chmod 755 /data/local/tmp/filming_bench/feichu_phone_tracker_arm64 && /data/local/tmp/filming_bench/feichu_phone_tracker_arm64 /data/local/tmp/filming_bench"
```
