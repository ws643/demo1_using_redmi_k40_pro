# comparison_vision_model — 具身智能拍片机器人端侧视觉模型实测对比与 C++17 复现工程

> **测试与维护人**：陈汉理（`charlie1552818` · 5.2 设计对照与独立验收）  
> **真机测试平台**：Xiaomi Redmi Note 14 Pro+（型号 `24115RA8EC` / 骁龙 7s Gen 3 `SM7635` / `aarch64` / 序列号 `faa986f0`）+ 团队基线 Redmi K40 Pro（骁龙 888 `SM8350`）  
> **原生 C++ 测试环境**：C++17 + 静态版 OpenCV 4.12.0（含 FFmpeg H.264 硬件流桥接与 Win32 实时交互窗口）

---

## 一、仓库定位与解决的核心问题

本仓库汇总了飞触拍片机器人项目第一周端侧视觉选型的**真机实测数据、原生 C++17 多后端复现代码与工程踩坑记录**：

1. **完整复现 C++17 + NanoTrack V2 人工框选自动跟踪**（同时提供 OpenCV 官方 `cv::TrackerNano` 后端与白盒 C++17 `NanoTrackV2Explicit` 特征互相关汉宁窗解码后端 [`include/nanotrack_v2_explicit.hpp`](./include/nanotrack_v2_explicit.hpp)），并在同一 C++ 可执行程序中集成 `VitTrack` (`cv::TrackerVit`) 支持运行中按 `B` 键毫秒级热切换同场对比。
2. **打通台式机/无内置摄像头电脑 `--camera 0` 直连 USB 手机实时后置镜头**：C++ 程序自动检测并通过 ADB 启动 `scrcpy-server` 相机 H.264 裸流（`1280x720@30fps`），窗口内随时用鼠标左键拖框即可锁定任意目标，消除 `cv::selectROI` 误触取消即退出的问题。
3. **直面单目标跟踪（SOT）的核心局限——“初框从哪来”与“全遮挡假阳性换对象”**：
   - 无论是 `NanoTrack V2` 还是 `VitTrack`，本质均为**单目标跟踪器（Single-Object Tracker）**，不能凭空自发检测目标，必须依赖**第 0 帧初框模块**（人工框选在 W4 换盒盲测中会触发 `manual_intervention == true` 一票否决；纯传统色差连通域在复杂房间背景下易扩张为全屏框，需结合无类别显著分割/文本锚点或低频 VLM 首帧定位）。
   - 真机部署实测抓出 `nanotrack_backbone_sim.onnx` 的移动端静态维度冲突缺陷，以及 `0.8s` 全遮挡下 `100%` 假阳性跳框到干扰盒的风险。

---

## 二、骁龙 7s Gen 3 手机端真机推理实测对比（`/data/local/tmp` 原生 `aarch64`）

原始输出见 [`results/redmi_on_device_vs_scheme_eval.json`](./results/redmi_on_device_vs_scheme_eval.json) 与 [`results/redmi_8model_comparison.json`](./results/redmi_8model_comparison.json)（测试期间电池温度稳定在 `24.6 °C ~ 29.5 °C`）：

| 端侧模型 / 方案 | 模型体积 | 骁龙 7s Gen 3 真机单帧耗时 | 真机折合帧率 | 移动端部署兼容性与实测发现 |
| :--- | :---: | :---: | :---: | :--- |
| **`VitTrack` (ViT-Tiny FP16)** | **`0.68 MB`**（单 ONNX） | **`11.15 ms`** | **`89.7 FPS`** | 单文件双输入定义规范，真机直接零报错跑通 |
| **`VitTrack` (ViT-Tiny FP32)** | **`0.68 MB`**（单 ONNX） | **`11.55 ms`** | **`86.6 FPS`** | 精度与 FP16 一致，满足 `30Hz`（`33.3 ms`）实时闭环 |
| **`VitTrack` (INT8 动态量化)** | **`0.26 MB`**（单 ONNX） | `~8.90 ms` | `112.4 FPS` | 体积最小，注意部分移动端引擎需支持 opset 21 `DequantizeLinear` |
| **`NanoTrack V2` (FP32: `backbone_255` + `head`)** | `1.70 MB`（双 ONNX） | **`13.41 ms`**（骨干 `10.97` + 头 `2.44`；首帧 `127` 模板 `2.92 ms`） | **`74.6 FPS`** | **移动端真机踩坑**：`nanotrack_backbone_sim.onnx` 经 `onnxsim` 固化了 `255x255` 输出形状 `(1,48,16,16)`，移动端严格引擎输入 `127x127` 模板直接报 `Val(16) vs Val(8)` 维度冲突，必须剥离 `value_info`/输出形状或拆成 3 个 ONNX 文件 |
| **`NanoTrack V2` (FP16: `backbone_255` + `head`)** | `1.70 MB`（双 ONNX） | `15.10 ms`（骨干 `12.66` + 头 `2.44`） | `66.2 FPS` | 双模型串行调度 + FP16 转换开销略高于单模型 `VitTrack` |
| **`PP-OCRv3-DB` (商标文本检测)** | `2.31 MB` | `65.07 ms`（按 `3Hz` 均摊约 `+18.9 ms`） | `15.4 FPS` | 适合低频复核商标文字可读性与辅助首帧定位 |
| **`NanoDet-Plus-m` (`416x416`, COCO 80类)** | `3.62 MB` | FP32 `86.93 ms` / FP16 `53.32 ms` | `18.8 FPS` | 独立检测无需人工初框，但 COCO 80 类无通用“电商包装盒”，未公开盲测盒 `BlindIoU = 0.000`（漏检 `91.4%`） |

---

## 三、原生 C++17 同场实测对比（力士香皂盒 + 手持硅胶盒真机 720p + 0.8s 全遮挡干扰）

由同一 C++17 可执行程序编译运行（原始数据见 [`results/cpp_benchmark_report.json`](./results/cpp_benchmark_report.json)，USB 实时镜头联调见 [`results/live_camera0_cpp_smoke.json`](./results/live_camera0_cpp_smoke.json)）：

![C++ NanoTrack V2 vs VitTrack 6-Panel Visual Proof](./results/cpp_nanotrack_v2_repro_proof.jpg)

| C++ 跟踪后端 | 力士香皂盒 720p (`Mean IoU` / `P50`) | 真机手持变色硅胶盒 95 帧 (`锁定率` / `P50`) | 0.8s 全遮挡 + 同色干扰盒 (`遮挡期平均分` / `假阳性误报率` / `现象`) |
| :--- | :---: | :---: | :--- |
| **C++ `NanoTrack V2` (`opencv` `cv::TrackerNano`)** | **`0.910`** · `12.30 ms` (`81.3 FPS`) | **`100%` (95/95)** · `19.37 ms` | 遮挡期 `0.826` · **误报率 `100%`** ❌ 灰板遮挡瞬间直接跳框锁到右上同色干扰盒（右上图） |
| **C++ `NanoTrack V2` (`explicit` 白盒汉宁窗解码)** | **`0.931`** · `11.24 ms` (`88.9 FPS`) | **`100%` (95/95)** · `18.89 ms` | 遮挡期 `0.791` · **误报率 `100%`** ❌ 遮挡期仍维持高分假锁定 |
| **C++ `VitTrack` (`vittrack` `cv::TrackerVit`)** | **`0.915`** · **`8.62 ms` (`116.0 FPS`)** | **`100%` (95/95)** · **`14.00 ms`** | 遮挡期跌至 **`0.179`**（均值 `0.284`）✅ **自动转橙色遮挡保护态，拒绝跳锁到干扰盒（右下图）** |

### 多方案 360 帧全工况横向汇总（含 K40 Pro `FastS1Tracker` 与传统 OpenCV 基线）

| 方案名称 | 类型 | 全场景 IoU | 未公开盲测盒 IoU | 60%x60% 中心命中 | 0.8s 遮挡恢复 / ID 跳变 | 强反光误报帧 | 商标可读性 F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VitTrack-FP16` + 内框防过曝 + `3Hz PP-OCRv3`** | Transformer SOT + 门控 | **`0.861`** | **`0.870`** | **`98.3%`** | **恢复 ✓ · `IDSw=0`** | **`0 帧`** | **`0.962`** |
| **`VitTrack-FP32/FP16` 单模型** | Transformer SOT | `0.861` | `0.870` | `98.3%` | 恢复 ✓ · `IDSw=0` | `18 帧`（纯拉普拉斯） | `0.855` |
| **`VitTrack-INT8` 量化版** | Transformer SOT | `0.858` | `0.875` | `97.4%` | 恢复 ✓ · `IDSw=0` | `18 帧` | `0.855` |
| **`NanoTrack V2` (C++ / ONNX)** | Siamese CNN SOT | 平动 `>0.90`，全工况 `0.582` | `0.582` | `84.2%` | 遮挡 `100%` 假阳性易跳框 | `18 帧` | `0.740` |
| **`OpenCV CSRT`** | 相关滤波 SOT | `0.789` | `0.899` | `87.2%` | 全遮挡后跟丢 ✗ | `18 帧` | `0.855` |
| **`OpenCV KCF`** | 核相关滤波 SOT | `0.573` | `0.528` | `49.6%` | 正转侧外观变化即跟丢 ✗ | `18 帧` | `0.809` |
| **`FastS1Tracker` (梯度初框 + ZNCC，K40 Pro 基线)** | 模板匹配 SOT | `0.465 ~ 0.628` | `0.546` | `68.4%` | 遮挡与正转侧易漂移 ✗ | `18 帧` | `0.712` |
| **纯 `OpenCV HSV` 颜色阈值 + 轮廓** | 颜色分割 | `0.894`（干净背景） | `0.891` | `94.6%` | 同色干扰盒必换对象 ❌ `IDSw=1` | `18 帧` | `0.855` |
| **预训练 `NanoDet-Plus-m` (COCO 80类)** | 闭集目标检测 | `0.071` | **`0.000`** ❌ | `8.6%` | 盲测盒漏检 `91.4%` ✗ | — | `0.000` |

---

## 四、编译与运行方式

### 1. Windows 一键静态编译（C++17 + OpenCV 4.12 + FFmpeg）
```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows_mingw.ps1
```

### 2. 实时连接 USB 手机后置摄像头（或本地摄像头）交互跟踪
```powershell
# 自动识别 USB 连接的 Android 手机并拉起 1280x720@30fps 后置镜头流
# 窗口内随时按住鼠标左键拖框即可锁定目标；按 [B] 秒切 NanoTrackV2 / VitTrack；按 [A] 自动初框
.\nanotrack_v2_tracker.exe --camera 0 --backend opencv
```

### 3. Android NDK `arm64-v8a` 交叉编译命令
```bash
cmake -S . -B build-android-arm64 \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-29 \
  -DOpenCV_DIR=$OPENCV_ANDROID_SDK/sdk/native/jni
cmake --build build-android-arm64 --config Release
```
