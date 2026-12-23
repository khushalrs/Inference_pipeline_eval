# Real-Time Driving Perception Inference Optimization
## Iterative Study Report — Batch 01 → Batch 02

> **Model:** YOLO11n (Ultralytics, 2.6M params) · **Hardware:** NVIDIA T4 (Google Colab) · **Source:** 4K dashcam video (3840×2160)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Experimental Setup](#2-experimental-setup)
3. [Methodology Evolution](#3-methodology-evolution)
   - [Batch 01 — Naive Baseline](#batch-01--naive-baseline-known-issues)
   - [Batch 02 — Fixed Methodology](#batch-02--fixed-methodology)
4. [Results](#4-results)
   - [Batch 01](#41-batch-01-results)
   - [Batch 02](#42-batch-02-results)
5. [Batch 01 vs Batch 02 Comparison](#5-batch-01-vs-batch-02-comparison)
6. [Key Findings](#6-key-findings)
7. [Visualizations](#7-visualizations)
8. [Next Steps — Batch 03](#8-next-steps--batch-03)

---

## 1. Project Overview

This study benchmarks **YOLO11n** across five inference runtimes on a real-world 4K dashcam clip to identify the optimal deployment path for edge/automotive perception systems.

The key question: **how fast can we run YOLO11n inference in isolation, and which runtime gets us there?**

### Runtimes Evaluated

| # | Runtime | Description |
|---|---------|-------------|
| 1 | **PyTorch Eager** | Baseline — standard `model.forward()`, no compilation |
| 2 | **torch.compile** | TorchInductor kernel fusion (`mode='default'`) |
| 3 | **ONNX Runtime (CUDA EP)** | ONNX graph on `CUDAExecutionProvider` |
| 4 | **TensorRT FP32** | Full-precision TRT engine from ONNX export |
| 5 | **TensorRT "FP16"** | Intended half-precision engine — **actually built as FP32** under TRT 11 (see [Key Findings](#6-key-findings)) |

> **Note on torch.compile:** `reduce-overhead` (CUDA Graphs) was attempted but is incompatible with YOLO11n. The Detect head mutates `self.anchors`/`self.strides` on every forward pass, and the FPN/PAN neck uses skip connections via `_predict_once` routing — both incompatible with CUDA Graph static memory requirements. `mode='default'` was used instead.

---

## 2. Experimental Setup

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n — COCO pretrained weights |
| Input resolution | 640 × 640 (letterboxed from 3840×2160) |
| Video source | 4K dashcam clip — 2,516 frames @ 30 FPS |
| Hardware | NVIDIA T4 GPU (Google Colab) |
| Framework | PyTorch 2.x + CUDA 12 · TensorRT 11.1 |
| Confidence / IoU | 0.25 / 0.45 |
| Warmup passes | 20 (excluded from all statistics) |
| Frames measured | ~2,496 per runtime |
| Timing method | Wall-clock (`time.perf_counter`) bracketed by `torch.cuda.synchronize()` — each stage includes its CPU-side work |
| Stage boundaries | Host→device copy is counted in **preprocess** for PyTorch / torch.compile, but in **inference** for ONNX Runtime and TensorRT (numpy input). Cross-runtime inference-stage comparisons are therefore not exactly like-for-like. |

---

## 3. Methodology Evolution

### Batch 01 — Naive Baseline (Known Issues)

The first batch used a straightforward pipeline that introduced **four systematic biases**:

| Issue | Impact |
|-------|--------|
| **I/O inside timed loop** | `cv2.VideoCapture.read()` called per frame. Video decode averaged **48–56 ms/frame**, dominating all runtimes and hiding inference differences. |
| **Warmup contamination** | Frame 0 included in stats. Cold-start spikes inflated **max** latency (e.g. 761 ms PyTorch total, 547 ms TRT FP32 postprocess). Mean, p50 and p99 were essentially unaffected — dropping the first 20 frames moves the mean by < 0.03 ms. |
| **ONNX on CPU EP** | `onnxruntime-gpu` not installed. Session silently fell back to `CPUExecutionProvider`. Reported ONNX numbers reflect CPU inference — not comparable to GPU runtimes. |
| **No torch.compile** | Only 4 runtimes compared. |

**Bottom line:** Batch 01 numbers measure the video decoder, not the inference engine.

---

### Batch 02 — Fixed Methodology

All issues corrected before collecting results:

| Fix | Implementation |
|-----|----------------|
| **I/O decoupled** | All frames pre-buffered into RAM with letterbox applied during buffering (640×640 uint8, ~3.1 GB). Timed loop measures only `preprocess → inference → postprocess`. |
| **Warmup excluded** | 20 forward passes before timing; `benchmark.py --warmup-frames 20` strips them from statistics. |
| **ONNX on CUDA EP** | `onnxruntime-gpu` installed; session verified on `CUDAExecutionProvider` before run. |
| **torch.compile added** | Full model compiled with `mode='default'` (TorchInductor kernel fusion). |
| **Consistent schema** | All 5 runtimes produce identical CSV: `frame, preprocess_ms, inference_ms, postprocess_ms, total_ms`. |

---

## 4. Results

### 4.1 Batch 01 Results

> ⚠️ Total latency dominated by I/O read (~48–56 ms). ONNX ran on **CPU EP** — not comparable. Warmup frames included.

| Runtime | Read (ms) | Inference (ms) | Total Mean (ms) | Total FPS |
|---------|-----------|----------------|-----------------|-----------|
| PyTorch Eager | 47.9 | 20.9 | 78.8 | 12.7 |
| ONNX *(CPU EP)* | 52.5 | 14.5 | 75.6 | 13.2 |
| TRT FP32 | 55.9 | 8.7 | 73.1 | 13.7 |
| TRT "FP16"† | 55.8 | 8.6 | 72.6 | 13.8 |

---

### 4.2 Batch 02 Results

> ✅ I/O decoupled · Warmup excluded · ONNX on CUDA EP · 5 runtimes

| Runtime | Pre (ms) | Inf Mean (ms) | Inf p50 | Inf p99 | Total Mean (ms) | **Total FPS** |
|---------|----------|---------------|---------|---------|-----------------|---------------|
| PyTorch Eager | 2.59 | 11.83 | 10.53 | 20.53 | 15.96 | **62.7** |
| torch.compile | 2.55 | 7.59 | 6.75 | 13.92 | 11.73 | **85.3** |
| ONNX CUDA EP | 2.26 | 7.85 | 7.58 | 10.95 | 12.27 | **81.5** |
| TRT FP32 | 2.09 | 4.37 | 4.28 | 6.20 | 8.31 | **120.3** |
| TRT "FP16"† | 2.04 | 4.37 | 4.30 | 5.87 | 8.26 | 121.1 |

† Built without an FP16 flag under TRT 11.1 — effectively a second FP32 engine. Its agreement with TRT FP32 is a run-to-run repeatability check, not a precision comparison.

---

## 5. Batch 01 vs Batch 02 Comparison

Inference-stage comparison (I/O excluded from both):

| Runtime | B01 Inf (ms) | B01 Inf FPS | B02 Inf (ms) | B02 Inf FPS | Δ Speedup |
|---------|-------------|-------------|-------------|-------------|-----------|
| PyTorch Eager | 20.93 | 47.8 | 11.83 | 84.5 | **1.8×** |
| ONNX | 14.46 *(CPU)* | — | 7.85 *(GPU)* | 127.4 | CPU → GPU |
| TRT FP32 | 8.72 | 114.7 | 4.37 | 228.8 | **2.0×** |
| TRT "FP16"† | 8.59 | 116.4 | 4.37 | 228.8 | **2.0×** |

> **Why did the inference stage get ~2× faster when the inference code didn't change?**
>
> - **Not warmup.** Dropping the first 20 frames from the Batch 01 raw timings changes mean inference by < 0.03 ms (PyTorch 20.93 → 20.95 ms, TRT FP32 8.71 → 8.72 ms).
> - **Not the model code.** The inference-stage code is identical between batches.
> - **What changed:** 4K video decode and the 4K→640 letterbox were removed from the timed loop. The stage timers are wall-clock and include CPU-side work — kernel launches for eager PyTorch, and the host→device copy for TRT/ONNX. Decoding 3840×2160 frames on Colab's ~2 vCPUs competes for the same cores and memory bandwidth.
>
> **Most plausible explanation: CPU contention from in-loop 4K decode slowed the inference stage itself, not just the total.** This is not yet isolated — Batch 01 and 02 ran in different Colab sessions. To confirm, re-run the Batch 02 loop in one session with `cv2.VideoCapture.read()` re-inserted per frame and compare the inference-stage time.
>
> The lesson is stronger than "exclude warmup": **in-loop I/O doesn't just add its own latency — it inflates the stages around it**, so even per-stage timings from a coupled pipeline can't be trusted.

---

## 6. Key Findings

### ⚠️ FP16 was not actually tested — the "FP16" engine is FP32
TRT FP32 and "FP16" agree to within 0.003 ms (4.370 vs 4.367 ms mean) because they are the same precision. TensorRT 11.1 removed `BuilderFlag.FP16`. `build_tensorrt_engine.py` logged `[INFO] TRT 11+: BuilderFlag.FP16 removed` and built with no precision flag. TRT 11 networks are strongly typed, so an FP32 ONNX model produces an FP32 engine. Evidence: engine sizes are 13.7 MB (FP32) vs 13.9 MB ("FP16"); a true FP16 engine would be roughly half. **No conclusion about FP16 on T4 can be drawn yet.** To fix it, export an FP16 ONNX model (or insert explicit casts) and rebuild.

### ⚖️ torch.compile vs ONNX CUDA EP — mixed, not a clear win
torch.compile has lower mean (7.59 vs 7.85 ms) and p50 (6.75 vs 7.58 ms), but ONNX Runtime has the tighter tail (p90 8.71 vs 9.76 ms, p99 10.95 vs 13.92 ms). ONNX's inference stage also includes the host→device and device→host copies (numpy in/out), while torch.compile's does not. So compile's median advantage is partly a matter of where the stage boundary sits. Both are ~1.5× faster than eager PyTorch.

### 📉 I/O was 61–77% of total cost in Batch 01
Video decode averaged 48–56 ms/frame out of 73–79 ms total (PyTorch 61%, ONNX 69%, TRT 76–77%). All Batch 01 FPS numbers measure the decoder, not the inference engine.

### 🔲 Preprocess (~2 ms) is now the largest non-model cost — and it is movable
With letterbox pre-applied, preprocess is `BGR→RGB + transpose + float32 normalize` on the CPU, plus (for PyTorch) a 4.9 MB float32 upload. This is not a hardware floor: uploading the uint8 frame (1.2 MB, 4× smaller) and normalizing on the GPU, or using pinned memory, should shrink it. That is a natural Batch 03 target.

### ⛔ reduce-overhead incompatible with YOLO11n
CUDA Graphs require static tensor memory. YOLO11n violates this in two ways: (1) Detect head mutates `self.anchors`/`self.strides` per forward pass; (2) FPN/PAN neck uses `_predict_once` routing with skip connections that `nn.Sequential` cannot replicate. `mode='default'` used instead.

### ✅ TRT FP32 is the clear deployment winner
At 8.3 ms total and ~120 FPS, TensorRT FP32 handles 30 FPS dashcam input with ~4× headroom. That result holds for YOLO11n at batch size 1 on a T4, and doesn't automatically carry over to other GPUs. Its inference stage (4.37 ms) includes the host→device copy, so it is ~2.7× faster than eager PyTorch even while carrying extra work.

---

## 7. Visualizations

### Batch 02 — Latency Percentiles (p50 / p90 / p99)
![Latency Percentiles](batch_02_pipeline_fixes/b02_latency_percentiles.png)

### Batch 01 — FPS All Runtimes *(I/O included — for reference only)*
![B01 FPS](batch_01_naive_baseline/plots/fps_all_runtimes.png)

### Batch 01 — Pipeline Stage Breakdown *(shows I/O dominance)*
![B01 Pipeline Breakdown](batch_01_naive_baseline/plots/pipeline_breakdown_all.png)

### Batch 01 — Latency Timeline (PyTorch)
![B01 Timeline](batch_01_naive_baseline/plots/latency_timeline_pytorch.png)


---

## 8. Experiment Roadmap — Batch 03 → 07

Each batch builds on the previous one and tells a coherent story for an inference engineering portfolio.

---

### Batch 03 — Precision Ladder + CUDA Streams Overlap
**Theme: "I know how to squeeze every millisecond out of a GPU"**

| Sub-experiment | What | Expected Outcome |
|---|---|---|
| **3A — TRT INT8** | Build INT8 engine with calibration dataset (500 dashcam frames). Run same benchmark as B02. | ~2.5–3 ms inference, ~1–4% mAP drop vs FP32 |
| **3B — CUDA Streams** | 3-stream async pipeline: H→D transfer / inference / D→H+NMS overlapped across consecutive frames | 30–40% throughput gain over serialised pipeline |
| **3C — Precision table** | Single comparison: FP32 → FP16 → INT8 across latency, mAP, model size, GPU memory | Centrepiece visualisation of the whole study |

**New scripts needed:** `scripts/build_tensorrt_engine_int8.py`, `scripts/extract_calibration_frames.py`, `scripts/run_cuda_streams_video.py`

---

### Batch 04 — Realistic System: Streaming Pipeline + Object Tracking
**Theme: "I can build a production-grade perception system, not just run a model"**

| Sub-experiment | What | Expected Outcome |
|---|---|---|
| **4A — Producer-consumer pipeline** | Reader thread → bounded queue → inference thread → results thread. Metrics: queue depth, frame drop rate, end-to-end latency | Shows which runtimes sustain real-time at 30/60/120 FPS input |
| **4B — ByteTrack integration** | Add ByteTrack after NMS for all 5 runtimes. Metrics: tracking overhead (ms), HOTA, ID switches per 1000 frames | Faster runtime = fewer dropped frames = more stable tracks |

**New scripts needed:** `scripts/run_streaming_pipeline.py`, `scripts/run_tracking_video.py`

**Dependencies:** `pip install lapx` (ByteTrack dependency; Ultralytics includes ByteTrack natively)

---

### Batch 05 — Accuracy Meets Latency: The Real Engineering Tradeoff
**Theme: "I measure what actually matters in deployment, not just speed"**

| Sub-experiment | What | Expected Outcome |
|---|---|---|
| **5A — mAP vs latency Pareto curve** | Evaluate all runtimes on labelled BDD100K subset. Plot latency vs mAP for every runtime+precision combo | Single plot that tells the whole story |
| **5B — Confidence threshold sweep** | Sweep conf=0.1→0.9 on TRT FP16. Measure NMS cost, mAP, FPS simultaneously | Optimal conf for minimising false positives without FPS penalty |
| **5C — Model size sweep** | YOLO11n / 11s / 11m all at TRT FP16 | "Which model should we deploy" decision chart |

**New scripts needed:** `scripts/eval_map.py`, `scripts/run_conf_sweep.py`

**Dependencies:** ground truth labels from [BDD100K](https://bdd-data.berkeley.edu/) or [KITTI](https://www.cvlibs.net/datasets/kitti/)

---

### Batch 06 — Multi-Task Model: One Backbone, Three Outputs
**Theme: "I understand how real AV perception systems are designed"**

| Sub-experiment | What | Expected Outcome |
|---|---|---|
| **6A — HybridNets or YOLOP on TRT FP16** | Detection + drivable area segmentation + lane detection in one forward pass | Shared backbone (~5 ms) << 3 separate models (~24 ms) |
| **6B — Per-head latency breakdown** | Time each output head separately | Shows where multi-task cost actually lives |

**Dependencies:** [HybridNets](https://github.com/datvuthanh/HybridNets) or [YOLOP](https://github.com/hustvl/YOLOP) (both open source, exportable to ONNX/TRT)

---

### Batch 07 (Stretch) — Production Serving with Triton
**Theme: "I know what happens after the model is fast"**

| Sub-experiment | What | Expected Outcome |
|---|---|---|
| **7A — Triton backend** | Deploy YOLO11n TRT FP16 as Triton model. gRPC client sends frames | Serving overhead vs direct TRT (~1–3 ms per frame) |
| **7B — Dynamic batching** | Enable Triton's dynamic batcher. Measure throughput at various concurrency levels | Batching benefit at the serving layer |
| **7C — Metrics** | Scrape Triton Prometheus endpoint. Plot GPU utilisation, queue time, batch size distribution | Production observability |

**Dependencies:** `docker pull nvcr.io/nvidia/tritonserver`

---

## Portfolio Arc

```
Batch 01  Naive baseline                   →  "I identified measurement flaws"
Batch 02  Fixed methodology                →  "I fixed them and got clean numbers"
Batch 03  Precision ladder + CUDA Streams  →  "I optimised at the GPU level"
Batch 04  Streaming pipeline + tracking    →  "I built a realistic system"
Batch 05  Accuracy-latency tradeoffs       →  "I measured what actually matters"
Batch 06  Multi-task model                 →  "I understand AV architecture"
Batch 07  Triton production serving        →  "I know production deployment"
```

---

*All experiments run on Google Colab T4 GPU · YOLO11n COCO weights · June 2026*
