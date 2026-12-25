# Plan: finish dashcam-inference-bench on a Colab T4

Written 24 December 2026 against commit `6b940ef` on `cleanup`. The code for parts 1 and 2
is written and rehearsed on a CPU. Nothing has run on a T4 yet.

**The project is finished when** the README can answer these with measured numbers:

1. How much faster is each runtime, with the spread over five repeats?
2. How much faster are FP16 and INT8 than FP32, and how much accuracy does each lose?
3. What do overlapped frames, GPU frame preparation and video decoding change?
4. Does the pipeline keep up with live video at 30, 60 and 120 frames per second, with and without tracking?

Contents: [1 Findings](#1-findings-that-change-the-plan) · [2 Decisions](#2-decisions) ·
[3 Your steps](#3-what-you-need-to-do-first) · [4 Code](#4-code-to-build) ·
[5 Saving and resuming](#5-saving-and-resuming) · [6 Colab parts](#6-the-five-colab-parts) ·
[7 Conclusions](#7-how-to-turn-results-into-conclusions) · [8 If something fails](#8-if-something-fails) ·
[9 Build order](#9-build-order) · [10 Closing the project](#10-closing-the-project)

---

## 1. Findings that change the plan

These come from reading the code, the saved timings and the current package indexes.

### Would stop the first Colab run

| Finding | Evidence | Fix |
| --- | --- | --- |
| The notebooks clone a repo that does not exist | `khushalrs/dashcam-inference-bench` returns "not found". The remote is still `Inference_pipeline_eval`, and only `main` is on GitHub | Rename the repo and push `cleanup` (section 3) |
| `runner_batch02.ipynb` cannot install its packages | It pins `onnxruntime-gpu==1.20.1`, which is no longer on PyPI (1.20.0 and 1.20.2 are) | New pinned environments (section 2) |
| Colab has moved to CUDA 13 | Colab's published package list has PyTorch 2.14.1 for CUDA 13.0 and Python 3.13. The notebooks install TensorRT for CUDA 12 | Use a full CUDA 13 set |
| The engine builder converts and builds in one process | `build_tensorrt_engine.py` calls ModelOpt and TensorRT together, so it cannot use a separate conversion environment | Split into convert and build steps |

### Would make the results misleading

| Finding | Evidence | Fix |
| --- | --- | --- |
| The PyTorch baseline is slower than it needs to be | The scripts run the model with separate convolution and batch-norm layers. The ONNX export merges ("fuses") them, so ONNX Runtime and TensorRT get a simpler model | Keep the published baseline and add a fused PyTorch run |
| Stages do not cover the same work | The copy to the GPU counts as preparation for PyTorch but as inference for the others. ONNX Runtime also filters boxes on the CPU | Time the copy separately and keep every runtime's data on the GPU |
| The slowest frame is not random | Frame 198 is slow in all four runs that filter boxes on the GPU: 49–84 ms in box filtering, against about 2 ms normally. ONNX Runtime, which filters on the CPU, does not show it | Probably a one-time setup cost. Warm up with real frames, and test it (part 2) |
| Speed drifts within a run | Average PyTorch time per fifth of the clip ranges from 14.6 to 17.1 ms | Compare whole runs, not single frames |
| The box filter is wrong for mAP | `run_nms` keeps one class per box and uses thresholds meant for display. COCO scoring needs a 0.001 threshold and several classes per box | Add scoring settings; leave speed settings alone |
| INT8 would be tuned on its own test clip | The notebook calibrates on frames spread across the same clip used for the match test | Calibrate on COCO training images |
| "Decoding slows the model" has a second explanation | With decoding in the loop, the GPU also sits idle for about 50 ms per frame and may lower its clock | Add a run that waits the same time without decoding |

### Affects the live video and BDD100K tests

- **The CPU cannot decode this clip live.** Batch 01 took 48–56 ms per frame to decode, about 18–21 frames per
  second. Real decoding will fail even at 30. The clip is 8-bit H.264 at 3840×2160, a format the T4's video decoder
  should handle, so the plan adds a hardware-decoding run.
- **The clip runs at 29.97 frames per second.** The 60 and 120 tests play it faster than real time. They test load, not
  a real 60 or 120 fps camera.
- **BDD100K links are partly broken.** The ETH mirror no longer resolves, and the official "Detection 2020 Labels"
  link returns 404. A file named `bdd100k_det_20_labels.zip` on the same server contains **images, not labels**.
  Use `bdd100k_labels.zip` (190 MB). The server allows partial downloads, so only the validation images (566 MB) are
  needed, not the full 5.7 GB.

---

## 2. Decisions

| Topic | Decision |
| --- | --- |
| Hardware | Colab T4 for every GPU job. Stop at once on any other GPU |
| Model | YOLO11n, 640×640, batch size 1 |
| Runtimes | `pytorch`, `pytorch_fused`, `compile`, `onnx`, `trt_fp32`, `trt_fp16`, `trt_int8` |
| Repeats | Five blocks. Each block runs every setup once in a new shuffled order (fixed random seed) |
| Process | A new process per run, so memory, caches and compilation do not carry over |
| Timed stages | `prepare` → `upload` → `model` → `postprocess` (ends with the boxes on the CPU) |
| Warm-up | The first 300 real frames through the whole pipeline, then time all 2,516 frames |
| Unit of comparison | One run, not one frame. Frames within a run are not independent |
| INT8 calibration | 200 COCO training images, never used for scoring |
| Accuracy | COCO val2017 is the main result. BDD100K is the driving check |
| "Chosen engine" | The fastest TensorRT engine that loses at most 1.0 mAP point on COCO, or FP32 if none qualifies. Parts 3 and 5 test it beside FP32 |
| Out of scope | Triton and larger models. They would start a new project |

Part 3 needs the chosen engine, so **run part 4 before part 3**. The order is 1 → 2 → 4 → 3 → 5.

### Package versions

Two environments, created with `uv` under `/content/envs/`. Pin these first, then save the full `pip freeze` of
the set that works and use it in every later session.

| Package | Speed environment | Conversion environment |
| --- | --- | --- |
| Python | 3.12 | 3.12 |
| PyTorch / torchvision | 2.14.1 / 0.29.1, CUDA 13.0 builds | 2.14.1, CPU build |
| TensorRT | `tensorrt-cu13` 11.5.0.63 | none |
| ONNX Runtime | `onnxruntime-gpu` 1.30.0 (built for CUDA 13.0) | 1.29 or 1.30, chosen by ModelOpt |
| ONNX | 1.21.x | 1.21.x (required by ModelOpt) |
| ModelOpt | none | `nvidia-modelopt[onnx]` 0.49.0 |
| Ultralytics | 8.4.255 | none |
| OpenCV | newest 4.x, not 5.x | same |
| Others | `pycocotools` 2.0.11, `lap` 0.5.14, `PyNvVideoCodec` 3.0.0, `nvidia-ml-py` | none |

- PyTorch's CUDA 13.0 builds still include the T4's GPU generation (compute capability 7.5), and TensorRT 11 supports it.
- With CUDA 13 the two environments no longer clash over ONNX Runtime. Keep them separate anyway, so
  ModelOpt's dependencies cannot change the speed tests.
- These are newer than the published setup (TensorRT 11.1, CUDA 12). That is why the old runtimes are run again.
- If Colab's driver is older than version 580, use the CUDA 12 set: PyTorch 2.14.1 for CUDA 12.6, `tensorrt-cu12`
  11.5.0.63 and `onnxruntime-gpu` 1.26.0.
- The full lists are in `requirements/*.lock.txt`. All three sets resolve together for Linux, but have not been installed
  on Colab yet. Part 1 tests them before anything else.

---

## 3. What you need to do first

- [x] **Rename the GitHub repo** to `dashcam-inference-bench`.
- [ ] **Approve pushing `cleanup`** once the new code is ready. Colab must run a pushed commit.
- [ ] **Check Google Drive space:** about 5 GB free. The frames take 3.1 GB and the BDD100K files 0.8 GB.
- [ ] **Check the clip is on Drive** at `MyDrive/Colab Notebooks/car_clip.mp4`. Your local copy is 551,498,034 bytes.

---

## 4. Code to build

One shared benchmark program replaces the copied loop in each runner. The old runner scripts stay unchanged because
part 2 uses them to link the new numbers to the published ones.

### 4.1 Shared code in `src/`

| File | What it does |
| --- | --- |
| `src/session.py` (new) | Checks for a T4 and stops otherwise. Creates a session ID on Colab's local disk, so a new machine always gets a new ID. Records GPU, driver, CPU, core count, memory, package versions and git commit |
| `src/results.py` (new) | Saves one folder per run, first to a temporary name and then renamed, so a half-written run is never counted. Copies it to Drive and answers "is this run finished in this session?" |
| `src/gpu_monitor.py` (new) | Runs `nvidia-smi` as a separate process twice a second: temperature, clock speed, power, use, memory and reasons for slowing down |
| `src/frames.py` (new) | Decodes once into `frames_640.npy` (2,516 × 640 × 640 × 3, 8-bit, 3.1 GB) with a JSON file of padding, size, frame rate and checksum. Loads it fully into memory before timing |
| `src/backends.py` (new) | One class per runtime with the same three calls: `load`, `upload(array)`, `run()` returning raw predictions on the GPU |
| `src/schedule.py` (new) | Shuffled block order from a seed. No GPU code, so it can be tested locally |
| `src/gpu_preprocessing.py` (new) | Sends the 8-bit image and converts it on the GPU. Also resizes a full 4K frame on the GPU |
| `src/matching.py` (new) | Matches two sets of detections by class and overlap |
| `src/coco_eval.py` (new) | Class mappings, result format, mAP and the paired resampling used for error ranges |
| `src/live.py` (new) | Timed frame source, fixed-size queue and drop counting. Uses a replaceable clock so tests do not wait |
| `src/tracking.py` (new) | Small wrapper around the Ultralytics ByteTrack tracker |
| `src/postprocessing.py` (edit) | Adds `multi_label` and `max_candidates` options to `run_nms`. Defaults must give the same boxes as today |
| `src/trt_runner.py` (edit) | Raises an error if inference fails (today the result is ignored) and accepts input already on the GPU. The original runner keeps its extra GPU-to-GPU copy, so it stays comparable with the published run |
| `src/precision.py` (edit) | Adds options to keep chosen layers out of INT8. Records which settings built each model |

**Backend details that matter**

- **ONNX Runtime:** bind its input and output to GPU memory. Stop if the session is not using the GPU; today it only warns.
- **PyTorch fused:** call Ultralytics' `fuse()`. Check that its boxes match the unfused model.
- **TensorRT:** read the engine's saved details and refuse an engine built for another GPU or TensorRT version.
- **Upload:** use the same copy method for every runtime. Their upload times should then agree, which is a useful check.

### 4.2 Scripts

| Script | Main options | Output |
| --- | --- | --- |
| `prepare_frames.py` (new) | `--video --output` | Frame file and checksum |
| `get_datasets.py` (new) | `--coco --calibration --bdd` | COCO val2017, 200 calibration and 500 tuning images from COCO train, BDD100K validation |
| `convert_onnx.py` (new) | `--onnx --fp16 --int8 --exclude-head` | FP16 and INT8 ONNX models. Runs in the conversion environment |
| `build_tensorrt_engine.py` (edit) | adds `--prebuilt` | Engines, details and a layer-by-layer precision report |
| `run_once.py` (new) | `--backend --frames --prep --depth --decode-load` | One run: timings, summary, environment, GPU log |
| `run_suite.py` (new) | `--suite speed\|overlap\|prep\|decode --repeats 5 --seed` | Runs `run_once.py` in shuffled blocks and skips finished runs |
| `measure_memory.py` (new) | `--backend` | GPU memory for each runtime in a fresh process |
| `save_detections.py` (new) | `--backend --dataset clip\|coco\|bdd\|tune` | Detections for later scoring |
| `compare_detections.py` (new) | `--reference --candidate` | Match rates against PyTorch |
| `score_accuracy.py` (new) | `--dataset --detections` | mAP, per-class scores and error ranges |
| `run_live.py` (new) | `--source cached\|cpu\|gpu --fps --backend --track` | Dropped frames and capture-to-result time |
| `measure_tracking.py` (new) | `--backend` | Tracking time and track counts |
| `make_demo.py` (new) | `--start --seconds` | Annotated MP4 and GIF |
| `summarize.py` (new) | `--results` | Every final table and chart, plus `findings.json` |

`summarize.py` needs no GPU. It runs on your Mac, so conclusions can be redone without Colab.

### 4.3 Notebooks

Five short notebooks, `colab_1_prepare.ipynb` to `colab_5_live.ipynb`. They only set up, run scripts and show
results. Each one starts with the same steps: check the GPU, mount Drive, clone one fixed commit, install the pinned
packages, restore files from Drive and check their checksums.

- Put the speed environment first on `PATH`, so cells can still use `!python3 scripts/...`. The existing notebook
  test only recognizes that form.
- Write script options as `add_argument('--name', ...)` with single quotes, which the same test expects.
- Delete `runner_batch03.ipynb`, because parts 1–3 replace it. Keep `runner_batch02.ipynb` as a record of the
  published round, with a note that its pinned package is gone.

### 4.4 Tests that need no GPU

| Test | What it proves |
| --- | --- |
| Shuffled order | Every block has every setup once, and the same seed gives the same order |
| Saving and resuming | Half-written runs are ignored. Runs from another session are never reused in a speed comparison |
| Wrong GPU | Anything except a T4 stops the run |
| Box filter | Default results are unchanged. Scoring settings can return two classes for one box |
| Detection matching | Known boxes give known matched, missed, extra and wrong-class counts |
| COCO scoring | Perfect boxes score 1.0. Class numbers map correctly |
| BDD100K mapping | `motor`, `bike` and `person` map correctly. Riders are ignored, not counted as mistakes |
| Live source | With a fake clock, a slow model drops the expected number of frames and late frames count as late |
| GPU preparation | On the CPU, it gives the same values as the current code |
| Conclusion rules | Clear, unclear and missing results give the right wording |

**Full rehearsal on your Mac:** run every notebook step on 30 frames with the PyTorch and ONNX Runtime CPU
versions and a fake TensorRT backend. This should catch most mistakes before any Colab time is used. It cannot
test TensorRT, CUDA timing or hardware decoding. All packages and caches stay in a `.venv` inside the project.

---

## 5. Saving and resuming

```text
MyDrive/dashcam-bench/
├── lock/        package lists that worked, checksums
├── assets/      frames, ONNX models, engines and their details
├── datasets/    BDD100K validation files
└── runs/<suite>/<session id>/<block>_<setup>/
        timings.csv   summary.json   environment.json   gpu.csv
```

| Situation | Rule |
| --- | --- |
| Notebook restarts on the same machine | Skip finished runs and continue |
| New machine during a speed comparison (parts 2, 3 and 5) | Start that comparison again. Keep the old runs but never mix them in |
| New machine during part 1 or 4 | Continue. Accuracy does not depend on which T4 is used |
| A comparison is cut short twice | Use the session with the most complete blocks, if it has at least three, and state the number |
| Engine file from another TensorRT version | Refuse it and rebuild |
| Frame or model checksum differs | Stop |

---

## 6. The five Colab parts

Times are estimates from the published frame times plus loading. Expect about 6–8 hours in total.

### Part 1: Prepare (1–1.5 hours, can be split)

1. Check for the T4 and record the driver. Create both environments and save the package lists.
2. **Smoke test:** import every package, run one ONNX Runtime prediction on the GPU and build a tiny TensorRT engine. Fix version
   problems here, before the long steps.
3. Decode the clip and save the frames. Confirm there are 2,516.
4. Export YOLO11n and compare it with PyTorch on 20 frames (`export_onnx.py --validate`).
5. Download the calibration and tuning images.
6. Convert to FP16 and INT8 in the conversion environment. Watch memory, because INT8 calibration can use a lot.
7. Build three engines. Save size, build time and the layer precision report.
8. Check each engine on 100 frames against PyTorch, then score it on the 500 tuning images.
9. Copy everything to Drive.

**Continue only if all are true:**

- [ ] The ONNX models are really FP32, FP16 and INT8, and the engine reports show those types.
- [ ] The FP16 engine is clearly smaller than FP32. Last time they were 13.9 and 13.7 MB, which exposed the mistake.
- [ ] TensorRT FP32 finds at least 99% of PyTorch's detections.
- [ ] INT8 loses no more than 2 mAP points on the tuning images. If it loses more, follow the INT8 steps in section 8.

**Freeze the engines here.** Changing one later means repeating parts 2–5.

### Part 2: Speed (about 1–1.25 hours, one session)

1. Run the four original scripts once each (about 12 minutes). They show how today's setup compares with the published
   63, 85, 81 and 120 frames per second.
2. Run the seven runtimes in five shuffled blocks: 35 runs, about 45 minutes.
3. Measure GPU memory for each runtime in a fresh process.
4. **Frame 198 test:** play the clip twice in one process without warm-up. If frame 198 is slow only the first time, it is a setup
   cost. If it is slow both times, something in that frame causes it.

**Good enough if:** all 35 runs come from one session, upload times agree across runtimes, and the GPU log shows no
heat slowdown in some runs but not others.

### Part 4: Accuracy (about 1.25 hours, can be split; run before part 3)

**4A. Match on the clip.** Save detections for `pytorch`, `onnx` and the three engines. Compare at a 0.25 confidence
threshold and report:

- share of PyTorch detections found (same class, overlap of at least 0.5), and again at 0.9
- extra detections, average overlap and average confidence change
- how many misses are only a score falling just under the threshold (found again at 0.20)

This measures agreement with PyTorch, not correctness.

**4B. COCO val2017.** 5,000 images for PyTorch, FP32, FP16 and INT8.

- Settings: confidence 0.001, overlap 0.7, up to 300 boxes, several classes per box. These match the Ultralytics defaults.
- **Check PyTorch first.** Ultralytics publishes 39.5 mAP for this model. Expect 38.5–40.0, since this pipeline always
  pads to a square. Outside that range, run Ultralytics' own validation to find the fault, and do not score the engines yet.
- TensorRT FP32 should be within 0.2 points of PyTorch.
- Report mAP 50–95, mAP 50, results by object size, and the change from PyTorch with a 95% range. Get the range by resampling
  the same images for both engines 200 times.

**4C. BDD100K validation.** 10,000 images, 1280×720.

| BDD100K label | COCO class | Treatment |
| --- | --- | --- |
| person, car, truck, bus | same | Scored |
| motor, bike | motorcycle, bicycle | Scored |
| traffic light | traffic light | Scored |
| rider | person | Ignored area. COCO would call a rider a person, so neither reward nor punish it |
| train | train | Reported separately because there are likely very few |
| traffic sign | none | Left out. COCO only has stop signs |

The average uses the seven scored classes. Do not compare it with published BDD100K scores, because this model was
never trained on that dataset.

**Then choose the engine** using the rule in section 2 and write it to `chosen_engine.json`.

### Part 3: Pipeline (about 1.75 hours; split only between tests)

Start with one TensorRT FP32 run. If its median is within 5% of part 2, mark the session as matching. If not,
continue but compare results only within this session. Each test has its own control for this reason.

| Test | Setups (five shuffled blocks; three for 3E) | Runs |
| --- | --- | ---: |
| **3A. Overlap** | Depth 1, 2 and 3 × FP32 and the chosen engine | 30 |
| **3B. Frame preparation** | Current CPU method; CPU with pinned memory; 8-bit upload with GPU conversion | 15 |
| **3C. Full 4K frame** | Resize on the CPU; upload 4K and resize on the GPU (120 raw frames, repeated) | 10 |
| **3D. Decoding** | Four setups below × PyTorch and TensorRT FP32, 600 frames | 40 |
| **3E. Decoder speed** | CPU decoding alone and T4 hardware decoding alone, over the whole clip | 6 |

If the chosen engine is FP32, 3A needs only 15 runs.

**3D setups:** no decoding; decode and resize between frames (as in Batch 01); wait the same time without decoding; decode in a
separate process. How to read them:

| Pattern | Meaning |
| --- | --- |
| Waiting is as slow as decoding | The idle GPU causes the slowdown, not CPU competition |
| Waiting is fast, decoding is slow | CPU or memory competition causes it |
| Both add some delay | Report each share |
| Neither is slower | The study report's explanation is wrong and must be corrected |

**Also check:** GPU conversion must give the same detections as the CPU method. GPU resizing can differ slightly, so report its match
rate beside its speed.

### Part 5: Live video (about 1.25 hours; split only between tests)

Start with the same TensorRT FP32 check as part 3.

**How it works:** a source releases each frame at a fixed time. A queue holds two frames, and when it is full the oldest is
dropped. Result time is measured from when the frame *should* have arrived, so a source that falls behind cannot hide the delay.

| Test | Setups | Repeats |
| --- | --- | ---: |
| **5A. Saved frames** | 30, 60, 120 fps × FP32 and the chosen engine | 3 |
| **5B. CPU decoding** | 30, 60, 120 fps, chosen engine | 3 |
| **5C. T4 decoding** | 30, 60, 120 fps, chosen engine | 3 |
| **5D. Tracking cost** | ByteTrack on the whole clip, chosen engine | 5 |
| **5E. Tracking live** | 30, 60, 120 fps from saved frames | 3 |
| **5F. Demo** | 8–10 seconds with boxes and track numbers | 1 |

- Each run plays the clip once: 84, 42 or 21 seconds.
- Report dropped frames, and the median, 99th percentile and worst time from capture to result.
- "Keeps up" means at most 0.1% of frames dropped (2 of 2,516) in every repeat.
- Saved frames are already resized, so 5A leaves out decoding and resizing. Say so wherever 5A appears.
- ByteTrack uses boxes down to 0.1 confidence, below the usual 0.25. Measure the extra box filtering as part of its cost.
- There are no labelled tracks for this clip. Report time, number of tracks and their length, but not tracking accuracy.
- Hardware decoding converts colors differently from OpenCV. Check its match rate before using it.
- Save the demo GIF as `docs/demo.gif`, under 10 MB. `.gitignore` excludes MP4 files.

---

## 7. How to turn results into conclusions

**Rules, fixed before seeing any data**

1. Take each run's median frame time. Report the median of the five runs and their lowest and highest values.
2. To compare two setups, take their ratio inside each block. Say "faster" only if the 95% range of the five ratios
   (t-interval on log values) leaves out 1. Otherwise say "no clear difference".
3. Always give speed and accuracy together for FP16 and INT8.
4. For accuracy, say "loses X points" only if the 95% range leaves out 0.
5. Show the slowest frames (99th percentile) beside the median.
6. Report surprising and negative results too.

| Question | Compare | Expected (a guess, to be tested) | Sentence for the README |
| --- | --- | --- | --- |
| Which runtime is fastest? | Seven runtimes, whole pipeline | TensorRT FP16 or INT8 | "TensorRT ___ takes ___ ms per frame (range ___), ___× faster than PyTorch" |
| Was the PyTorch baseline fair? | `pytorch_fused` / `pytorch` | Fused is faster | "Merging layers alone makes PyTorch ___% faster" |
| `torch.compile` or ONNX Runtime? | `compile` / `onnx` | Close | "___ is faster" or "no clear difference" |
| What does FP16 give? | FP16 / FP32, and mAP change | Faster, under 0.2 points lost | "FP16 is ___× faster and loses ___ points" |
| What does INT8 give? | INT8 / FP16, and mAP change | Slightly faster, 0.5–2 points lost | "INT8 adds ___× and loses ___ points" |
| Does it hold for driving? | mAP change on BDD100K and COCO | Similar loss | "The loss on driving images is ___ points" |
| Does overlap help? | Depth 2 / depth 1, frames per second | Yes; depth 3 adds little | "Overlap raises throughput ___% and adds ___ ms delay" |
| Can preparation move to the GPU? | 3B and 3C | Saves 1–2 ms on small frames | "It cuts preparation from ___ to ___ ms" |
| Does decoding slow the model? | 3D | Unknown | From the pattern table in part 3 |
| Does it keep up live? | Drops at each rate | 60 yes; 120 only with the chosen engine | "It keeps up to ___ fps from saved frames and ___ with real decoding" |
| What does tracking cost? | Tracker on / off | 1–2 ms | "Tracking adds ___ ms per frame" |

**Final table**

| Engine | Median ms (range) | p99 ms | Frames per second | COCO mAP 50–95 | BDD100K mAP (7 classes) | Engine MB | GPU memory MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch | | | | | | n/a | |
| TensorRT FP32 | | | | | | | |
| TensorRT FP16 | | | | | | | |
| TensorRT INT8 | | | | | | | |

**Charts:** speed against accuracy (the main one), time per stage for each runtime, and capture-to-result time at each
frame rate. Every number and chart comes from `summarize.py`, never typed by hand.

---

## 8. If something fails

| Problem | What to do, in order |
| --- | --- |
| Colab gives another GPU | Disconnect and try later. Do not run anything |
| Packages clash | Try the CUDA 12 set from section 2. Then try TensorRT 11.1.0.106, the published release line |
| ONNX Runtime uses the CPU | Import PyTorch first, then call `onnxruntime.preload_dlls()`. Check that the CUDA versions match |
| FP16 gives empty or invalid boxes | Keep the final detection layers in FP32 and convert again |
| INT8 calibration runs out of memory | Unlikely: 200 images peaked at 2.3 GB in the rehearsal. Use `--calibration-images 100`, then `--per-node` (very slow) |
| INT8 loses more than 2 points | Try one change at a time, scored on the tuning images: (1) keep the detection head out of INT8 (`--exclude-head`), (2) `--calibration-method max`, (3) `--conv-only`. Use the first that passes. If none does, keep the best, add `--accept-int8-loss` to `check_ready.py` and report the loss |
| INT8 is not faster than FP16 | Report it. Optionally build INT8 with FP16 for the remaining layers, but only before part 2 |
| PyTorch mAP is outside 38.5–40.0 | Check class numbers, padding, thresholds and several classes per box |
| Hardware decoding fails | Report CPU decoding only and list the failure as a limit. It does not block the project |
| BDD100K server is down | Finish with COCO and list driving accuracy as a limit. Do not use unofficial copies |
| The session ends during part 2 | Follow section 5: start again, or use at least three complete blocks after two failures |

Why the INT8 head is the first suspect: the model's output mixes box positions (0–640) with scores (0–1). If both share one
INT8 scale, small scores can round to zero.

---

## 9. Build order

| Step | Work | Done when |
| --- | --- | --- |
| 1 | Session check, saving, schedule, frame file | Tests pass; an interrupted fake run resumes correctly |
| 2 | Backends, `run_once.py`, `run_suite.py`, GPU log | A 30-frame suite runs on the Mac CPU |
| 3 | Convert and build split, layer report, notebooks 1 and 2 | Conversion works on the CPU; notebook tests pass |
| 4 | **You: run parts 1 and 2** | Saved results are complete. I fix what the first GPU run shows |
| 5 | Matching, scoring, datasets, notebook 4 | Perfect boxes score 1.0; PyTorch scores sensibly on 50 images |
| 6 | Preparation, overlap and decoding tests, notebook 3 | Rehearsal passes |
| 7 | Live video, tracking, demo, notebook 5 | Fake-clock tests pass |
| 8 | **You: run parts 4, 3 and 5** | Saved results are complete |
| 9 | `summarize.py`, README, study report | All numbers trace back to a saved run |

Writing and testing the code locally should take me roughly 30–45 minutes, plus fixes after the first GPU run. Steps 5–7 do not depend
on step 4, so they can be written while part 1 runs.

**Bring back after each part:** the `runs/` folder from Drive, without the 3 GB of frames.

---

## 10. Closing the project

- [ ] Store results in `experiments/batch_03_speed_and_pipeline/`, `batch_04_accuracy/` and `batch_05_live/`. Commit summaries and
      compressed timings, not datasets, engines or images.
- [ ] Put the final table, main chart and demo in the README. Rewrite its "Limits" and remove "Next".
- [ ] Update `test_readme_speeds_match_raw_timings`. It currently requires the README to show the Batch 02 speeds.
- [ ] Update the study report: new rounds, the frame 198 answer, and whether decoding really slowed the model.
- [ ] Replace the loose versions in `requirements.txt` with the ones that worked.
- [ ] Confirm the tests pass on GitHub, then merge `cleanup` into `main`.
- [ ] Tag the release `v1.0` and state that the project is complete.

**Smallest version worth finishing:** parts 1, 2 and 4B. They answer the main question, which is how much accuracy the extra
speed costs. If time runs short, drop work in this order: 5E, 3C, 5C, 4C.

---

## Sources

Checked on 24 December 2026.

- [Colab's published package list](https://github.com/googlecolab/backend-info)
- [ONNX Runtime GPU releases](https://pypi.org/project/onnxruntime-gpu/#history) and
  [its CUDA guide](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- [TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html) and
  [engine inspection](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-tools.html)
- [ModelOpt 0.49.0](https://pypi.org/project/nvidia-modelopt/0.49.0/)
- [YOLO11 published accuracy](https://huggingface.co/Ultralytics/YOLO11)
- [BDD100K downloads](http://bdd-data.berkeley.edu/download.html) and [its license](http://128.32.162.150/bdd100k/LICENSE.txt)

**Not confirmed until part 1:** the driver version on Colab's T4 machines, that the pinned packages work together, and that
hardware decoding works inside Colab.
