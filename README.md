# Dashcam Inference Bench

How fast can an object detector run on dashcam video, and which runtime gets it there? This project
runs the same pretrained YOLO11n model through four runtimes on one NVIDIA T4 GPU and measures each
stage of the pipeline.

**Result:** TensorRT cut median inference time from 10.5 ms to 4.3 ms compared with standard PyTorch.
The full pipeline (preprocessing, inference and postprocessing) went from 63 to 120 frames per second.

## Results

| Runtime | Inference, median | Inference, p99 | Full pipeline, mean | Frames per second |
| --- | ---: | ---: | ---: | ---: |
| PyTorch | 10.5 ms | 20.5 ms | 16.0 ms | 63 |
| PyTorch with `torch.compile` | 6.8 ms | 13.9 ms | 11.7 ms | 85 |
| ONNX Runtime on GPU | 7.6 ms | 10.9 ms | 12.3 ms | 81 |
| **TensorRT FP32** | **4.3 ms** | **6.2 ms** | **8.3 ms** | **120** |

*4K dashcam clip, 2,496 frames per runtime at 640×640, batch size 1, on a Google Colab T4. Video decoding is not
included. Copying each frame to the GPU counts as preprocessing for PyTorch but as inference for ONNX
Runtime and TensorRT, so the full-pipeline columns are the fairest comparison.*

![Median and 99th percentile pipeline time for four runtimes](docs/latency.png)

## What I learned

- **Measure the right thing first.** In the first round, every runtime landed at 13–14 frames per
  second because reading video took about 70% of the time and hid the differences.
- **Check what is really running.** ONNX Runtime had silently fallen back to the CPU. The second round
  confirmed that it ran on the GPU.
- **Check the precision too.** The engine labelled "FP16" was built as FP32, because TensorRT 11 removed
  the setting the build script relied on. Its timings match the FP32 engine, so they only show that the
  measurement repeats. FP16 has not been tested yet.
- **`torch.compile` is a cheap win.** It cut mean inference time by 36% without exporting the model, though
  ONNX Runtime had fewer slow frames.

The [study report](experiments/STUDY_REPORT.md) has the full method, both rounds and the stage
breakdown.

## Limits

- Speed only: detection accuracy was not compared across runtimes.
- One model, one GPU, one video, one run per runtime.
- FP16 and INT8 have not been timed. The model conversion was checked on a CPU, but the engines have not been
  built or run on a GPU yet.

## Next

1. Time FP16 and INT8 beside the other runtimes, five shuffled repeats each ([part 1](notebooks/colab_1_prepare.ipynb)
   and [part 2](notebooks/colab_2_speed.ipynb) are ready to run).
2. Measure how much accuracy each precision loses, on labelled images.
3. Test overlapped frames and video decoding.
4. Test live video: dropped frames and time from capture to result.

The [plan](docs/colab_plan.md) has the details.

## Run it

Needs a GPU. The notebooks are set up for Google Colab with a T4 runtime.

1. Provide a dashcam clip as described in [`data/README.md`](data/README.md). The video is not included.
2. Run [`notebooks/colab_1_prepare.ipynb`](notebooks/colab_1_prepare.ipynb). It installs pinned packages, then builds
   and checks the TensorRT engines.
3. Run [`notebooks/colab_2_speed.ipynb`](notebooks/colab_2_speed.ipynb). It times every runtime and prints the results.

`runner_batch02.ipynb` produced the results above. It is kept as a record and no longer installs.

## Repository

| Path | Contents |
| --- | --- |
| `experiments/` | Study report, timing data and charts for each round |
| `notebooks/` | Colab notebooks: Batch 02 (published results), then parts 1 and 2 of the next round |
| `requirements/` | Exact package versions for the Colab notebooks |
| `scripts/` | Export, engine build, benchmark and plotting scripts |
| `src/` | Shared video, preprocessing, precision, timing and metrics code |
| `tests/` | Tests that run without a GPU: `pip install -r requirements-test.txt && pytest` |
| `docs/` | Results chart and the original scope |

## License

Code: [MIT](LICENSE). The YOLO11n model and the Ultralytics package have their own license (AGPL-3.0).
