# Real-Time Driving Perception: Inference Optimization

How fast can an object detector run on dashcam video, and which runtime gets it there? This project
runs the same pretrained YOLO11n model through five runtimes on one NVIDIA T4 GPU and measures each
stage of the pipeline.

**Result:** TensorRT cut median inference time from 10.5 ms to 4.3 ms compared with standard PyTorch.
The full pipeline (preprocessing, inference and postprocessing) went from 63 to 121 frames per second.

## Results

| Runtime | Inference, median | Inference, p99 | Full pipeline, mean | Frames per second |
| --- | ---: | ---: | ---: | ---: |
| PyTorch | 10.5 ms | 20.5 ms | 16.0 ms | 63 |
| PyTorch with `torch.compile` | 6.8 ms | 13.9 ms | 11.7 ms | 85 |
| ONNX Runtime on GPU | 7.6 ms | 10.9 ms | 12.3 ms | 81 |
| TensorRT FP32 | 4.3 ms | 6.2 ms | 8.3 ms | 120 |
| **TensorRT FP16** | **4.3 ms** | **5.9 ms** | **8.3 ms** | **121** |

*2,496 frames per runtime at 640×640, batch size 1, on a Google Colab T4. Video decoding is not
included.*

![Pipeline latency by runtime: median, p90 and p99](experiments/batch_02_pipeline_fixes/b02_latency_percentiles.png)

## What I learned

- **Measure the right thing first.** In the first round, every runtime landed at 13–14 frames per
  second because reading video took about 70% of the time and hid the differences.
- **Check what is really running.** ONNX Runtime had silently fallen back to the CPU. The second round
  confirmed that it ran on the GPU.
- **FP16 didn't help here.** On this small model at batch size 1, TensorRT FP16 was no faster than FP32.
- **`torch.compile` is a cheap win.** It cut mean inference time by 36% without exporting the model.

The [study report](experiments/STUDY_REPORT.md) has the full method, both rounds and the stage
breakdown.

## Limits

- Speed only: detection accuracy was not compared across runtimes.
- One model, one GPU, one video, one run per runtime.
- An INT8 engine and overlapped GPU streams are written but have not been measured yet.

## Run it

Needs a GPU. The notebooks are set up for Google Colab with a T4 runtime.

1. Open [`notebooks/runner_batch02.ipynb`](notebooks/runner_batch02.ipynb) in Colab.
2. Provide a dashcam clip as described in [`data/README.md`](data/README.md). The video is not included.
3. Run the cells in order. They export the model, build the TensorRT engines, run all five runtimes
   and draw the charts.

## Repository

| Path | Contents |
| --- | --- |
| `experiments/` | Study report, timing data and charts for each round |
| `notebooks/` | Colab notebooks, one per round |
| `scripts/` | Export, engine build, benchmark and plotting scripts |
| `src/` | Shared video, preprocessing, timing and metrics code |

## License

Code: [MIT](LICENSE). The YOLO11n model and the Ultralytics package have their own license (AGPL-3.0).
