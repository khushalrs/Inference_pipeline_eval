import numpy as np
import pytest
import torch

from src.metrics import compute_stats, fps_from_mean_ms
from src.postprocessing import run_nms, scale_boxes
from src.preprocessing import letterbox, to_numpy_input, to_tensor


def test_letterbox_keeps_shape_and_centres_wide_video():
    padded, ratio, pad = letterbox(np.zeros((2160, 3840, 3), dtype=np.uint8))
    assert padded.shape == (640, 640, 3)
    assert ratio == pytest.approx(1 / 6)
    assert pad == (0, 140)
    assert (padded[:140] == 114).all() and (padded[140:500] == 0).all()


def test_boxes_return_to_original_coordinates():
    _, ratio, pad = letterbox(np.zeros((2160, 3840, 3), dtype=np.uint8))
    original = torch.tensor([[600.0, 300.0, 1200.0, 900.0]])
    in_model = original * ratio + torch.tensor([pad[0], pad[1], pad[0], pad[1]])
    torch.testing.assert_close(scale_boxes(in_model, (2160, 3840), pad=pad), original, atol=1e-2, rtol=0)


def test_torch_and_numpy_inputs_match():
    image = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    np.testing.assert_allclose(to_tensor(image, 'cpu').numpy(), to_numpy_input(image), atol=1e-6)


def test_nms_drops_overlaps_and_low_scores_but_keeps_other_classes():
    # Columns: centre x, centre y, width, height, score for class 0, score for class 1.
    boxes = [
        [100, 100, 50, 50, 0.9, 0.0],
        [102, 100, 50, 50, 0.8, 0.0],  # overlaps the first, same class
        [100, 100, 50, 50, 0.0, 0.7],  # same place, other class
        [300, 300, 50, 50, 0.1, 0.0],  # below the threshold
    ]
    kept = run_nms(torch.tensor(boxes).T.unsqueeze(0))[0]
    assert [(int(row[5]), round(float(row[4]), 1)) for row in kept] == [(0, 0.9), (1, 0.7)]


def test_stats():
    stats = compute_stats(list(range(1, 101)))
    assert (stats['count'], stats['mean_ms'], stats['p50_ms']) == (100, 50.5, 50.5)
    assert fps_from_mean_ms(8.0) == 125
