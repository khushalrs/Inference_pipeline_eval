import json

import numpy as np
import pytest
import torch

from src import detections
from src.coco_eval import COCO_IDS, score
from src.matching import compare
from src.postprocessing import run_nms


def boxes(*rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def test_matching_counts():
    reference = boxes(
        [0, 0, 10, 10, 0.9, 0],      # found
        [20, 20, 30, 30, 0.9, 0],    # found, but with another class
        [40, 40, 50, 50, 0.26, 0],   # found just below the threshold
        [60, 60, 70, 70, 0.9, 0],    # missed
        [0, 0, 10, 10, 0.1, 0],      # too weak to count
    )
    candidate = boxes(
        [0, 0, 10, 10, 0.8, 0],
        [20, 20, 30, 30, 0.9, 1],
        [40, 40, 50, 50, 0.22, 0],
        [80, 80, 90, 90, 0.9, 0],
    )
    result = compare([reference], [candidate])
    assert (result['reference_boxes'], result['found'], result['missed'], result['extra']) == (4, 1, 3, 2)
    assert result['missed_but_just_below_threshold'] == 1
    assert result['missed_with_another_class'] == 1
    assert result['mean_overlap'] == pytest.approx(1)
    assert result['mean_confidence_change'] == pytest.approx(0.1)


def test_one_box_cannot_match_twice():
    twice = boxes([0, 0, 10, 10, 0.9, 0], [0, 0, 10, 9, 0.8, 0])
    assert compare([twice], [twice[:1]])['found'] == 1


def test_images_without_boxes():
    empty = boxes()
    assert compare([empty], [empty])['found_share'] is None
    assert compare([empty], [boxes([0, 0, 1, 1, 0.9, 0])])['extra'] == 1


def test_detection_files_keep_empty_images(tmp_path):
    saved = [boxes(), boxes([1, 2, 3, 4, 0.5, 6]), boxes()]
    detections.save(tmp_path / 'd.npz', [7, 8, 9], saved, {'backend': 'onnx'})
    loaded, details = detections.load(tmp_path / 'd.npz')
    assert list(loaded) == [7, 8, 9] and details == {'backend': 'onnx'}
    for before, after in zip(saved, loaded.values()):
        np.testing.assert_array_equal(before, after)


def test_coco_score(tmp_path):
    pytest.importorskip('pycocotools')
    assert len(COCO_IDS) == 80 and COCO_IDS[0] == 1 and COCO_IDS[79] == 90
    labels = {
        'images': [{'id': 5, 'width': 200, 'height': 200, 'file_name': 'a.jpg'}],
        'categories': [{'id': 1, 'name': 'person'}, {'id': 90, 'name': 'toothbrush'}],
        'annotations': [
            {'id': 1, 'image_id': 5, 'category_id': 1, 'bbox': [10, 10, 50, 50], 'area': 2500, 'iscrowd': 0},
            {'id': 2, 'image_id': 5, 'category_id': 90, 'bbox': [100, 100, 40, 40], 'area': 1600, 'iscrowd': 0},
        ],
    }
    path = tmp_path / 'labels.json'
    path.write_text(json.dumps(labels))
    perfect = boxes([10, 10, 60, 60, 0.9, 0], [100, 100, 140, 140, 0.9, 79])
    assert score(str(path), {5: perfect})['map'] == pytest.approx(100, abs=0.01)
    assert score(str(path), {5: perfect[:1]})['map'] == pytest.approx(50, abs=0.01)
    assert score(str(path), {5: boxes()})['map'] == 0


def test_scoring_settings_keep_two_classes_for_one_box():
    raw = torch.tensor([[100.0, 100, 50, 50, 0.9, 0.6]]).T.unsqueeze(0)
    assert len(run_nms(raw)[0]) == 1
    both = run_nms(raw, multi_label=True)[0]
    assert sorted(both[:, 5].tolist()) == [0, 1]
    assert len(run_nms(raw, multi_label=True, max_candidates=1)[0]) == 1
