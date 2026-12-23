import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from src.precision import onnx_precision, require_precision


def save_model(path, precision):
    weights = np.ones((1, 1, 3, 3))
    kind = TensorProto.FLOAT16 if precision == 'fp16' else TensorProto.FLOAT
    nodes, name = [], 'weights'
    if precision == 'int8':
        initializers = [
            numpy_helper.from_array(weights.astype(np.int8), 'weights_int8'),
            numpy_helper.from_array(np.float32(0.1), 'scale'),
        ]
        nodes.append(helper.make_node('DequantizeLinear', ['weights_int8', 'scale'], ['weights']))
    else:
        initializers = [numpy_helper.from_array(weights.astype(np.float16 if precision == 'fp16' else np.float32), name)]
    nodes.append(helper.make_node('Conv', ['x', name], ['y']))
    graph = helper.make_graph(
        nodes, 'test',
        [helper.make_tensor_value_info('x', kind, [1, 1, 8, 8])],
        [helper.make_tensor_value_info('y', kind, [1, 1, 6, 6])],
        initializers,
    )
    onnx.save(helper.make_model(graph), path)


@pytest.mark.parametrize('precision', ['fp32', 'fp16', 'int8'])
def test_reads_real_precision(tmp_path, precision):
    path = str(tmp_path / 'model.onnx')
    save_model(path, precision)
    assert onnx_precision(path) == precision


def test_refuses_a_mislabelled_model(tmp_path):
    path = str(tmp_path / 'model_fp16.onnx')
    save_model(path, 'fp32')
    with pytest.raises(RuntimeError, match='is fp32, not fp16'):
        require_precision(path, 'fp16')
