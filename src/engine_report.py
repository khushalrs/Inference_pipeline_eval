"""Count the number types a TensorRT engine really uses, from its layer list."""

from collections import Counter

NAMES = {'int8': 'int8', 'half': 'fp16', 'float16': 'fp16', 'fp16': 'fp16', 'float': 'fp32', 'float32': 'fp32', 'fp32': 'fp32'}


def _precision(tensor: dict) -> str:
    kind = str(tensor.get('Datatype') or tensor.get('Format/Datatype') or '').lower()
    return NAMES.get(kind, kind or 'unknown')


def count_precisions(report: dict) -> dict:
    """Return {'all': {precision: layers}, 'convolution': {precision: layers}}, judged by each layer's first input."""
    counts = {'all': Counter(), 'convolution': Counter()}
    for layer in report.get('Layers', []):
        if not isinstance(layer, dict) or not layer.get('Inputs'):
            continue
        precision = _precision(layer['Inputs'][0])
        counts['all'][precision] += 1
        if 'conv' in f'{layer.get("LayerType", "")} {layer.get("Name", "")}'.lower():
            counts['convolution'][precision] += 1
    return {group: dict(counter) for group, counter in counts.items()}
