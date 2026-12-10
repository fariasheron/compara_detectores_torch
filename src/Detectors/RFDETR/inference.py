import cv2
import numpy as np
from PIL import Image

from Detectors.common.dataset_utils import used_category_ids
from Detectors.RFDETR import config

_cache = {}


def _load(model_path):
    if model_path not in _cache:
        import rfdetr
        cls = getattr(rfdetr, f'RFDETRSeg{config.SIZE}')
        _cache.clear()
        _cache[model_path] = cls.from_checkpoint(model_path)
    return _cache[model_path]


def resultRFDETR(frame, model_path, threshold):
    """Predição de uma imagem (BGR). Mesmo formato de saída do YOLO26."""
    model = _load(model_path)
    ids = used_category_ids()
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    det = model.predict(image, threshold=threshold)

    boxes = []
    for (x1, y1, x2, y2), s, c in zip(det.xyxy, det.confidence, det.class_id):
        boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1), int(ids[int(c)]), float(s)])

    h, w = frame.shape[:2]
    masks = det.mask if det.mask is not None else np.zeros((0, h, w), dtype=bool)
    return {'boxes': boxes, 'masks': np.asarray(masks, dtype=bool)}
