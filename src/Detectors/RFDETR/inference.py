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
    return prediz(_load(model_path), frame, threshold)


def prediz(model, frame, threshold):
    """Predição com um RF-DETR já carregado (usado também durante o treino)."""
    ids = used_category_ids()
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    det = model.predict(image, threshold=threshold)

    boxes, keep = [], []
    for k, ((x1, y1, x2, y2), s, c) in enumerate(zip(det.xyxy, det.confidence, det.class_id)):
        if not 0 <= int(c) < len(ids):  # saída sem classe correspondente no dataset (ex.: início do treino)
            continue
        boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1), int(ids[int(c)]), float(s)])
        keep.append(k)

    h, w = frame.shape[:2]
    if det.mask is not None and keep:
        masks = np.asarray(det.mask, dtype=bool)[keep]
    else:
        masks = np.zeros((0, h, w), dtype=bool)
    return {'boxes': boxes, 'masks': masks}
