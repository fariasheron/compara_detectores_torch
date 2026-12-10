import numpy as np

from Detectors.common.dataset_utils import used_category_ids

_cache = {}


def _load(model_path):
    if model_path not in _cache:
        from ultralytics import YOLO
        _cache.clear()  # mantém um modelo por vez na memória
        _cache[model_path] = YOLO(model_path)
    return _cache[model_path]


def resultYOLO26(frame, model_path, threshold):
    """Predição de uma imagem (BGR, como lida pelo cv2).

    Devolve {'boxes': [[x, y, w, h, category_id, score], ...],
             'masks': array bool (N, H, W)}.
    """
    return prediz(_load(model_path), frame, threshold)


def prediz(model, frame, threshold):
    """Predição com um YOLO já carregado (usado também durante o treino)."""
    ids = used_category_ids()
    r = model.predict(frame, conf=threshold, retina_masks=True, verbose=False)[0]

    boxes, keep = [], []
    if r.boxes is not None:
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for i, (b, s, c) in enumerate(zip(xyxy, conf, cls)):
            if s > threshold:
                boxes.append([float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]),
                              int(ids[c]), float(s)])
                keep.append(i)

    h, w = frame.shape[:2]
    if r.masks is not None and keep:
        masks = r.masks.data.cpu().numpy()[keep] > 0.5
    else:
        masks = np.zeros((0, h, w), dtype=bool)
    return {'boxes': boxes, 'masks': masks}
