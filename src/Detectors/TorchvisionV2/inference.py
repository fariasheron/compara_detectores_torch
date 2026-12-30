import cv2
import numpy as np
import torch

from Detectors.TorchvisionV2 import config
from Detectors.TorchvisionV2.model import build_model
from Detectors.common.config_protocolo import LIMIAR_SCORE_MAP
from Detectors.common.dataset_utils import num_classes_torchvision

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_cache = {}


def _load(arch, model_path):
    key = (arch, model_path)
    if key not in _cache:
        model = build_model(arch, num_classes_torchvision(), config.MIN_SIZE, config.MAX_SIZE, pretrained=False,
                            score_thresh=LIMIAR_SCORE_MAP)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.to(DEVICE).eval()
        _cache.clear()
        _cache[key] = model
    return _cache[key]


def resultTorchvisionV2(arch, frame, model_path, threshold):
    """Predição de uma imagem (BGR). Mesmo formato de saída do YOLO26;
    'masks' é None para o Faster R-CNN."""
    return prediz(_load(arch, model_path), arch, frame, threshold)


@torch.no_grad()
def prediz(model, arch, frame, threshold):
    """Predição com um modelo já carregado (usado também durante o treino)."""
    model.eval()
    device = next(model.parameters()).device
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
    out = model([tensor])[0]

    keep = (out['scores'] > threshold).cpu().numpy()
    xyxy = out['boxes'].cpu().numpy()[keep]
    labels = out['labels'].cpu().numpy()[keep]
    scores = out['scores'].cpu().numpy()[keep]
    boxes = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]), int(l), float(s)]
             for b, l, s in zip(xyxy, labels, scores)]

    masks = None
    if arch == 'mask':
        masks = out['masks'].cpu().numpy()[keep][:, 0] > 0.5
    return {'boxes': boxes, 'masks': masks}
