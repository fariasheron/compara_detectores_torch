"""Desenho de predições e ground truth sobre uma fatia."""
import cv2
import numpy as np

from Detectors.common.dataset_utils import polygons_of

AZUL = (255, 128, 0)     # ground truth (BGR)
VERDE = (0, 220, 0)      # predição


def desenha(frame, gt_anns, preds, titulo=''):
    """frame: BGR. gt_anns: anotações COCO da fatia. preds: lista de
    {'bbox': [x, y, w, h], 'score', 'mask': bool HxW ou None}."""
    img = frame.copy()
    sobreposicao = img.copy()
    for p in preds:
        if p.get('mask') is not None:
            sobreposicao[p['mask']] = VERDE
    img = cv2.addWeighted(sobreposicao, 0.4, img, 0.6, 0)

    for a in gt_anns:
        for poly in polygons_of(a):
            pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
            cv2.polylines(img, [pts], True, AZUL, 1, cv2.LINE_AA)

    for p in preds:
        x, y, w, h = [int(round(v)) for v in p['bbox']]
        cv2.rectangle(img, (x, y), (x + w, y + h), VERDE, 1)
        cv2.putText(img, f"{p['score']:.2f}", (x, max(10, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, VERDE, 1,
                    cv2.LINE_AA)

    texto = f"{titulo}  GT: {len(gt_anns)}  Pred: {len(preds)}".strip()
    cv2.rectangle(img, (0, 0), (8 + 7 * len(texto), 18), (0, 0, 0), -1)
    cv2.putText(img, texto, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img
