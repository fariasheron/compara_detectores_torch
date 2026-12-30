"""Avaliação na foto inteira (o cenário real de uso).

Para cada foto de teste da dobra: fatia em janelas de TAMANHO_FATIA com
SOBREPOSICAO, roda o modelo em cada fatia, leva caixas e máscaras para as
coordenadas da foto e junta as partes de um mesmo inseto vistas em fatias
vizinhas (greedy NMM, como no SAHI). As métricas são calculadas pelo
pycocotools contra as anotações originais da foto:

    box mAP / mAP50 / mAP75 / AP_small / AP_medium
    mask mAP / mAP50 / mAP75 / AP_small / AP_medium   (modelos que segmentam)
    MAE, RMSE e F1 da contagem de insetos por foto, com o limiar de score
    escolhido antes nas fotos de validação da mesma dobra
    tempo médio por foto (fatiar + predizer + juntar; a 1ª foto é descartada como aquecimento)

Resultado em results/results_foto_inteira.csv; a contagem de cada foto de teste
fica em results/contagem_foto_inteira.csv (para testes pareados entre modelos).
"""
import copy
import csv
import os
import time

import cv2
import numpy as np

from Detectors.common import config_protocolo as C
from Detectors.common.dataset_utils import load_json
from Detectors.common.tiling import janelas, junta_predicoes, mascara_na_caixa, recorta_fatia

CSV_PATH = os.path.join('..', 'results', 'results_foto_inteira.csv')
CSV_CONTAGEM = os.path.join('..', 'results', 'contagem_foto_inteira.csv')
CABECALHO = ['ml', 'fold', 'box_mAP', 'box_mAP50', 'box_mAP75', 'box_AP_small', 'box_AP_medium',
             'mask_mAP', 'mask_mAP50', 'mask_mAP75', 'mask_AP_small', 'mask_AP_medium',
             'MAE', 'RMSE', 'F1_contagem', 'limiar_contagem', 'ms_por_foto', 'fatias_por_foto']


def prediz_foto(model_name, foto, model_path, dobra, limiar):
    """Predições juntadas de uma foto inteira (BGR). Devolve lista de
    {'xyxy', 'score', 'label', 'partes'} e o número de fatias."""
    from Detectors.predictors import predict

    h, w = foto.shape[:2]
    dets = []
    jans = janelas(w, h, C.TAMANHO_FATIA, C.SOBREPOSICAO)
    for jan in jans:
        x0, y0, x1, y1 = jan
        fatia = recorta_fatia(foto, jan, C.TAMANHO_FATIA)
        saida = predict(model_name, fatia, model_path, dobra, limiar)
        masks = saida.get('masks')
        for k, (bx, by, bw, bh, label, score) in enumerate(saida['boxes']):
            # recorta a caixa à parte real da fatia (sem o preenchimento preto)
            ax0, ay0 = max(0.0, bx), max(0.0, by)
            ax1, ay1 = min(float(x1 - x0), bx + bw), min(float(y1 - y0), by + bh)
            if ax1 <= ax0 or ay1 <= ay0:
                continue
            m, origem = None, None
            if masks is not None and len(masks) > k:
                ix0, iy0, ix1, iy1 = int(ax0), int(ay0), int(np.ceil(ax1)), int(np.ceil(ay1))
                m = np.asarray(masks[k], dtype=bool)[iy0:iy1, ix0:ix1]
                origem = (x0 + ix0, y0 + iy0)
            dets.append({'xyxy': [x0 + ax0, y0 + ay0, x0 + ax1, y0 + ay1], 'score': float(score),
                         'label': int(label), 'mask': m, 'mask_origem': origem})
    return junta_predicoes(dets, C.IOS_JUNCAO), len(jans)


def _coco_gt(dados):
    """Ground truth da foto. A caixa de cada inseto é recalculada a partir da
    máscara (caixa justa), como nas fatias: as caixas originais do dataset são
    folgadas e penalizariam injustamente o box mAP."""
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    d = copy.deepcopy(dados)
    d.setdefault('info', {})
    d.setdefault('licenses', [])
    tamanho = {img['id']: (img['height'], img['width']) for img in d['images']}
    for a in d['annotations']:
        a.setdefault('iscrowd', 0)
        seg = a.get('segmentation')
        if isinstance(seg, list) and seg:
            h, w = tamanho[a['image_id']]
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
            a['bbox'] = [float(v) for v in mask_utils.toBbox(rle)]
            a['area'] = float(mask_utils.area(rle))
        a.setdefault('area', float(a['bbox'][2] * a['bbox'][3]))
    gt = COCO()
    gt.dataset = d
    gt.createIndex()
    return gt


def _coco_eval(gt, resultados, tipo):
    from pycocotools.cocoeval import COCOeval
    if not resultados:
        return [0.0] * 6
    dt = gt.loadRes(resultados)
    ev = COCOeval(gt, dt, tipo)
    ev.params.maxDets = [1, 10, C.MAX_DETECCOES_FOTO]
    ev.evaluate()
    ev.accumulate()
    # AP calculado direto da matriz de precisão [IoU, recall, classe, área, maxDets]:
    # o summarize() do pycocotools fixa 100 detecções no mAP principal e
    # devolve -1 quando maxDets não contém 100.
    prec = ev.eval['precision']
    ious = ev.params.iouThrs

    def ap(iou=None, area=0):
        p = prec[:, :, :, area, -1] if iou is None else prec[np.isclose(ious, iou), :, :, area, -1]
        p = p[p > -1]
        return float(p.mean()) if p.size else 0.0

    # mAP50-95, mAP50, mAP75, AP small, AP medium, AP large
    return [ap(), ap(0.5), ap(0.75), ap(area=1), ap(area=2), ap(area=3)]


def f1_contagem(preditos, reais):
    """F1 de contagem (Genaev et al. 2026): em cada foto, TP = min(real, predito);
    somando as fotos, F1 = 2 TP / (preditos + reais)."""
    total = sum(preditos) + sum(reais)
    return 2 * sum(min(p, r) for p, r in zip(preditos, reais)) / total if total else 1.0


def escolhe_limiar(scores_por_foto, reais, limiares=C.LIMIARES_CONTAGEM):
    """Limiar de maior F1 de contagem; no empate, o de menor MAE e, persistindo,
    o do meio dos empatados. Devolve (limiar, F1)."""
    notas = []
    for t in limiares:
        preditos = [int((np.asarray(s) >= t).sum()) for s in scores_por_foto]
        mae = float(np.mean([abs(p - r) for p, r in zip(preditos, reais)])) if reais else 0.0
        notas.append((round(f1_contagem(preditos, reais), 12), -round(mae, 12), t))
    melhor = max(n[:2] for n in notas)
    empatados = [n[2] for n in notas if n[:2] == melhor]
    return empatados[len(empatados) // 2], melhor[0]


def _le_foto(img):
    return cv2.imread(os.path.join(C.FOTOS_DIR, 'train', img['file_name']))


def limiar_da_validacao(model_name, model_path, dobra):
    """Roda o modelo nas fotos inteiras de validação e escolhe o limiar de contagem."""
    val = load_json(os.path.join(C.FOTOS_DIR, 'filesJSON', f'{dobra}_val.json'))
    por_foto = {img['id']: 0 for img in val['images']}
    for a in val['annotations']:
        por_foto[a['image_id']] += 1
    scores, reais = [], []
    for n, img in enumerate(val['images']):
        dets, _ = prediz_foto(model_name, _le_foto(img), model_path, dobra, C.LIMIAR_SCORE_MAP)
        scores.append([d['score'] for d in dets])
        reais.append(por_foto[img['id']])
        print(f"\r[{model_name} {dobra}] validação {n + 1}/{len(val['images'])}", end='', flush=True)
    print()
    return escolhe_limiar(scores, reais)[0]


def avalia_fotos(model_name, model_path, dobra, escrever_csv=True):
    from pycocotools import mask as mask_utils

    teste = load_json(os.path.join(C.FOTOS_DIR, 'filesJSON', f'{dobra}_test.json'))
    gt = _coco_gt(teste)
    limiar = limiar_da_validacao(model_name, model_path, dobra)
    res_box, res_seg, tempos, contagens = [], [], [], []
    segmenta = False
    n_fatias = 0

    for n, img in enumerate(teste['images']):
        foto = _le_foto(img)
        h, w = foto.shape[:2]
        t0 = time.perf_counter()
        dets, n_fatias = prediz_foto(model_name, foto, model_path, dobra, C.LIMIAR_SCORE_MAP)
        if n > 0:
            tempos.append(time.perf_counter() - t0)

        n_pred = 0
        for d in dets:
            x0, y0, x1, y1 = d['xyxy']
            caixa = [x0, y0, x1 - x0, y1 - y0]
            res_box.append({'image_id': img['id'], 'category_id': d['label'], 'bbox': caixa, 'score': d['score']})
            if d['partes']:
                segmenta = True
                m, (mx, my) = mascara_na_caixa(d['partes'], d['xyxy'])
                canvas = np.zeros((h, w), dtype=np.uint8, order='F')
                hh, ww = min(m.shape[0], h - my), min(m.shape[1], w - mx)
                canvas[my:my + hh, mx:mx + ww] = m[:hh, :ww]
                rle = mask_utils.encode(canvas)
                rle['counts'] = rle['counts'].decode('ascii')
                res_seg.append({'image_id': img['id'], 'category_id': d['label'], 'segmentation': rle,
                                'score': d['score']})
            if d['score'] >= limiar:
                n_pred += 1
        n_gt = len(gt.getAnnIds(imgIds=[img['id']]))
        contagens.append((img['file_name'], n_gt, n_pred))
        print(f"\r[{model_name} {dobra}] foto {n + 1}/{len(teste['images'])}", end='', flush=True)
    print()

    box = _coco_eval(gt, res_box, 'bbox')
    seg = _coco_eval(gt, res_seg, 'segm') if segmenta else [None] * 6
    erros = np.array([p - r for _, r, p in contagens], dtype=float)
    linha = {
        'ml': model_name, 'fold': dobra,
        'box_mAP': box[0], 'box_mAP50': box[1], 'box_mAP75': box[2], 'box_AP_small': box[3], 'box_AP_medium': box[4],
        'mask_mAP': seg[0], 'mask_mAP50': seg[1], 'mask_mAP75': seg[2], 'mask_AP_small': seg[3],
        'mask_AP_medium': seg[4],
        'MAE': float(np.abs(erros).mean()) if len(erros) else 0.0,
        'RMSE': float(np.sqrt((erros ** 2).mean())) if len(erros) else 0.0,
        'F1_contagem': f1_contagem([p for _, _, p in contagens], [r for _, r, _ in contagens]),
        'limiar_contagem': limiar,
        'ms_por_foto': 1000 * float(np.mean(tempos)) if tempos else None,
        'fatias_por_foto': n_fatias,
    }
    if escrever_csv:
        novo = not os.path.isfile(CSV_PATH)
        os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
        with open(CSV_PATH, 'a', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=CABECALHO)
            if novo:
                wr.writeheader()
            wr.writerow(linha)
        novo = not os.path.isfile(CSV_CONTAGEM)
        with open(CSV_CONTAGEM, 'a', newline='') as f:
            wr = csv.writer(f)
            if novo:
                wr.writerow(['ml', 'fold', 'foto', 'real', 'predito'])
            wr.writerows([model_name, dobra, nome, r, p] for nome, r, p in contagens)
    return linha
