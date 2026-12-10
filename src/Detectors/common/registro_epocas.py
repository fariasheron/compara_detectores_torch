"""Registro das predições ao longo do treino.

A cada época:
  - prediz um SUBCONJUNTO FIXO de fatias de validação (sorteado uma vez, com
    semente, misturando fatias sem inseto, com poucos e com muitos) e grava as
    predições em JSON (formato de resultados do COCO, máscaras em RLE);
  - a cada REGISTRO_JSON_TODAS_A_CADA épocas, grava também as predições de
    TODAS as fatias de validação;
  - a cada REGISTRO_IMAGENS_A_CADA épocas, desenha o subconjunto em
    registro_epocas/epoca_XXX/;
  - sempre que a métrica de validação melhora, desenha em registro_epocas/melhor/;
  - ao fim do treino, desenha a última época em registro_epocas/ultima/.

Qualquer época gravada em JSON pode ser desenhada depois com
utils/desenhaEpoca.py, sem treinar de novo.

Desenho: contorno azul = ground truth; verde = predição (máscara, caixa e score).
"""
import gzip
import json
import os
import random
import shutil

import cv2
import numpy as np

from Detectors.common import config_protocolo as C
from Detectors.common.dataset_utils import IMAGES_DIR, fold_json_path, group_annotations, load_json
from Detectors.common.desenho import desenha


def escolhe_subconjunto(coco, n, semente):
    """n fatias de validação: ~1/3 sem inseto, ~1/3 com poucos, ~1/3 com muitos."""
    anns = group_annotations(coco)
    contagem = {img['id']: len(anns.get(img['id'], [])) for img in coco['images']}
    com = sorted(c for c in contagem.values() if c > 0)
    corte = com[len(com) // 2] if com else 1   # mediana das fatias com inseto
    grupos = [
        [i for i, c in contagem.items() if c == 0],
        [i for i, c in contagem.items() if 0 < c < max(2, corte)],
        [i for i, c in contagem.items() if c >= max(2, corte)],
    ]
    rng = random.Random(semente)
    escolhidos = []
    for k, g in enumerate(grupos):
        cota = n // 3 + (1 if k < n % 3 else 0)
        escolhidos += rng.sample(sorted(g), min(cota, len(g)))
    resto = sorted(set(contagem) - set(escolhidos))
    escolhidos += rng.sample(resto, min(n - len(escolhidos), len(resto)))
    return sorted(escolhidos)


class RegistroEpocas:
    def __init__(self, dobra, pasta_modelo, ativo=None):
        self.ativo = C.REGISTRO_ATIVO if ativo is None else ativo
        if not self.ativo:
            return
        self.coco = load_json(fold_json_path(dobra, 'val'))
        self.anns = group_annotations(self.coco)
        self.por_id = {img['id']: img for img in self.coco['images']}
        self.subconjunto = escolhe_subconjunto(self.coco, C.REGISTRO_N_IMAGENS, C.SEMENTE)
        self.dir = os.path.join(pasta_modelo, 'registro_epocas')
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, 'subconjunto.json'), 'w', encoding='utf-8') as f:
            json.dump([self.por_id[i]['file_name'] for i in self.subconjunto], f, indent=1)
        self.melhor = float('-inf')
        self.ultima = None

    # ------------------------------------------------------------------
    def registrar(self, epoca, predict_fn, metrica=None):
        """epoca: número da época (1, 2, ...). predict_fn(frame_bgr) ->
        {'boxes': [[x, y, w, h, category_id, score], ...], 'masks': bool (N, H, W) ou None}.
        metrica: métrica de validação (maior = melhor), para a pasta 'melhor'."""
        if not self.ativo:
            return
        from pycocotools import mask as mask_utils

        todas = C.REGISTRO_JSON_TODAS_A_CADA and epoca % C.REGISTRO_JSON_TODAS_A_CADA == 0
        ids = [img['id'] for img in self.coco['images']] if todas else self.subconjunto
        resultados, desenhaveis = [], {}
        for i in ids:
            frame = cv2.imread(os.path.join(IMAGES_DIR, self.por_id[i]['file_name']))
            saida = predict_fn(frame)
            masks = saida.get('masks')
            preds = []
            for k, b in enumerate(saida['boxes']):
                if b[5] < C.REGISTRO_LIMIAR_JSON:
                    continue
                m = np.asarray(masks[k], dtype=bool) if masks is not None and len(masks) > k else None
                r = {'image_id': i, 'category_id': int(b[4]), 'bbox': [float(v) for v in b[:4]],
                     'score': float(b[5])}
                if m is not None:
                    rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
                    r['segmentation'] = {'size': rle['size'], 'counts': rle['counts'].decode('ascii')}
                resultados.append(r)
                preds.append({'bbox': b[:4], 'score': float(b[5]), 'mask': m})
            if i in self.subconjunto:
                desenhaveis[i] = (frame, preds)

        nome = f"predicoes_epoca_{epoca:03d}_{'todas' if todas else 'subconjunto'}.json.gz"
        with gzip.open(os.path.join(self.dir, nome), 'wt', encoding='utf-8') as f:
            json.dump({'epoca': epoca, 'metrica': metrica, 'resultados': resultados}, f)

        if C.REGISTRO_IMAGENS_A_CADA and epoca % C.REGISTRO_IMAGENS_A_CADA == 0:
            self._desenha(desenhaveis, f'epoca_{epoca:03d}', epoca)
        if metrica is not None and metrica > self.melhor:
            self.melhor = metrica
            self._desenha(desenhaveis, 'melhor', epoca, limpar=True)
            with open(os.path.join(self.dir, 'melhor', 'epoca.txt'), 'w') as f:
                f.write(f"época {epoca}, métrica de validação {metrica:.4f}\n")
        self.ultima = (desenhaveis, epoca)

    def finalizar(self):
        if self.ativo and self.ultima:
            desenhaveis, epoca = self.ultima
            self._desenha(desenhaveis, 'ultima', epoca, limpar=True)

    # ------------------------------------------------------------------
    def _desenha(self, desenhaveis, pasta, epoca, limpar=False):
        destino = os.path.join(self.dir, pasta)
        if limpar:
            shutil.rmtree(destino, ignore_errors=True)
        os.makedirs(destino, exist_ok=True)
        for i, (frame, preds) in desenhaveis.items():
            visiveis = [p for p in preds if p['score'] >= C.REGISTRO_LIMIAR_DESENHO]
            img = desenha(frame, self.anns.get(i, []), visiveis, titulo=f'época {epoca}')
            nome = os.path.splitext(self.por_id[i]['file_name'])[0] + '.jpg'
            cv2.imwrite(os.path.join(destino, nome), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
