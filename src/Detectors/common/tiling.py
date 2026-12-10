"""Fatiamento de fotos, recorte de anotações e junção de predições."""
import math

import cv2
import numpy as np


def janelas(largura, altura, tamanho, sobreposicao):
    """Lista de janelas (x0, y0, x1, y1) cobrindo a imagem.

    Passo = tamanho * (1 - sobreposicao). A última janela de cada eixo é
    alinhada à borda da imagem (pode sobrepor mais), como no SAHI.
    """
    def posicoes(total):
        if total <= tamanho:
            return [0]
        passo = int(tamanho * (1 - sobreposicao))
        pos = list(range(0, total - tamanho + 1, passo))
        if pos[-1] != total - tamanho:
            pos.append(total - tamanho)
        return pos

    return [(x, y, min(x + tamanho, largura), min(y + tamanho, altura))
            for y in posicoes(altura) for x in posicoes(largura)]


def recorta_fatia(imagem, janela, tamanho):
    """Recorta a janela e completa com preto até tamanho x tamanho (fotos menores que a fatia)."""
    x0, y0, x1, y1 = janela
    crop = imagem[y0:y1, x0:x1]
    if crop.shape[0] == tamanho and crop.shape[1] == tamanho:
        return crop
    out = np.zeros((tamanho, tamanho, imagem.shape[2]), dtype=imagem.dtype)
    out[:crop.shape[0], :crop.shape[1]] = crop
    return out


def mascara_para_poligonos(mask):
    """Contornos externos de uma máscara binária -> lista de polígonos COCO."""
    contornos, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contornos:
        if len(c) >= 3:
            polys.append(c.reshape(-1).astype(float).tolist())
    return polys


def recorta_anotacao(mask_foto, janela, tamanho, min_visivel):
    """Recorta a máscara de um inseto para a fatia.

    Devolve (bbox, area, poligonos) em coordenadas da fatia, ou None se a
    parte visível for menor que min_visivel da área total do inseto.
    """
    x0, y0, x1, y1 = janela
    total = int(mask_foto.sum())
    if total == 0:
        return None
    crop = mask_foto[y0:y1, x0:x1]
    visivel = int(crop.sum())
    if visivel == 0 or visivel / total < min_visivel:
        return None
    ys, xs = np.nonzero(crop)
    bbox = [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
    polys = mascara_para_poligonos(crop)
    if not polys:
        return None
    return bbox, float(visivel), polys


# ------------------------------------------------------------------ junção

def _ios(a, b):
    """Interseção sobre a menor área entre duas caixas xyxy."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    menor = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / menor if menor > 0 else 0.0


def junta_predicoes(dets, ios_limiar):
    """Greedy NMM (como o padrão do SAHI): ordena por score e funde, na de
    maior score, as predições da mesma classe cuja interseção cubra pelo
    menos ios_limiar da menor caixa. Une caixas e máscaras (fragmentos de um
    inseto cortado entre fatias viram um só).

    dets: lista de dicts {'xyxy': [x0,y0,x1,y1], 'score', 'label', 'mask': (bool HxW recortada na caixa) ou None,
                          'mask_origem': (x, y) do canto da máscara na foto}
    """
    ordem = sorted(range(len(dets)), key=lambda i: -dets[i]['score'])
    usado = [False] * len(dets)
    saida = []
    for i in ordem:
        if usado[i]:
            continue
        usado[i] = True
        grupo = [dets[i]]
        caixa = list(dets[i]['xyxy'])
        for j in ordem:
            if usado[j] or dets[j]['label'] != dets[i]['label']:
                continue
            if _ios(caixa, dets[j]['xyxy']) >= ios_limiar:
                usado[j] = True
                grupo.append(dets[j])
                b = dets[j]['xyxy']
                caixa = [min(caixa[0], b[0]), min(caixa[1], b[1]), max(caixa[2], b[2]), max(caixa[3], b[3])]
        saida.append({'xyxy': caixa, 'score': dets[i]['score'], 'label': dets[i]['label'],
                      'partes': [(g['mask'], g['mask_origem']) for g in grupo if g['mask'] is not None]})
    return saida


def mascara_na_caixa(partes, caixa):
    """Une as máscaras parciais numa máscara recortada na caixa final (inteiros arredondados)."""
    x0, y0 = int(math.floor(caixa[0])), int(math.floor(caixa[1]))
    x1, y1 = int(math.ceil(caixa[2])), int(math.ceil(caixa[3]))
    out = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), dtype=bool)
    for m, (mx, my) in partes:
        h, w = m.shape
        ox, oy = mx - x0, my - y0
        sx0, sy0 = max(0, -ox), max(0, -oy)
        dx0, dy0 = max(0, ox), max(0, oy)
        hh = min(h - sy0, out.shape[0] - dy0)
        ww = min(w - sx0, out.shape[1] - dx0)
        if hh > 0 and ww > 0:
            out[dy0:dy0 + hh, dx0:dx0 + ww] |= m[sy0:sy0 + hh, sx0:sx0 + ww]
    return out, (x0, y0)
