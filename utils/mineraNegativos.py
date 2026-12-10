"""Mineração de negativos: acrescenta ao treino as fatias vazias que enganam o modelo.

Fluxo (ver docs/PROTOCOLO_TREINO.md):
    1. geraFatias.py  -> treino com fatias com inseto + ~10% de vazias sorteadas
    2. treinar um modelo de referência (ex.: YOLO26) com main.py
    3. python mineraNegativos.py --modelo YOLO26            (todas as dobras)
    4. treinar de novo TODOS os modelos com o treino ampliado

O modelo roda nas fatias vazias de treino que ficaram de fora
(dataset/all/extras/fold_N_train_vazias.json). As que geram alguma predição com
score >= LIMIAR_NEGATIVO (falsos positivos: folha, sujeira, nervuras) entram no
fold_N_train.json, das mais "enganosas" para as menos, até
MAX_NEGATIVOS_POR_POSITIVA x o número de fatias com inseto.

Usar o mesmo modelo de referência para minerar garante que todos os modelos
comparados treinem com exatamente as mesmas fatias.

O fold_N_train.json original é guardado em extras/fold_N_train_original.json;
rodar de novo parte sempre dele.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import cv2

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
sys.path.insert(0, SRC)
from Detectors.common import config_protocolo as C  # noqa: E402
from Detectors.common.dataset_utils import load_json  # noqa: E402
from Detectors.predictors import predict  # noqa: E402

PESOS = {
    'YOLO26': os.path.join('YOLO26', 'weights', 'best.pt'),
    'RFDETR': os.path.join('RFDETR', 'checkpoint_best_total.pth'),
    'FasterV2': os.path.join('FasterV2', 'best.pth'),
    'MaskRCNN': os.path.join('MaskRCNN', 'best.pth'),
}


def minera(dobra, modelo, pesos, limiar, max_por_positiva):
    filesjson = os.path.join(C.FATIAS_DIR, 'filesJSON', f'{dobra}_train.json')
    original = os.path.join(C.EXTRAS_DIR, f'{dobra}_train_original.json')
    if not os.path.exists(original):
        shutil.copy(filesjson, original)
    treino = load_json(original)
    vazias = load_json(os.path.join(C.EXTRAS_DIR, f'{dobra}_train_vazias.json'))

    com_inseto = {a['image_id'] for a in treino['annotations']}
    limite = int(round(len(com_inseto) * max_por_positiva))

    enganosas = []
    for n, img in enumerate(vazias['images'], 1):
        frame = cv2.imread(os.path.join(C.FATIAS_DIR, 'train', img['file_name']))
        boxes = predict(modelo, frame, pesos, dobra, limiar)['boxes']
        if boxes:
            enganosas.append((max(b[5] for b in boxes), len(boxes), img))
        print(f"\r{dobra}: {n}/{len(vazias['images'])} fatias vazias verificadas, {len(enganosas)} com falso positivo",
              end='', flush=True)
    print()

    enganosas.sort(key=lambda t: -t[0])
    escolhidas = [img for _, _, img in enganosas[:limite]]
    treino['images'] = treino['images'] + escolhidas
    with open(filesjson, 'w', encoding='utf-8') as f:
        json.dump(treino, f)
    with open(os.path.join(C.EXTRAS_DIR, f'{dobra}_negativos_minerados.json'), 'w', encoding='utf-8') as f:
        json.dump([{'file_name': img['file_name'], 'score_max': s, 'n_predicoes': n}
                   for s, n, img in enganosas], f, indent=1)
    print(f"{dobra}: +{len(escolhidas)} fatias vazias difíceis no treino "
          f"({len(enganosas)} enganaram o modelo; limite {limite})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--modelo', required=True, choices=sorted(PESOS), help='Modelo de referência já treinado')
    ap.add_argument('--dobras', nargs='*', help='Ex.: fold_1 fold_3 (padrão: todas)')
    ap.add_argument('--checkpoints', default=os.path.join(SRC, 'model_checkpoints'))
    ap.add_argument('--limiar', type=float, default=C.LIMIAR_NEGATIVO)
    ap.add_argument('--max-por-positiva', type=float, default=C.MAX_NEGATIVOS_POR_POSITIVA)
    args = ap.parse_args()

    dobras = args.dobras or sorted({os.path.basename(p).rsplit('_', 1)[0] for p in
                                    glob.glob(os.path.join(C.FATIAS_DIR, 'filesJSON', 'fold_*_train.json'))})
    for dobra in dobras:
        pesos = os.path.join(args.checkpoints, dobra, PESOS[args.modelo])
        if not os.path.exists(pesos):
            sys.exit(f"Pesos não encontrados: {pesos}. Treine o {args.modelo} na {dobra} antes.")
        minera(dobra, args.modelo, pesos, args.limiar, args.max_por_positiva)


if __name__ == '__main__':
    main()
