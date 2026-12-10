"""Desenha as predições gravadas de uma época, sem treinar de novo.

    python desenhaEpoca.py <pasta registro_epocas> --epoca 37
    python desenhaEpoca.py ../src/model_checkpoints/fold_1/YOLO26/registro_epocas --epoca 37 --todas

Por padrão desenha o subconjunto fixo; com --todas, desenha todas as fatias de
validação (só existe nas épocas gravadas com REGISTRO_JSON_TODAS_A_CADA).
As imagens vão para <pasta>/epoca_XXX_desenhada/.
"""
import argparse
import glob
import gzip
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from Detectors.common import config_protocolo as C  # noqa: E402
from Detectors.common.dataset_utils import IMAGES_DIR, group_annotations, load_json  # noqa: E402
from Detectors.common.desenho import desenha  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pasta')
    ap.add_argument('--epoca', type=int, required=True)
    ap.add_argument('--dobra', help='fold_N (padrão: deduzido do caminho)')
    ap.add_argument('--todas', action='store_true')
    ap.add_argument('--limiar', type=float, default=C.REGISTRO_LIMIAR_DESENHO)
    args = ap.parse_args()
    from pycocotools import mask as mask_utils

    tipo = 'todas' if args.todas else '*'
    arquivos = glob.glob(os.path.join(args.pasta, f'predicoes_epoca_{args.epoca:03d}_{tipo}.json.gz'))
    if not arquivos:
        sys.exit(f"Não há predições gravadas da época {args.epoca} em {args.pasta}")
    with gzip.open(sorted(arquivos)[-1], 'rt', encoding='utf-8') as f:
        dados = json.load(f)

    dobra = args.dobra or next((p for p in os.path.normpath(args.pasta).split(os.sep) if p.startswith('fold_')), None)
    coco = load_json(os.path.join(C.FATIAS_DIR, 'filesJSON', f'{dobra}_val.json'))
    anns = group_annotations(coco)
    por_id = {img['id']: img for img in coco['images']}
    if args.todas:
        ids = list(por_id)
    else:
        nomes = set(load_json(os.path.join(args.pasta, 'subconjunto.json')))
        ids = [i for i, img in por_id.items() if img['file_name'] in nomes]

    preds = {i: [] for i in ids}
    for r in dados['resultados']:
        if r['image_id'] in preds and r['score'] >= args.limiar:
            m = mask_utils.decode(r['segmentation']).astype(bool) if 'segmentation' in r else None
            preds[r['image_id']].append({'bbox': r['bbox'], 'score': r['score'], 'mask': m})

    destino = os.path.join(args.pasta, f'epoca_{args.epoca:03d}_desenhada')
    os.makedirs(destino, exist_ok=True)
    for i in ids:
        frame = cv2.imread(os.path.join(IMAGES_DIR, por_id[i]['file_name']))
        img = desenha(frame, anns.get(i, []), preds[i], titulo=f'época {args.epoca}')
        cv2.imwrite(os.path.join(destino, os.path.splitext(por_id[i]['file_name'])[0] + '.jpg'), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(ids)} imagens em {destino}")


if __name__ == '__main__':
    main()
