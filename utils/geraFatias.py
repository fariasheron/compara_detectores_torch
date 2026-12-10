"""Gera as fatias de treino/validação/teste a partir das fotos inteiras, POR DOBRA.

Ordem de uso (ver docs/PROTOCOLO_TREINO.md):

    cd utils
    # 1) dobras por FOTO (nunca por fatia, para não vazar a mesma foto entre treino e teste)
    python geraDobras.py -annotations ../dataset/fotos/train/_annotations.coco.json -json ../dataset/fotos/filesJSON/
    # 2) fatias
    python geraFatias.py

Entrada:
    dataset/fotos/train/_annotations.coco.json + fotos
    dataset/fotos/filesJSON/fold_N_{train,val,test}.json

Saída (o formato que o main.py e todos os detectores já usam):
    dataset/all/train/                 todas as fatias + _annotations.coco.json
    dataset/all/filesJSON/fold_N_*.json
        train: fatias com inseto + FRACAO_VAZIAS_TREINO das fatias vazias (sorteio com semente)
        val / test: TODAS as fatias das fotos da dobra
    dataset/all/extras/fold_N_train_vazias.json   fatias vazias de treino não usadas (para mineraNegativos.py)
    dataset/all/extras/mapa_fatias.json           fatia -> foto de origem e posição

Insetos cortados na borda entram na fatia só se pelo menos MIN_VISIVEL da área
estiver nela (a máscara é recortada e a caixa recalculada a partir dela).
"""
import argparse
import glob
import json
import os
import random
import shutil
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from Detectors.common import config_protocolo as C  # noqa: E402
from Detectors.common.dataset_utils import ann_to_mask, group_annotations, load_json  # noqa: E402
from Detectors.common.tiling import janelas, recorta_anotacao, recorta_fatia  # noqa: E402


def salva_json(caminho, dados):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, 'w', encoding='utf-8') as f:
        json.dump(dados, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fotos', default=C.FOTOS_DIR)
    ap.add_argument('--saida', default=C.FATIAS_DIR)
    ap.add_argument('--tamanho', type=int, default=C.TAMANHO_FATIA)
    ap.add_argument('--sobreposicao', type=float, default=C.SOBREPOSICAO)
    ap.add_argument('--min-visivel', type=float, default=C.MIN_VISIVEL)
    ap.add_argument('--fracao-vazias', type=float, default=C.FRACAO_VAZIAS_TREINO)
    ap.add_argument('-y', '--yes', action='store_true', help='Não pergunta antes de apagar a pasta de saída')
    args = ap.parse_args()

    coco = load_json(os.path.join(args.fotos, 'train', '_annotations.coco.json'))
    dobras = sorted({os.path.basename(p).rsplit('_', 1)[0]
                     for p in glob.glob(os.path.join(args.fotos, 'filesJSON', 'fold_*_*.json'))})
    if not dobras:
        sys.exit(f"Nenhuma dobra em {args.fotos}/filesJSON. Rode antes o geraDobras.py apontando para as fotos.")

    saida_train = os.path.join(args.saida, 'train')
    if os.path.exists(args.saida) and os.listdir(args.saida):
        if not args.yes and input(f"Apagar e recriar {args.saida}? [s/N] ").strip().lower() != 's':
            sys.exit("Cancelado.")
        for sub in ('train', 'filesJSON', 'extras'):
            shutil.rmtree(os.path.join(args.saida, sub), ignore_errors=True)
    os.makedirs(saida_train, exist_ok=True)

    # ---------------------------------------------------- fatia todas as fotos uma vez
    anns_por_foto = group_annotations(coco)
    fatias, anotacoes, mapa = [], [], {}
    fatias_da_foto = {}
    ann_id = 1
    for n, foto in enumerate(coco['images'], 1):
        img = cv2.imread(os.path.join(args.fotos, 'train', foto['file_name']))
        if img is None:
            print(f"[AVISO] não abriu {foto['file_name']}; pulando")
            continue
        h, w = img.shape[:2]
        anns = anns_por_foto.get(foto['id'], [])
        mascaras = [(a, ann_to_mask(a, h, w)) for a in anns]
        stem = os.path.splitext(foto['file_name'])[0]
        fatias_da_foto[foto['id']] = []
        for jan in janelas(w, h, args.tamanho, args.sobreposicao):
            x0, y0, x1, y1 = jan
            fid = len(fatias) + 1
            nome = f"{stem}__x{x0}_y{y0}.jpg"
            cv2.imwrite(os.path.join(saida_train, nome), recorta_fatia(img, jan, args.tamanho),
                        [cv2.IMWRITE_JPEG_QUALITY, C.QUALIDADE_JPEG])
            n_ins = 0
            for a, m in mascaras:
                bx, by, bw, bh = a['bbox']
                if bx > x1 or by > y1 or bx + bw < x0 or by + bh < y0:
                    continue
                r = recorta_anotacao(m, jan, args.tamanho, args.min_visivel)
                if r is None:
                    continue
                bbox, area, polys = r
                anotacoes.append({'id': ann_id, 'image_id': fid, 'category_id': a['category_id'],
                                  'bbox': bbox, 'area': area, 'segmentation': polys, 'iscrowd': 0})
                ann_id += 1
                n_ins += 1
            fatias.append({'id': fid, 'file_name': nome, 'width': args.tamanho, 'height': args.tamanho})
            mapa[nome] = {'foto': foto['file_name'], 'foto_id': foto['id'], 'x0': x0, 'y0': y0, 'n_insetos': n_ins}
            fatias_da_foto[foto['id']].append(fid)
        print(f"\r{n}/{len(coco['images'])} fotos fatiadas", end='', flush=True)
    print()

    base = {'info': coco.get('info', {}), 'licenses': coco.get('licenses', []), 'categories': coco['categories']}
    salva_json(os.path.join(saida_train, '_annotations.coco.json'),
               {**base, 'images': fatias, 'annotations': anotacoes})
    salva_json(os.path.join(args.saida, 'extras', 'mapa_fatias.json'), mapa)

    # ---------------------------------------------------- dobras de fatias
    por_id = {f['id']: f for f in fatias}
    anns_por_fatia = {}
    for a in anotacoes:
        anns_por_fatia.setdefault(a['image_id'], []).append(a)

    def subconjunto(ids):
        ids = sorted(ids)
        return {**base, 'images': [por_id[i] for i in ids],
                'annotations': [a for i in ids for a in anns_por_fatia.get(i, [])]}

    print(f"{'dobra':8} {'treino (c/ inseto + vazias)':>28} {'vazias p/ minerar':>18} {'val':>7} {'teste':>7}")
    for k, dobra in enumerate(dobras):
        fotos_split = {s: {img['id'] for img in load_json(os.path.join(args.fotos, 'filesJSON', f'{dobra}_{s}.json'))['images']}
                       for s in ('train', 'val', 'test')}
        assert not (fotos_split['train'] & fotos_split['test']), f"{dobra}: foto em treino e teste ao mesmo tempo"
        assert not (fotos_split['val'] & fotos_split['test']), f"{dobra}: foto em validação e teste ao mesmo tempo"

        ids = {s: [fid for pid in fotos_split[s] for fid in fatias_da_foto.get(pid, [])] for s in fotos_split}
        positivas = [i for i in ids['train'] if i in anns_por_fatia]
        vazias = sorted(i for i in ids['train'] if i not in anns_por_fatia)
        rng = random.Random(C.SEMENTE + k)
        sorteadas = set(rng.sample(vazias, int(round(len(vazias) * args.fracao_vazias))))
        restantes = [i for i in vazias if i not in sorteadas]

        salva_json(os.path.join(args.saida, 'filesJSON', f'{dobra}_train.json'), subconjunto(positivas + sorted(sorteadas)))
        salva_json(os.path.join(args.saida, 'filesJSON', f'{dobra}_val.json'), subconjunto(ids['val']))
        salva_json(os.path.join(args.saida, 'filesJSON', f'{dobra}_test.json'), subconjunto(ids['test']))
        salva_json(os.path.join(args.saida, 'extras', f'{dobra}_train_vazias.json'), subconjunto(restantes))
        print(f"{dobra:8} {len(positivas):>15} + {len(sorteadas):<10} {len(restantes):>18} {len(ids['val']):>7} {len(ids['test']):>7}")

    print(f"\n{len(fatias)} fatias, {len(anotacoes)} insetos recortados -> {args.saida}")


if __name__ == '__main__':
    main()
