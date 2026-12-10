"""Funções compartilhadas pelos detectores novos (YOLO26, RFDETR, FasterV2, MaskRCNN).

Todos leem as dobras geradas pelo utils/geraDobras.py:
    dataset/all/train/_annotations.coco.json   -> anotações completas (com máscaras)
    dataset/all/filesJSON/fold_N_{train,val,test}.json

Convenção de classes
--------------------
O restante do repositório usa o ``category_id`` do COCO como rótulo nas
predições e no ground truth (ResultsDetections.py). Por isso cada detector
novo devolve sempre o ``category_id`` original. Internamente, YOLO26 e
RF-DETR trabalham com índices contínuos 0..N-1; a conversão usa
``used_category_ids()`` nos dois sentidos.
"""
import json
import os
import shutil

import numpy as np

ROOT_DATA_DIR = os.path.join('..', 'dataset', 'all')
ANNOTATIONS_PATH = os.path.join(ROOT_DATA_DIR, 'train', '_annotations.coco.json')
IMAGES_DIR = os.path.join(ROOT_DATA_DIR, 'train')

# Nome dos splits como aparecem em filesJSON -> nome usado por YOLO/RF-DETR
SPLITS = {'train': 'train', 'val': 'valid', 'test': 'test'}


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def fold_json_path(fold, split):
    """Caminho do JSON de uma dobra. split = 'train', 'val' ou 'test'."""
    return os.path.join(ROOT_DATA_DIR, 'filesJSON', f'{fold}_{split}.json')


def used_category_ids():
    """category_ids que têm pelo menos uma anotação, em ordem crescente.

    A posição na lista é o índice contínuo usado por YOLO26 e RF-DETR.
    (Exportações do Roboflow trazem uma categoria 0 "pai" sem anotações;
    ela fica de fora aqui.)
    """
    data = load_json(ANNOTATIONS_PATH)
    return sorted({int(a['category_id']) for a in data['annotations']})


def class_names():
    data = load_json(ANNOTATIONS_PATH)
    names = {int(c['id']): c['name'] for c in data['categories']}
    return [names[i] for i in used_category_ids()]


def num_classes_torchvision():
    """Número de saídas para os modelos do torchvision (índice 0 = fundo).

    Usa max(category_id) + 1, que funciona mesmo se os ids não forem
    contínuos. Assim o rótulo previsto já é o próprio category_id.
    """
    return max(used_category_ids()) + 1


def group_annotations(coco):
    """Dicionário image_id -> lista de anotações."""
    anns = {img['id']: [] for img in coco['images']}
    for ann in coco['annotations']:
        anns.setdefault(ann['image_id'], []).append(ann)
    return anns


def polygons_of(ann):
    """Lista de polígonos [x1, y1, x2, y2, ...] de uma anotação.

    Se a anotação não tiver polígono (só caixa, ou máscara em RLE), devolve o
    retângulo da caixa, para que o pipeline continue funcionando com datasets
    só de detecção.
    """
    seg = ann.get('segmentation')
    if isinstance(seg, list) and seg:
        polys = [p for p in seg if isinstance(p, list) and len(p) >= 6]
        if polys:
            return polys
    x, y, w, h = ann['bbox']
    return [[x, y, x + w, y, x + w, y + h, x, y + h]]


def ann_to_mask(ann, height, width):
    """Máscara binária (H, W) de uma anotação COCO (polígono ou RLE)."""
    from pycocotools import mask as mask_utils

    seg = ann.get('segmentation')
    if isinstance(seg, dict):  # RLE
        rle = seg
        if isinstance(rle.get('counts'), list):
            rle = mask_utils.frPyObjects(rle, height, width)
    else:
        rles = mask_utils.frPyObjects(polygons_of(ann), height, width)
        rle = mask_utils.merge(rles)
    return mask_utils.decode(rle).astype(bool)


def image_size(img_info):
    """(altura, largura) da imagem, lendo do JSON ou, se faltar, do arquivo."""
    if img_info.get('height') and img_info.get('width'):
        return int(img_info['height']), int(img_info['width'])
    import cv2
    img = cv2.imread(os.path.join(IMAGES_DIR, img_info['file_name']))
    return img.shape[0], img.shape[1]


def export_coco_dataset(fold, dest_root):
    """Monta a pasta no formato Roboflow-COCO esperado pelo RF-DETR.

    dest_root/
        train/_annotations.coco.json + imagens
        valid/_annotations.coco.json + imagens
        test/_annotations.coco.json  + imagens

    As categorias são reescritas só com as classes usadas, em ordem de id e sem
    supercategoria pai, para que o índice previsto pelo RF-DETR corresponda a
    used_category_ids()[índice].
    """
    used = used_category_ids()
    names = class_names()
    categories = [{'id': cid, 'name': name, 'supercategory': 'none'}
                  for cid, name in zip(used, names)]

    if os.path.exists(dest_root):
        shutil.rmtree(dest_root)
    for split, out_split in SPLITS.items():
        out_dir = os.path.join(dest_root, out_split)
        os.makedirs(out_dir, exist_ok=True)
        coco = load_json(fold_json_path(fold, split))
        coco['categories'] = categories
        with open(os.path.join(out_dir, '_annotations.coco.json'), 'w', encoding='utf-8') as f:
            json.dump(coco, f)
        for img in coco['images']:
            shutil.copy(os.path.join(IMAGES_DIR, img['file_name']), out_dir)


def export_yolo_seg_dataset(fold, dest_root):
    """Monta o dataset de segmentação no formato YOLO e devolve o caminho do data.yaml.

    dest_root/{train,valid,test}/images  e  .../labels
    Cada linha do .txt: <classe> x1 y1 x2 y2 ... (normalizados por largura e altura).

    Insetos divididos em mais de um polígono (ex.: cortados por uma folha) são
    unidos num polígono só com a mesma função que o conversor da Ultralytics usa.
    """
    import yaml
    from ultralytics.data.converter import merge_multi_segment

    used = used_category_ids()
    index_of = {cid: i for i, cid in enumerate(used)}

    if os.path.exists(dest_root):
        shutil.rmtree(dest_root)
    for split, out_split in SPLITS.items():
        img_dir = os.path.join(dest_root, out_split, 'images')
        lbl_dir = os.path.join(dest_root, out_split, 'labels')
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        coco = load_json(fold_json_path(fold, split))
        anns_by_img = group_annotations(coco)
        for img in coco['images']:
            h, w = image_size(img)
            lines = []
            for ann in anns_by_img.get(img['id'], []):
                polys = polygons_of(ann)
                if len(polys) > 1:
                    merged = merge_multi_segment(polys)
                    poly = np.concatenate(merged, axis=0).reshape(-1)
                else:
                    poly = np.array(polys[0], dtype=float)
                poly = poly.reshape(-1, 2) / np.array([w, h])
                poly = np.clip(poly, 0, 1).reshape(-1)
                coords = ' '.join(f'{v:.6f}' for v in poly)
                lines.append(f"{index_of[int(ann['category_id'])]} {coords}\n")

            stem = os.path.splitext(img['file_name'])[0]
            with open(os.path.join(lbl_dir, stem + '.txt'), 'w') as f:
                f.writelines(lines)
            shutil.copy(os.path.join(IMAGES_DIR, img['file_name']), img_dir)

    yaml_path = os.path.join(dest_root, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.safe_dump({
            # Caminho absoluto: dispensa o ajuste de datasets_dir nas
            # configurações da Ultralytics (TrocaSettings.py), que só
            # funcionava em Linux/macOS.
            'path': os.path.abspath(dest_root),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'names': {i: n for i, n in enumerate(class_names())},
        }, f, sort_keys=False, allow_unicode=True)
    return yaml_path
