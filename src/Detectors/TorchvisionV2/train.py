"""Treina o Faster R-CNN v2 ou o Mask R-CNN v2 numa dobra.

    python Detectors/TorchvisionV2/train.py --arch faster --fold fold_1 --out <pasta>
    python Detectors/TorchvisionV2/train.py --arch mask   --fold fold_1 --out <pasta>

Lê as imagens direto de dataset/all/train e as anotações de filesJSON (não
copia arquivos). O melhor modelo é escolhido pelo mAP50-95 de caixa na
validação e salvo em <out>/best.pth; o último fica em <out>/last.pth.
"""
import argparse
import math
import os
import random
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from Detectors.TorchvisionV2 import config  # noqa: E402
from Detectors.TorchvisionV2.model import build_model  # noqa: E402
from Detectors.TorchvisionV2.inference import prediz  # noqa: E402
from Detectors.common import config_protocolo as CP  # noqa: E402
from Detectors.common.registro_epocas import RegistroEpocas  # noqa: E402
from Detectors.common.dataset_utils import (  # noqa: E402
    IMAGES_DIR, ann_to_mask, fold_json_path, group_annotations, image_size, load_json,
    num_classes_torchvision,
)


class CocoFoldDataset(Dataset):
    def __init__(self, fold, split, with_masks, train):
        coco = load_json(fold_json_path(fold, split))
        self.images = coco['images']
        self.anns = group_annotations(coco)
        self.with_masks = with_masks
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        img = cv2.imread(os.path.join(IMAGES_DIR, info['file_name']))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        boxes, labels, masks = [], [], []
        for ann in self.anns.get(info['id'], []):
            x, y, bw, bh = ann['bbox']
            if bw <= 1 or bh <= 1:
                continue
            boxes.append([x, y, x + bw, y + bh])
            labels.append(int(ann['category_id']))
            if self.with_masks:
                masks.append(ann_to_mask(ann, h, w))

        image = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            'labels': torch.tensor(labels, dtype=torch.int64),
            'image_id': int(info['id']),
        }
        if self.with_masks:
            if masks:
                target['masks'] = torch.from_numpy(np.stack(masks)).to(torch.uint8)
            else:
                target['masks'] = torch.zeros((0, h, w), dtype=torch.uint8)

        if self.train:
            image, target = self._flip(image, target, w, h)
            if random.random() < config.COR_P:
                image = self._cor(image)
        return image, target

    _jitter = None

    @classmethod
    def _cor(cls, image):
        if cls._jitter is None:
            from torchvision.transforms import ColorJitter
            cls._jitter = ColorJitter(**config.COR)
        return cls._jitter(image).clamp(0, 1)

    @staticmethod
    def _flip(image, target, w, h):
        b = target['boxes']
        if random.random() < config.HFLIP:
            image = image.flip(-1)
            if len(b):
                b = b[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([w, 0, w, 0])
            if 'masks' in target:
                target['masks'] = target['masks'].flip(-1)
        if random.random() < config.VFLIP:
            image = image.flip(-2)
            if len(b):
                b = b[:, [0, 3, 2, 1]] * torch.tensor([1, -1, 1, -1]) + torch.tensor([0, h, 0, h])
            if 'masks' in target:
                target['masks'] = target['masks'].flip(-2)
        target['boxes'] = b
        return image, target


def collate(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def evaluate_map(model, loader, device):
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    model.eval()
    metric = MeanAveragePrecision(iou_type='bbox')
    for images, targets in loader:
        outputs = model([i.to(device) for i in images])
        preds, gts = [], []
        for o, t in zip(outputs, targets):
            keep = o['scores'] >= config.VAL_SCORE_THRESHOLD
            preds.append({'boxes': o['boxes'][keep].cpu(), 'scores': o['scores'][keep].cpu(),
                          'labels': o['labels'][keep].cpu()})
            gts.append({'boxes': t['boxes'], 'labels': t['labels']})
        metric.update(preds, gts)
    return metric.compute()['map'].item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', choices=['faster', 'mask'], required=True)
    ap.add_argument('--fold', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=config.EPOCHS)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with_masks = args.arch == 'mask'
    os.makedirs(args.out, exist_ok=True)

    train_ds = CocoFoldDataset(args.fold, 'train', with_masks, train=True)
    val_ds = CocoFoldDataset(args.fold, 'val', False, train=False)
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS, collate_fn=collate)

    model = build_model(args.arch, num_classes_torchvision(), config.MIN_SIZE, config.MAX_SIZE).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=config.LR, momentum=config.MOMENTUM,
                                weight_decay=config.WEIGHT_DECAY)
    total_iters = max(1, args.epochs * len(train_loader))
    warmup = min(config.WARMUP_ITERS, total_iters // 5)

    def lr_lambda(it):  # aquecimento linear + decaimento cosseno
        if it < warmup:
            return (it + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (it - warmup) / max(1, total_iters - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    registro = RegistroEpocas(args.fold, args.out)
    best_map, sem_melhora, inicio = -1.0, 0, 0
    retomada = os.path.join(args.out, 'retomada.pth')
    if os.path.exists(retomada):  # treino interrompido (ex.: sessão do Colab caiu)
        estado = torch.load(retomada, map_location=device)
        model.load_state_dict(estado['model'])
        optimizer.load_state_dict(estado['optimizer'])
        scheduler.load_state_dict(estado['scheduler'])
        best_map, sem_melhora, inicio = estado['best_map'], estado['sem_melhora'], estado['epoch'] + 1
        if registro.ativo:
            registro.melhor = best_map
        print(f"Retomando da época {inicio + 1}")

    for epoch in range(inicio, args.epochs):
        model.train()
        soma = 0.0
        for images, targets in train_loader:
            images = [i.to(device) for i in images]
            targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()}
                       for t in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            soma += loss.item()

        val_map = evaluate_map(model, val_loader, device)
        print(f"[{args.arch}] época {epoch + 1}/{args.epochs}  loss {soma / max(1, len(train_loader)):.4f}  "
              f"mAP50-95 val {val_map:.4f}", flush=True)
        torch.save(model.state_dict(), os.path.join(args.out, 'last.pth'))
        if val_map > best_map:
            best_map, sem_melhora = val_map, 0
            torch.save(model.state_dict(), os.path.join(args.out, 'best.pth'))
        else:
            sem_melhora += 1
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'epoch': epoch, 'best_map': best_map,
                    'sem_melhora': sem_melhora}, retomada)
        # o registro vem depois de salvar: se a sessão cair aqui, a época não se perde
        registro.registrar(epoch + 1, lambda f: prediz(model, args.arch, f, CP.REGISTRO_LIMIAR_JSON),
                           metrica=val_map)
        if sem_melhora >= config.PATIENCE:
            print(f"Sem melhora por {config.PATIENCE} épocas; parando.")
            break
    registro.finalizar()
    if os.path.exists(retomada):
        os.remove(retomada)  # o treino terminou; best.pth e last.pth bastam
    print(f"Treino {args.arch} concluído. Melhor mAP50-95 de validação: {best_map:.4f}")


if __name__ == '__main__':
    main()
