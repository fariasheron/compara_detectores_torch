"""Treina o YOLO26-seg numa dobra.

Chamado pelo run.py como um processo separado:
    python Detectors/YOLO26/train.py --data <data.yaml> --out <pasta do modelo>

Rodar em processo separado (com o guarda __main__) evita problemas de
multiprocessing dos DataLoaders no Windows.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True, help='Pasta final do modelo (ex.: model_checkpoints/fold_1/YOLO26)')
    ap.add_argument('--epochs', type=int, default=config.EPOCHS)
    args = ap.parse_args()

    from ultralytics import YOLO

    out = os.path.abspath(args.out)
    model = YOLO(config.MODEL)
    if config.PRETRAINED:  # usado pela variante P2 (.yaml), que não tem pesos próprios
        model.load(config.PRETRAINED)
    model.train(
        data=args.data,
        task='segment',
        epochs=args.epochs,
        patience=config.PATIENCE,
        imgsz=config.IMGSZ,
        batch=config.BATCH,
        workers=config.WORKERS,
        optimizer=config.OPTIMIZER,
        lr0=config.LR0,
        cos_lr=config.COS_LR,
        single_cls=config.SINGLE_CLS,
        flipud=config.FLIPUD,
        fliplr=config.FLIPLR,
        mosaic=config.MOSAIC,
        project=os.path.dirname(out),
        name=os.path.basename(out),
        exist_ok=True,
        plots=True,
    )


if __name__ == '__main__':
    main()
