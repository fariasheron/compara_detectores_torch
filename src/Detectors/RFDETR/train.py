"""Treina o RF-DETR-Seg numa dobra.

    python Detectors/RFDETR/train.py --data <pasta no formato Roboflow-COCO> --out <pasta do modelo>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402


def model_class():
    import rfdetr
    return getattr(rfdetr, f'RFDETRSeg{config.SIZE}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=config.EPOCHS)
    args = ap.parse_args()

    kwargs = dict(
        dataset_dir=os.path.abspath(args.data),
        output_dir=os.path.abspath(args.out),
        epochs=args.epochs,
        batch_size=config.BATCH_SIZE,
        grad_accum_steps=config.GRAD_ACCUM_STEPS,
        lr=config.LR,
        early_stopping=config.EARLY_STOPPING,
        early_stopping_patience=config.PATIENCE,
        num_workers=config.NUM_WORKERS,
    )
    if config.RESOLUTION:
        kwargs['resolution'] = config.RESOLUTION
    if config.AUG_CONFIG:
        try:
            import albumentations  # noqa: F401
            kwargs['aug_config'] = config.AUG_CONFIG
        except ImportError:
            print("[AVISO] albumentations não instalado: usando a aumentação padrão do RF-DETR "
                  "(sem flip vertical). Instale com: pip install \"rfdetr[augment]\"")

    model = model_class()()
    model.train(**kwargs)


if __name__ == '__main__':
    main()
