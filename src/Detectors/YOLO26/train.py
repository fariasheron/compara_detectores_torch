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

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if SRC not in sys.path:
    sys.path.insert(1, SRC)


def escolhe_melhor_pela_mascara():
    """A Ultralytics escolhe o melhor modelo (e para o treino) pela soma do
    mAP50-95 de caixa com o de máscara. Aqui fica só o de máscara, o mesmo
    critério do RF-DETR-Seg e do Mask R-CNN."""
    from ultralytics.utils.metrics import SegmentMetrics
    assert isinstance(getattr(SegmentMetrics, 'fitness', None), property), \
        "A Ultralytics mudou o cálculo do fitness; use a versão fixada em Bibliotecas.yml"
    SegmentMetrics.fitness = property(lambda self: self.seg.fitness())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True, help='Pasta final do modelo (ex.: model_checkpoints/fold_1/YOLO26)')
    ap.add_argument('--epochs', type=int, default=config.EPOCHS)
    ap.add_argument('--fold', help='Dobra (fold_N), para o registro por época')
    ap.add_argument('--resume', help='last.pt de um treino interrompido')
    args = ap.parse_args()

    from ultralytics import YOLO

    from Detectors.common import config_protocolo as CP
    escolhe_melhor_pela_mascara()

    out = os.path.abspath(args.out)
    model = YOLO(args.resume or config.MODEL)
    if config.PRETRAINED and not args.resume:  # usado pela variante P2 (.yaml), que não tem pesos próprios
        model.load(config.PRETRAINED)

    if args.fold:  # registro das predições por época (ver Detectors/common/registro_epocas.py)
        from Detectors.YOLO26.inference import prediz
        from Detectors.common.registro_epocas import RegistroEpocas
        registro = RegistroEpocas(args.fold, out)

        def ao_fim_da_epoca(trainer):
            if trainer.last.exists():
                atual = YOLO(str(trainer.last))
                fitness = float(trainer.fitness) if trainer.fitness is not None else None
                registro.registrar(trainer.epoch + 1, lambda f: prediz(atual, f, CP.REGISTRO_LIMIAR_JSON),
                                   metrica=fitness)

        # on_model_save roda só dentro do laço de treino, logo após salvar last.pt
        # (on_fit_epoch_end também roda na validação final, com o best.pt)
        model.add_callback('on_model_save', ao_fim_da_epoca)
        model.add_callback('on_train_end', lambda trainer: registro.finalizar())
    if args.resume:  # continua com os mesmos argumentos salvos no checkpoint
        model.train(resume=True)
        return

    model.train(
        data=args.data,
        task='segment',
        epochs=args.epochs,
        seed=CP.SEMENTE,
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
        scale=config.SCALE,
        hsv_h=config.HSV_H,
        hsv_s=config.HSV_S,
        hsv_v=config.HSV_V,
        project=os.path.dirname(out),
        name=os.path.basename(out),
        exist_ok=True,
        plots=True,
    )


if __name__ == '__main__':
    main()
