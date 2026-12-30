"""Treina o RF-DETR-Seg numa dobra.

    python Detectors/RFDETR/train.py --data <pasta no formato Roboflow-COCO> --out <pasta do modelo>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if SRC not in sys.path:
    sys.path.insert(1, SRC)


def instala_registro(wrapper, fold, out):
    """Registro por época (Detectors/common/registro_epocas.py).

    O RF-DETR monta o Trainer do PyTorch Lightning dentro de train(), sem
    opção pública para callbacks; o callback é acrescentado substituindo
    rfdetr.training.build_trainer por uma versão que o inclui. A predição usa
    os pesos da época corrente, emprestados temporariamente ao wrapper.
    """
    import rfdetr.training as T
    from pytorch_lightning import Callback

    from Detectors.RFDETR.inference import prediz
    from Detectors.common import config_protocolo as CP
    from Detectors.common.registro_epocas import RegistroEpocas

    registro = RegistroEpocas(fold, out)

    class RegistroCallback(Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            met = trainer.callback_metrics.get('val/mAP_50_95')
            met = float(met) if met is not None else None
            modelo = pl_module.model
            fonte, device, treinando = wrapper.model.model, wrapper.model.device, modelo.training
            wrapper.model.model = modelo
            wrapper.model.device = next(modelo.parameters()).device
            try:
                modelo.eval()
                registro.registrar(trainer.current_epoch + 1,
                                   lambda f: prediz(wrapper, f, CP.REGISTRO_LIMIAR_JSON), metrica=met)
            finally:
                wrapper.model.model, wrapper.model.device = fonte, device
                modelo.train(treinando)

        def on_fit_end(self, trainer, pl_module):
            registro.finalizar()

    original = T.build_trainer

    def build_trainer_com_registro(config_, model_config, **kw):
        extra = list(kw.pop('extra_callbacks', None) or ()) + [RegistroCallback()]
        return original(config_, model_config, extra_callbacks=extra, **kw)

    T.build_trainer = build_trainer_com_registro


def model_class():
    import rfdetr
    return getattr(rfdetr, f'RFDETRSeg{config.SIZE}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=config.EPOCHS)
    ap.add_argument('--fold', help='Dobra (fold_N), para o registro por época')
    ap.add_argument('--resume', help='Checkpoint para retomar um treino interrompido (last.ckpt)')
    args = ap.parse_args()

    from Detectors.common import config_protocolo as CP

    kwargs = dict(
        dataset_dir=os.path.abspath(args.data),
        output_dir=os.path.abspath(args.out),
        epochs=args.epochs,
        seed=CP.SEMENTE,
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

    if args.resume:
        kwargs['resume'] = os.path.abspath(args.resume)

    model = model_class()()
    if args.fold:
        instala_registro(model, args.fold, os.path.abspath(args.out))
    model.train(**kwargs)


if __name__ == '__main__':
    main()
