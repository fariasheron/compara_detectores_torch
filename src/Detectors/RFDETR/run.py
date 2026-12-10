import os
import shutil
import subprocess
import sys

from Detectors.common.dataset_utils import ROOT_DATA_DIR, export_coco_dataset

PESOS = 'checkpoint_best_total.pth'


def runRFDETR(fold, fold_dir, ROOT_DATA_DIR=ROOT_DATA_DIR, epochs=None):
    """Gera o dataset da dobra, treina e deixa os pesos em
    <fold_dir>/RFDETR/checkpoint_best_total.pth."""
    dados = os.path.join(ROOT_DATA_DIR, 'RFDETR')
    export_coco_dataset(fold, dados)

    destino = os.path.join(fold_dir, 'RFDETR')
    if os.path.exists(destino):
        shutil.rmtree(destino)
    os.makedirs(destino, exist_ok=True)

    cmd = [sys.executable, os.path.join('Detectors', 'RFDETR', 'train.py'),
           '--data', dados, '--out', destino]
    if epochs:
        cmd += ['--epochs', str(epochs)]
    resultado = subprocess.run(cmd)
    if resultado.returncode != 0:
        raise RuntimeError(f"O treino do RF-DETR falhou (código {resultado.returncode}). Veja a saída acima.")
    if not os.path.exists(os.path.join(destino, PESOS)):
        raise RuntimeError(f"O treino do RF-DETR terminou mas não gerou {PESOS} em {destino}.")

    shutil.rmtree(dados)
