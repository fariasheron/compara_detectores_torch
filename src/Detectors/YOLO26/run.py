import os
import shutil
import subprocess
import sys

from Detectors.common.dataset_utils import ROOT_DATA_DIR, export_yolo_seg_dataset


def runYOLO26(fold, fold_dir, ROOT_DATA_DIR=ROOT_DATA_DIR, epochs=None):
    """Gera o dataset YOLO-seg da dobra, treina e deixa os pesos em
    <fold_dir>/YOLO26/weights/best.pt."""
    dados = os.path.join(ROOT_DATA_DIR, 'YOLO26')
    yaml_path = export_yolo_seg_dataset(fold, dados)

    destino = os.path.join(fold_dir, 'YOLO26')
    if os.path.exists(destino):
        shutil.rmtree(destino)
    os.makedirs(fold_dir, exist_ok=True)

    cmd = [sys.executable, os.path.join('Detectors', 'YOLO26', 'train.py'),
           '--data', os.path.abspath(yaml_path), '--out', destino]
    if epochs:
        cmd += ['--epochs', str(epochs)]
    resultado = subprocess.run(cmd)
    if resultado.returncode != 0:
        raise RuntimeError(f"O treino do YOLO26 falhou (código {resultado.returncode}). Veja a saída acima.")

    shutil.rmtree(dados)  # Remove o dataset temporário
