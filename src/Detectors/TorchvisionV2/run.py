import os
import shutil
import subprocess
import sys

NOMES = {'faster': 'FasterV2', 'mask': 'MaskRCNN'}


def runTorchvisionV2(arch, fold, fold_dir, epochs=None):
    """Treina Faster R-CNN v2 (arch='faster') ou Mask R-CNN v2 (arch='mask').
    Os pesos ficam em <fold_dir>/FasterV2/best.pth ou <fold_dir>/MaskRCNN/best.pth."""
    destino = os.path.join(fold_dir, NOMES[arch])
    if os.path.exists(destino):
        shutil.rmtree(destino)
    os.makedirs(destino, exist_ok=True)

    cmd = [sys.executable, os.path.join('Detectors', 'TorchvisionV2', 'train.py'),
           '--arch', arch, '--fold', fold, '--out', destino]
    if epochs:
        cmd += ['--epochs', str(epochs)]
    resultado = subprocess.run(cmd)
    if resultado.returncode != 0:
        raise RuntimeError(f"O treino do {NOMES[arch]} falhou (código {resultado.returncode}). Veja a saída acima.")
    if not os.path.exists(os.path.join(destino, 'best.pth')):
        raise RuntimeError(f"O treino do {NOMES[arch]} terminou mas não gerou best.pth em {destino}.")
