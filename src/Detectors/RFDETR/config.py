# Hiperparâmetros do RF-DETR-Seg (segmentação por instância).
# Referência: https://rfdetr.roboflow.com

# Tamanho do modelo: 'Nano', 'Small', 'Medium', 'Large', 'XLarge', '2XLarge'
# (XLarge e 2XLarge têm licença PML 1.0, as demais Apache 2.0).
SIZE = 'Small'

# Resolução de entrada. Fica igual nos quatro modelos (~640, o tamanho da
# fatia) para a comparação isolar a arquitetura. Os modelos Seg exigem múltiplo
# de 24 (o Nano, de 12): 648 é o mais perto de 640. A nativa do Seg-Small é 384,
# que encolheria os insetos; use None só para testar a resolução nativa.
RESOLUTION = 648

EPOCHS = 100
BATCH_SIZE = 4           # A Roboflow recomenda lote menor + acumulação para o Seg
GRAD_ACCUM_STEPS = 4     # Lote efetivo = BATCH_SIZE * GRAD_ACCUM_STEPS
LR = 1e-4
EARLY_STOPPING = True
PATIENCE = 15
NUM_WORKERS = 2

# Aumentações. Requer 'pip install rfdetr[augment]' (albumentations); sem ele,
# o treino cai para o padrão do RF-DETR (só flip horizontal) e avisa no log.
AUG_CONFIG = {
    'HorizontalFlip': {'p': 0.5},
    'VerticalFlip': {'p': 0.5},
    # Mesma variação de cor usada no Faster/Mask R-CNN (TorchvisionV2/config.py)
    'ColorJitter': {'brightness': 0.2, 'contrast': 0.2, 'saturation': 0.2, 'hue': 0.015, 'p': 0.5},
}
