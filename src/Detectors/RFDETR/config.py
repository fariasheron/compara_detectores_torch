# Hiperparâmetros do RF-DETR-Seg (segmentação por instância).
# Referência: https://rfdetr.roboflow.com

# Tamanho do modelo: 'Nano', 'Small', 'Medium', 'Large', 'XLarge', '2XLarge'
# (XLarge e 2XLarge têm licença PML 1.0, as demais Apache 2.0).
SIZE = 'Small'

# Resolução de entrada. A nativa do Seg-Small é 384 px, o que reduziria um
# inseto de 40 px numa fatia de 640 px para ~24 px. 624 fica perto de 640 e é
# múltiplo de 24 (exigência dos modelos Seg; o Nano usa múltiplos de 12).
# Use None para manter a resolução nativa (mais rápido, menos memória).
RESOLUTION = 624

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
}
