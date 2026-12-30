# Hiperparâmetros do Faster R-CNN v2 e do Mask R-CNN v2 (torchvision, ResNet50-FPN).
# Os dois modelos usam o mesmo treino; só muda a cabeça de máscara.

EPOCHS = 50
PATIENCE = 10            # Para se o mAP de validação não melhorar por N épocas
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4     # Soma 4 lotes antes de atualizar: lote efetivo 16, como YOLO26 e RF-DETR
NUM_WORKERS = 4          # Use 0 se o DataLoader der erro no Windows
LR = 0.01                # SGD; para lote efetivo 16. Se mudar o lote efetivo, mude proporcionalmente
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
WARMUP_ITERS = 500       # Aquecimento linear, em atualizações do otimizador

# O torchvision redimensiona a imagem para que o menor lado tenha MIN_SIZE.
# 640 = sem redimensionar as fatias de 640 px, igual aos outros modelos (o
# padrão do torchvision, 800, ampliaria os insetos 1,25x e daria vantagem
# ao Faster/Mask R-CNN na comparação). Para a ablação de resolução, use 800.
MIN_SIZE = 640
MAX_SIZE = 640

# Aumentações (flip vertical incluído: a orientação do inseto é arbitrária)
HFLIP = 0.5
VFLIP = 0.5
# Variação de cor (mesmos valores do RF-DETR), aplicada com probabilidade COR_P
COR = {'brightness': 0.2, 'contrast': 0.2, 'saturation': 0.2, 'hue': 0.015}
COR_P = 0.5

# Limiar de score usado só na validação durante o treino (a avaliação final
# usa LIMIAR_SCORE_MAP, em common/config_protocolo.py)
VAL_SCORE_THRESHOLD = 0.05
