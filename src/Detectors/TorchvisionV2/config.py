# Hiperparâmetros do Faster R-CNN v2 e do Mask R-CNN v2 (torchvision, ResNet50-FPN).
# Os dois modelos usam o mesmo treino; só muda a cabeça de máscara.

EPOCHS = 50
PATIENCE = 10            # Para se o mAP de validação não melhorar por N épocas
BATCH_SIZE = 4
NUM_WORKERS = 4          # Use 0 se o DataLoader der erro no Windows
LR = 0.01                # SGD; com BATCH_SIZE 4. Se aumentar o lote, aumente proporcionalmente
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
WARMUP_ITERS = 500       # Aquecimento linear da taxa de aprendizagem

# O torchvision redimensiona a imagem para que o menor lado tenha MIN_SIZE.
# Com fatias de 640 px, 800 amplia a imagem em 1,25x, o que ajuda insetos pequenos.
MIN_SIZE = 800
MAX_SIZE = 1333

# Aumentações (flip vertical incluído: a orientação do inseto é arbitrária)
HFLIP = 0.5
VFLIP = 0.5

# Limiar de score usado só na validação durante o treino
VAL_SCORE_THRESHOLD = 0.05
