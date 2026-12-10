# Hiperparâmetros do YOLO26 (segmentação por instância).
# Referência dos parâmetros: https://docs.ultralytics.com/modes/train/

# Pesos pré-treinados. Tamanhos: yolo26n-seg, yolo26s-seg, yolo26m-seg,
# yolo26l-seg, yolo26x-seg.
MODEL = 'yolo26s-seg.pt'
PRETRAINED = None

# Variante com cabeça P2 (stride 4), indicada para insetos muito pequenos.
# Descomente as duas linhas abaixo; a letra depois de 'yolo26' define o tamanho
# e PRETRAINED aproveita os pesos do modelo sem P2 do mesmo tamanho.
# MODEL = 'Detectors/YOLO26/yolo26s-seg-p2.yaml'
# PRETRAINED = 'yolo26s-seg.pt'

EPOCHS = 300        # Épocas máximas
PATIENCE = 50       # Para se o mAP de validação não melhorar por N épocas
IMGSZ = 640         # Tamanho de entrada (as fatias do geraSlices640.py já têm 640 px)
BATCH = 16          # Reduza se faltar memória na GPU (16 GB costuma aguentar 16 no tamanho s)
WORKERS = 4         # Processos de carregamento de dados
OPTIMIZER = 'auto'  # 'auto' deixa a Ultralytics escolher (MuSGD no YOLO26)
LR0 = 0.01          # Taxa de aprendizagem inicial (ignorada quando OPTIMIZER = 'auto')
COS_LR = True
SINGLE_CLS = False  # True se o dataset tiver uma classe só

# Aumentações. flipud fica ligado: a orientação do inseto na folha é arbitrária.
FLIPUD = 0.5
FLIPLR = 0.5
MOSAIC = 1.0
# Escala moderada: o padrão (0.5) pode encolher os insetos pela metade
SCALE = 0.2
# Cor próxima da usada nos outros modelos (o padrão da Ultralytics é s=0.7, v=0.4)
HSV_H = 0.015
HSV_S = 0.2
HSV_V = 0.2
