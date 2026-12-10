# Código para Treinamento de Redes de Detecção

Este repositório foi desenvolvido para facilitar a junção de múltiplas redes neurais no treinamento de modelos de detecção de objetos.
## Link dos codigos utilizados como base
### YOLOV8
- **https://docs.ultralytics.com/pt/modes/train/#resuming-interrupted-trainings**:
### FasterRCNN
- **https://github.com/AarohiSingla/Faster-R-CNN-on-custom-dataset-Using-Pytorch**
### Detr
- **https://debuggercafe.com/train-detr-on-custom-dataset/**
### MMdetections
- **https://mmdetection.readthedocs.io/en/latest/**

## Estrutura de Pastas
```
├── dataset
│   └── all
│       ├── filesJSON
│       └── train
├── results
├── src
│   └── Detectors
│      ├── Detr
│      ├── FasterRCNN
│      ├── mminference
│      └── YOLOV8
└── utils

```
### Diretórios
- **dataset/**: Contém as imagens e anotações no formato COCO. As imagens devem ter resolução de 640x640 e estar na pasta `train`, junto ao arquivo `coco.json`.
- **results/**: Armazena os resultados das redes e seus gráficos.
- **src/**: Contém os códigos das redes.
- **Detectors/**: Diretório para organização dos modelos de detecção.
- **utils/**: Scripts auxiliares para geração de gráficos, instalação de dependências e outras utilidades.
- **src/Detectors/mminference**: Este código foi adicionado exclusivamente para a geração de resultados e não realizará o treinamento de redes da MMDetection.
## Instalação

Execute os seguintes comandos no terminal para configurar o ambiente:

```sh
conda create --name detectores python=3.9.16 -y
conda activate detectores
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install scikit-learn funcy albumentations==1.4.4 ultralytics==8.2.87 supervision==0.1.0 pycocotools torchinfo vision-transformers torchmetrics
pip install openmim==0.3.9
pip install yapf==0.40.1
mim install mmengine=="0.10.7"
mim install mmcv=="1.3.17"
mim install mmcv-full=="1.7.2"
mim install mmdet=="2.28.2"
obs : todas as bibliotecas utilzadas estão no arquivo Bibliotecas.yml
```

## Como Usar

### 1. Preparando o Dataset
Baixe um dataset no formato COCO e coloque-o na pasta `dataset/all` conforme a estrutura abaixo:
```
dataset/
└── all
    └── train
```

Em seguida, execute o script `geraDobras.py` na pasta `utils/` para dividir os dados em dobras:
```sh
cd utils
python geraDobras.py --folds 5 --valperc 0.3
```
*Parâmetros:*  
- `--folds`: Define a quantidade de dobras (padrão: 5).
- `--valperc`: Percentual de imagens para validação (padrão: 0.3).

Após a execução, a estrutura será:
```
dataset/
└── all
    ├── filesJSON
    └── train
```

### 2. Escolhendo e Configurando os Modelos
Os modelos disponíveis para treinamento são **YOLOV8** e **FasterRCNN**.

#### YOLOV8
```
src/Detectors/
└── YOLOV8
    ├── DetectionsYolov8.py
    ├── GeraLabels.py
    ├── config.py
    ├── RunYOLOV8.py
    └── TreinoYOLOV8.sh
```
Altere os parâmetros do modelo no arquivo `config.py`.

#### FasterRCNN
```
src/Detectors/FasterRCNN
├── config.py
├── geradataset.py
├── inference.py
├── runFaster.py
├── train.py
└── TreinoFaster.sh
```
Os parâmetros podem ser ajustados em `config.py`. Para alterar o otimizador, modifique a linha no arquivo `train.py`:
```python
optimizer = torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=0.0005)
```

### 3. Executando o Treinamento
No arquivo `main.py`, edite a variável `MODELS` para selecionar os modelos desejados:
```python
MODELS = ['YOLOV8', 'FasterRCNN']
```

Agora, execute o treinamento:
```sh
cd src
python main.py
```

Os resultados serão salvos na pasta `results/`.

## Protocolo com fatias (fotos de alta resolução)

Para fotos grandes com objetos muito pequenos, há um protocolo completo em [`docs/PROTOCOLO_TREINO.md`](docs/PROTOCOLO_TREINO.md): dobras por foto, fatias de 640 px com 20% de sobreposição, mineração de negativos, resolução igual entre os modelos, avaliação na foto inteira (`results/results_foto_inteira.csv`) e registro das predições por época. Para rodar no Google Colab, use [`notebooks/colab_protocolo.ipynb`](notebooks/colab_protocolo.ipynb).

Scripts novos em `utils/`: `geraFatias.py`, `mineraNegativos.py` e `desenhaEpoca.py`. O `geraDobras.py` ganhou a opção `-seed`. O `main.py` aceita `--treinar` e `--continuar` (retoma após a sessão cair).

## Modelos de segmentação e detectores atualizados

Quatro modelos novos, pensados para objetos muito pequenos (ex.: insetos em fatias de 640 px). Os três primeiros fazem **segmentação por instância** e também devolvem caixas; o Faster R-CNN v2 só detecta.

| Nome no `--models` | Modelo | Tarefa | Pesos salvos em `model_checkpoints/fold_N/` | Configuração |
| --- | --- | --- | --- | --- |
| `YOLO26` | YOLO26-seg (Ultralytics) | máscara + caixa | `YOLO26/weights/best.pt` | `src/Detectors/YOLO26/config.py` |
| `RFDETR` | RF-DETR-Seg (Roboflow) | máscara + caixa | `RFDETR/checkpoint_best_total.pth` | `src/Detectors/RFDETR/config.py` |
| `MaskRCNN` | Mask R-CNN ResNet50-FPN v2 (torchvision) | máscara + caixa | `MaskRCNN/best.pth` | `src/Detectors/TorchvisionV2/config.py` |
| `FasterV2` | Faster R-CNN ResNet50-FPN v2 (torchvision) | caixa | `FasterV2/best.pth` | `src/Detectors/TorchvisionV2/config.py` |

### Instalação

Além das dependências do projeto:

```sh
pip install "ultralytics==8.4.233" "rfdetr[train,loggers,augment]==1.13.1" pycocotools torchmetrics
```

O RF-DETR exige uma versão nova do `supervision`; por isso o `DetectionsYolov8.py` deixou de depender do `supervision` 0.1.0 (a saída do YOLOv8 não mudou).

### Dataset

O mesmo de sempre: `dataset/all/train/_annotations.coco.json` + imagens, e as dobras geradas pelo `utils/geraDobras.py`. Para os modelos de segmentação, as anotações precisam ter o campo `segmentation` (polígonos ou RLE). Anotações só com caixa continuam funcionando: a caixa vira um retângulo de máscara.

Cada modelo monta sozinho o formato de que precisa a partir das dobras (YOLO-seg ou pastas Roboflow-COCO) e apaga a cópia temporária ao terminar. Os ids de categoria do COCO são preservados nas predições.

### Execução

No `main.py`, coloque `APENAS_TESTE = False` para treinar e rode:

```sh
cd src
python main.py --models YOLO26 RFDETR MaskRCNN FasterV2
```

Cada treino roda em um processo separado (funciona no Windows sem o guarda `__main__` no `main.py`).

### Resultados

- `results/results.csv`: métricas de **caixa** de todos os modelos (mesmo formato de antes).
- `results/results_segm.csv`: métricas de **máscara** (`mask_mAP`, `mask_mAP50`, `mask_mAP75`, `mask_mAP_small`) dos modelos que segmentam.

As duas tabelas são calculadas pelo mesmo código (torchmetrics) para todos os modelos. Para comparar modelos, use esses números e não os do log da Ultralytics: a Ultralytics calcula o mAP de máscara em resolução reduzida, o que penaliza objetos de poucos pixels.

Atenção: o `LIMIAR_THRESHOLD = 0.2` do `ResultsDetections.py` descarta predições abaixo desse score **antes** do cálculo do mAP. Isso subestima o mAP, sobretudo de modelos pouco treinados; para o mAP padrão do COCO, use um limiar próximo de 0,001–0,05.

### Ajustes para objetos pequenos

- **YOLO26 com cabeça P2:** no `YOLO26/config.py`, descomente `MODEL = 'Detectors/YOLO26/yolo26s-seg-p2.yaml'` e `PRETRAINED = 'yolo26s-seg.pt'`. O `.yaml` foi gerado a partir do `yolo26-p2.yaml` da Ultralytics com a cabeça de segmentação.
- **Resolução igual nos quatro modelos (~640):** YOLO26 em 640, RF-DETR em 648 (múltiplo de 24; a nativa do Seg-Small é 384, que encolheria os insetos) e Faster/Mask R-CNN com menor lado 640. Para a ablação de resolução, o torchvision usa 800 por padrão.
- Todos usam flip vertical e horizontal e variação leve de cor.

## Adição de Novos Modelos

### 1. Estrutura de Pastas

```plaintext
src/Detectors
├── Detr
├── FasterRCNN
└── YOLOV8
```

### 2. Estrutura das Redes

```plaintext
YOLOV8
├── config.py
├── DetectionsYolov8.py
├── GeraLabels.py
├── RunYOLOV8.py
└── TreinoYOLOV8.sh
```

Em todas as pastas das redes há três arquivos principais: `config.py`, `GeraLabels.py` e `Treino.sh`.

- **config.py**: Neste arquivo, o usuário define os hiperparâmetros da rede, como taxa de aprendizado (`lr`), número de épocas, paciência, entre outros.
- **GeraLabels.py**: Este código verifica as pastas de anotação e gera os arquivos no formato adequado para a rede específica. Por exemplo, o YOLOV8 utiliza o formato:
  
  ```plaintext
  <class_id> <x_center> <y_center> <width> <height>
  ```
  
  Portanto, este script manipula os arquivos JSON para gerar essas anotações corretamente.
- **TreinoYOLOV8.sh**: Este script automatiza o processo de treinamento da rede, chamando recursivamente o código de treino correspondente.

### 3. Verificação de Dependências

Antes de rodar um novo modelo, é essencial verificar se todas as dependências necessárias estão instaladas e compatíveis com os modelos já existentes. Certifique-se de que bibliotecas como `torch`, `numpy`, `opencv`, entre outras, estejam na versão correta para evitar conflitos entre os modelos.


