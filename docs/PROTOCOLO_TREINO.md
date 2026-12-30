# Protocolo de treino e avaliação com fatias

Protocolo para detectar e segmentar insetos pequenos (30–50 px) em fotos de alta resolução (ex.: 4032 × 2268), comparando YOLO26-seg, RF-DETR-Seg, Mask R-CNN v2 e Faster R-CNN v2. As escolhas seguem a revisão da literatura do projeto. Todos os parâmetros ficam em `src/Detectors/common/config_protocolo.py`.

## 1. Divisão dos dados: por foto, antes de fatiar

- As dobras são sorteadas **por foto** (`utils/geraDobras.py`, com semente fixa e `-valperc 0.25`, que dá 60% treino, 20% validação e 20% teste) e só depois cada foto é fatiada. Assim, fatias da mesma foto nunca ficam em treino e teste ao mesmo tempo. O `geraFatias.py` confere isso e para se encontrar uma foto em dois conjuntos.
- Se várias fotos forem da mesma planta ou do mesmo dia, o ideal é mantê-las na mesma dobra (o `geraDobras.py` ainda não faz isso; precisa de metadados de origem).
- As mesmas 5 dobras servem para todos os modelos, o que permite os testes estatísticos entre modelos.

## 2. Fatiamento

- Fatias de **640 px com 20% de sobreposição**, iguais no treino e na inferência. A última fatia de cada linha/coluna é alinhada à borda da foto (como no SAHI).
- **Inseto cortado na borda:** entra na fatia só se **≥ 50% da área** estiver nela. A máscara é recortada e a caixa recalculada a partir da máscara (caixa justa). Com 20% de sobreposição, o inseto aparece inteiro em alguma fatia vizinha.
- A foto inteira reduzida não entra no treino (o SAHI original faz isso para objetos grandes): reduzida a 640 px, cada inseto ficaria com 5–8 px.

## 3. Fatias vazias: mineração de negativos (preferencial)

1. Primeiro treino: todas as fatias com inseto + **10% das fatias vazias**, sorteadas com semente.
2. Um modelo de referência (padrão: YOLO26) roda nas fatias vazias que ficaram de fora.
3. As que geram predição com score ≥ 0,3 (folha, sujeira, nervuras) entram no treino, das mais enganosas para as menos, até 1× o número de fatias com inseto.
4. Todos os modelos treinam de novo com esse treino ampliado. Como o mesmo modelo de referência escolhe os negativos, todos os modelos veem exatamente as mesmas fatias.

Validação e teste sempre têm **todas** as fatias.

## 4. Comparação justa

| | YOLO26-seg | RF-DETR-Seg | Mask R-CNN v2 | Faster R-CNN v2 |
| --- | --- | --- | --- | --- |
| Resolução de entrada | 640 | 648 (múltiplo de 24) | menor lado 640 | menor lado 640 |
| Pesos iniciais | COCO | COCO | COCO | COCO |
| Flip horizontal e vertical | sim | sim | sim | sim |
| Variação de cor | HSV leve (h 0,015, s 0,2, v 0,2) | ColorJitter 0,2 / hue 0,015 | ColorJitter 0,2 / hue 0,015 | ColorJitter 0,2 / hue 0,015 |
| Escala | ±20% (+ mosaic) | padrão do RF-DETR | — | — |
| Lote efetivo | 16 | 4 × 4 = 16 | 4 × 4 = 16 (acumulado) | 4 × 4 = 16 (acumulado) |
| Melhor modelo e parada (mAP50-95 na validação) | máscara | máscara | máscara | caixa |

A Ultralytics escolheria o melhor YOLO26 pela soma de caixa e máscara; o `train.py` troca esse critério pelo de máscara.

Diferenças que ficam (documentar no artigo): o mosaic e o multi-escala são próprios de cada biblioteca; no Mask e no Faster R-CNN, a normalização por lote (BatchNorm) continua vendo 4 imagens por vez. A resolução maior (ex.: menor lado 800 no torchvision) entra só como ablação.

## 5. Ablações sugeridas

- YOLO26 com cabeça P2 (`Detectors/YOLO26/yolo26-seg-p2.yaml`).
- Fatias de 640 contra 1280 px (mAP × tempo por foto).
- Resolução de entrada nativa de cada modelo.

## 6. Avaliação

- **Métrica principal na foto inteira** (`Detectors/common/avaliacao_foto.py`): a foto de teste é fatiada como no treino, o modelo roda em cada fatia e as predições são juntadas (greedy NMM: partes de um mesmo inseto em fatias vizinhas viram uma só, caixas e máscaras unidas). Métricas pelo pycocotools contra as anotações da foto, com **caixas do ground truth derivadas das máscaras** (as caixas originais são folgadas).
- Limiar de score **0,01** para o mAP, inclusive nos R-CNN (o padrão do torchvision é 0,05; o 0,2 do `ResultsDetections.py` antigo subestima o mAP).
- **Contagem** (MAE, RMSE, F1): o limiar de score é escolhido em cada dobra, para cada modelo, como o de maior F1 de contagem nas fotos de **validação**, e só então aplicado às de teste (Genaev et al. 2026).
- Relatar: box e mask mAP, mAP50, mAP75, AP de objetos pequenos e médios, MAE/RMSE/F1 da contagem e **ms por foto** (fatiar + predizer + juntar).
- Saída: `results/results_foto_inteira.csv` (com o limiar usado) e `results/contagem_foto_inteira.csv` (real e predito por foto, para testes pareados). As métricas por fatia (`results.csv`, `results_segm.csv`) ficam como complemento.
- Não use o mAP de máscara do log da Ultralytics para comparar modelos: ele é calculado em resolução reduzida e penaliza objetos de poucos pixels.

## 7. Registro por época

Em `model_checkpoints/fold_N/<modelo>/registro_epocas/`:

- `subconjunto.json`: 30 fatias de validação fixas (sorteadas com semente: sem inseto, com poucos e com muitos).
- `predicoes_epoca_XXX_subconjunto.json.gz`: predições do subconjunto a cada época (COCO, máscaras em RLE).
- `predicoes_epoca_XXX_todas.json.gz`: predições de todas as fatias de validação a cada 5 épocas.
- `epoca_XXX/`: o subconjunto desenhado a cada 5 épocas; `melhor/` e `ultima/`. Azul = ground truth, verde = predição.
- Qualquer época gravada pode ser desenhada depois: `python utils/desenhaEpoca.py <pasta registro_epocas> --epoca 37`.

## 8. Reprodutibilidade

- Semente fixa (`SEMENTE = 42`) nas dobras, no sorteio de fatias vazias, no subconjunto do registro e no treino dos quatro modelos. Em GPU ainda pode haver pequenas diferenças entre execuções.
- Anotar as versões de `torch`, `ultralytics`, `rfdetr` e `torchvision` usadas (o notebook do Colab imprime).

## 9. Ordem de execução

```sh
cd utils
python geraDobras.py -annotations ../dataset/fotos/train/_annotations.coco.json -json ../dataset/fotos/filesJSON/ -folds 5 -seed 42 -valperc 0.25
python geraFatias.py -y

cd ../src
python main.py --models YOLO26 --treinar             # 1º treino (modelo de referência)
cd ../utils
python mineraNegativos.py --modelo YOLO26           # acrescenta as fatias vazias difíceis
# mova src/model_checkpoints e results para outra pasta (são do 1º treino)
cd ../src
python main.py --models YOLO26 RFDETR MaskRCNN FasterV2 --treinar --continuar --sem-imagens
```

`--continuar` retoma de onde parou: pula modelos/dobras concluídos (marca `.concluido`), continua treinos interrompidos (YOLO26: `last.pt`; RF-DETR: `last.ckpt`; R-CNN: `retomada.pth`) e não apaga os resultados já calculados. `--sem-imagens` evita salvar uma imagem desenhada de cada fatia de teste (o registro por época já cobre a inspeção visual).

Comece por **uma dobra e um modelo** para validar o fluxo antes da rodada completa. No Colab, use `notebooks/colab_protocolo.ipynb`.
