"""Configuração central do protocolo de treino e avaliação com fatias.

Um lugar só para os parâmetros que precisam ser iguais em todos os modelos.
Ver docs/PROTOCOLO_TREINO.md.
"""

SEMENTE = 42

# ---------------------------------------------------------------- Pastas
# Fotos originais (inteiras) + COCO completo:   dataset/fotos/train/_annotations.coco.json
# Dobras por foto (geraDobras.py):              dataset/fotos/filesJSON/fold_N_{train,val,test}.json
# Fatias geradas (usadas no treino):            dataset/all/train/  e  dataset/all/filesJSON/
FOTOS_DIR = '../dataset/fotos'
FATIAS_DIR = '../dataset/all'
EXTRAS_DIR = '../dataset/all/extras'   # fatias vazias de treino, mapa fatia->foto (fora de filesJSON)

# ---------------------------------------------------------------- Fatiamento
TAMANHO_FATIA = 640        # mesmo tamanho no treino e na inferência
SOBREPOSICAO = 0.2         # 20% entre fatias vizinhas
MIN_VISIVEL = 0.5          # inseto cortado na borda entra só se >= 50% da área estiver na fatia
QUALIDADE_JPEG = 95        # qualidade das fatias salvas

# Fatias vazias no treino (validação e teste sempre têm todas as fatias)
FRACAO_VAZIAS_TREINO = 0.10   # fração sorteada das fatias vazias no 1º treino

# ---------------------------------------------------------------- Mineração de negativos
# Fatias vazias de treino em que o modelo de referência detecta algo com
# score >= LIMIAR_NEGATIVO entram no treino (até MAX_NEGATIVOS_POR_POSITIVA x
# o número de fatias com inseto).
LIMIAR_NEGATIVO = 0.3
MAX_NEGATIVOS_POR_POSITIVA = 1.0

# ---------------------------------------------------------------- Avaliação na foto inteira
LIMIAR_SCORE_MAP = 0.01      # limiar baixo para o mAP (padrão COCO usa quase todas as predições)
# Limiar para contar insetos (MAE/RMSE): escolhido em cada dobra, para cada modelo,
# como o que dá o maior F1 de contagem nas fotos de validação.
LIMIARES_CONTAGEM = tuple(i / 100 for i in range(1, 100))
IOS_JUNCAO = 0.5             # junta predições de fatias vizinhas se a interseção cobre >= 50% da menor
MAX_DETECCOES_FOTO = 500

# ---------------------------------------------------------------- Registro por época
REGISTRO_ATIVO = True
REGISTRO_N_IMAGENS = 30          # subconjunto fixo de fatias de validação (vazias / poucos / muitos insetos)
REGISTRO_LIMIAR_DESENHO = 0.2    # score mínimo para desenhar
REGISTRO_LIMIAR_JSON = 0.05      # score mínimo para gravar no JSON
REGISTRO_IMAGENS_A_CADA = 5      # desenha o subconjunto a cada N épocas (+ melhor e última)
REGISTRO_JSON_TODAS_A_CADA = 5   # grava predições de TODAS as fatias de validação a cada N épocas (0 = nunca)
