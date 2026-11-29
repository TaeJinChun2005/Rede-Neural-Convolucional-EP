# -*- coding: utf-8 -*-

#-----------------------------------------------------------------------------------------------------------------
# Universidade de São Paulo - Escola de Artes, Ciências e Humanidades (EACH-USP)
# Disciplina: ACH2016 - Inteligência Artificial
# Docente: Profa. Dra. Sarajane Marques Peres
# Projeto: Reconhecimento de Vestuário (Fashion MNIST) utilizando Redes Neurais Convolucionais (CNN) - Convolutional Neural Network
#
# Integrantes do Grupo (Nome - Número USP):
# - Tae Jin Chun          - 15675241
# - Yago Bueno Costa      - 15526071
# - Lucas Puga Agifu      - 15639581
# - Rafael Vinicius Nunes - 10751960
# - Pedro Neves Martins   - 14603311
#-----------------------------------------------------------------------------------------------------------------

import copy
import os
import random
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from skimage.feature import hog
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

# =================================================================================================================
# CONFIGURAÇÕES E HIPERPARÂMETROS GLOBAIS (Passo 0 - Fausett)
# =================================================================================================================

# Semente dos geradores pseudoaleatórios (Python, NumPy e PyTorch): garante que o particionamento dos dados e a
# inicialização dos pesos sejam reproduzíveis entre execuções (na MLP o sorteio não era fixado)
semente_aleatoria = 42

# Dimensões de cada imagem de entrada do Fashion MNIST: 28x28 pixels em tons de cinza (1 canal)
# Na MLP o vetor de entrada x tinha n = 120 pixels achatados (12x10); na CNN a imagem mantém sua estrutura 2D
canais_entrada = 1      # C: número de canais da imagem (1 = tons de cinza; uma imagem RGB teria 3)
altura_imagem = 28      # H: número de linhas de pixels
largura_imagem = 28     # W: número de colunas de pixels

# Número total de classes do Fashion MNIST (m = 10 neurônios na camada de saída, no problema multiclasse)
# Na MLP: m = 26 (letras A-Z)
quantidade_classes = 10

# Par de classes usado na tarefa de classificação binária (índices das classes do Fashion MNIST):
# 0 = T-shirt/top | 1 = Trouser | 2 = Pullover | 3 = Dress | 4 = Coat | 5 = Sandal | 6 = Shirt | 7 = Sneaker | 8 = Bag | 9 = Ankle boot
# O par padrão (0, 6) = (T-shirt/top, Shirt) é o mais difícil de separar visualmente e, portanto, o mais informativo
classes_binarias = (0, 6)

# Tamanho do mini-lote (batch size): número de imagens processadas em paralelo a cada atualização dos pesos
# Na MLP a atualização era Online / Padrão a Padrão (lote = 1); na CNN usa-se Mini-Batch para viabilizar o tempo de treino
tamanho_lote = 64

# Proporção do conjunto de treinamento separada para validação (Early Stopping): mesmos 10% adotados na MLP
# O Fashion MNIST já possui particionamento oficial (60.000 treino / 10.000 teste), por isso o holdout 80/20 da MLP
# (proporcao_treino_padrao) não é mais necessário: o conjunto de teste oficial é mantido intacto
proporcao_validacao_padrao = 0.1

# ---- Modo de representação da entrada: pixels brutos (False) ou descritor HOG extraído com scikit-image (True) ----
# O enunciado exige ao menos uma das duas formas; apresentar ambas é benéfico para a avaliação
usar_hog = False

# Parâmetros do descritor HOG (Histogram of Oriented Gradients - Dalal & Triggs, 2005):
# - orientações: número de faixas (bins) do histograma de direções do gradiente, cobrindo 0° a 180°
# - pixels por célula: região 4x4 sobre a qual cada histograma é acumulado -> 28/4 = 7x7 células
# - células por bloco: janela 2x2 de células normalizada em conjunto (L2-Hys) -> (7-2+1) = 6x6 blocos
# Cada bloco gera 2 x 2 x 9 = 36 valores; estes são organizados como 36 CANAIS de um mapa espacial 6x6,
# preservando a disposição 2D que a convolução precisa: entrada HOG da CNN = (N, 36, 6, 6)
hog_orientacoes = 9
hog_pixels_por_celula = (4, 4)
hog_celulas_por_bloco = (2, 2)

# ---- Hiperparâmetros do Extrator de Características (Blocos Convolucionais: Conv2d -> ELU -> MaxPool2d) ----
# canais_por_bloco: out_channels de cada Conv2d; o comprimento da lista define o NÚMERO DE BLOCOS (L)
# Ex.: [16] -> 1 bloco | [16, 32] -> 2 blocos (padrão) | [16, 32, 64] -> 3 blocos (variação exigida no checklist)
canais_por_bloco = [16, 32]

# No modo HOG a entrada já é um mapa reduzido (36, 6, 6): com 2 blocos ele colapsaria para 1x1 (in_features = 32).
# Por isso o padrão para HOG é 1 bloco: (36, 6, 6) -> Conv -> (16, 6, 6) -> Pool -> (16, 3, 3) -> in_features = 144
canais_por_bloco_hog = [16]

# kernel_size (K): lado do filtro (kernel) quadrado K x K que desliza sobre o mapa de entrada.
# K = 3 é o menor tamanho que captura vizinhança em todas as direções (bordas, cantos, texturas finas)
tamanho_kernel = 3

# stride (S): passo do deslocamento do kernel; S = 1 avalia o filtro em TODAS as posições (nenhuma redução espacial)
passo_convolucao = 1

# padding (P): moldura de zeros acrescentada às bordas; com K = 3 e S = 1, P = (K - 1) / 2 = 1 preserva H e W
# ("same padding"), de modo que a redução espacial fica a cargo exclusivamente do Pooling
preenchimento = 1

# Pooling: janela 2x2 com stride 2 (Max Pooling) -> divide H e W por 2, mantendo o maior valor de cada janela
tamanho_pooling = 2

# ---- Hiperparâmetros do Cabeçote Denso (estrutura da MLP do Objetivo 1) ----
# Neurônios na camada escondida densa (p): mesmo valor p = 60 utilizado na MLP
neuronios_ocultos = 60

# Intervalo de inicialização uniforme dos pesos e bias de TODAS as camadas (kernels, V, W): U(-0.1, +0.1), como na MLP
limite_inicializacao_pesos = 0.1

# ---- Configurações de Aprendizado (Backpropagation / Gradiente Descendente com Termo de Momento) ----
# Taxa de aprendizagem (alpha / eta): controla o tamanho do passo na direção oposta ao gradiente do erro (mesma da MLP)
taxa_aprendizagem = 0.1

# Termo de momento (mu): fração da atualização anterior somada à atual (Fausett, Seção 6.2 - "Momentum"):
#   Delta w(t+1) = -alpha * dE/dw + mu * Delta w(t)
# Acelera o avanço em direções consistentes do gradiente e amortece oscilações entre mini-lotes.
# Nota de calibração teórica: no problema multiclasse (m = 10) com saída Sigmoid e alvo One-Hot {0, 1}, 9 das 10 saídas
# possuem alvo t_k = 0. Um momento elevado (ex.: mu = 0.9, cujo ganho efetivo é alpha / (1 - mu) = 10 * alpha) empurra
# todas as unidades de saída simultaneamente para valores muito negativos logo nos primeiros lotes, fazendo y_k -> 0,
# f'(y_in_k) = y_k * (1 - y_k) -> 0 (saturação da Sigmoid) e estacionando o erro em E = 0.5. Com mu = 0.5 (ganho 2x),
# preserva-se alpha = 0.1 da MLP sem provocar saturação prematura.
momento = 0.5

# Número máximo de épocas (uma época = uma passagem completa pelas 54.000 imagens de treino)
# Na MLP: 100 épocas; na CNN cada época realiza ~844 atualizações de mini-lote e converge em poucas dezenas de épocas
epocas_treino = 15

# Early Stopping: épocas consecutivas sem melhora no erro de validação e redução mínima considerada melhora
# Paciência proporcional ao total de épocas da CNN
paciencia_early_stopping = 5
delta_minimo_early_stopping = 1e-4

# Dispositivo de processamento: GPU (CUDA), se disponível, ou CPU. Todos os tensores e pesos precisam residir nele
dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hardware da máquina onde os experimentos foram executados (informado manualmente; ajuste se rodar em outra máquina)
DESCRICAO_HARDWARE = "CPU AMD Ryzen 5 3500U (4 núcleos / 8 threads, 2,10 GHz base), 12 GB RAM DDR4, sem GPU dedicada (treino em CPU)"

# Identificação oficial do grupo inserida no cabeçalho de todos os artefatos exportados (exigência do enunciado)
CABECALHO_GRUPO = (
    "# Identificação do Grupo (EACH-USP | ACH2016 - Inteligência Artificial)\n"
    "# - Tae Jin Chun          - 15675241\n"
    "# - Yago Bueno Costa      - 15526071\n"
    "# - Lucas Puga Agifu      - 15639581\n"
    "# - Rafael Vinicius Nunes - 10751960\n"
    "# - Pedro Neves Martins   - 14603311\n"
)


# =================================================================================================================
# LEITURA, PRÉ-PROCESSAMENTO E PARTICIONAMENTO DOS CONJUNTOS DE DADOS
# =================================================================================================================
def fixa_semente(semente):
    """
    Fixa a semente de todos os geradores pseudoaleatórios utilizados no projeto (random, NumPy e PyTorch),
    tornando reproduzíveis o embaralhamento dos dados, a inicialização dos pesos e a ordem dos mini-lotes.
    """
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)


def carrega_dataset(diretorio_dados):
    """
    Carrega o conjunto Fashion MNIST (baixando-o automaticamente na primeira execução), converte as imagens para
    tensores no formato exigido pela CNN e realiza a codificação One-Hot dos rótulos alvo (t), assim como na MLP.

    Nomenclatura teórica (Fausett / Haykin):
    - X: Tensor de padrões de entrada de dimensão (N, C, H, W) = (N, 1, 28, 28), onde N é o número de amostras,
         C o número de canais, H a altura e W a largura. Cada amostra X[i] é uma imagem x de 1 x 28 x 28 = 784 valores,
         normalizados para o intervalo [-1, +1] (mesmo domínio bipolar da MLP).
    - Y: Matriz de padrões alvo (target) de dimensão (N, m) = (N, 10), onde cada linha é um vetor t = [t_1, ..., t_m]
         codificado em One-Hot binário (1.0 na classe correta e 0.0 nas demais), exatamente como na MLP.
    """
    # ---------------------------[Download e Leitura dos Arquivos Brutos]---------------------------
    # train=True  -> 60.000 imagens de treinamento | train=False -> 10.000 imagens de teste (particionamento oficial)
    # download=True baixa os arquivos para 'diretorio_dados' apenas se eles ainda não existirem
    base_treino = datasets.FashionMNIST(root=diretorio_dados, train=True, download=True)
    base_teste = datasets.FashionMNIST(root=diretorio_dados, train=False, download=True)

    # Nomes das 10 classes em ordem de índice (equivalente à lista 'categorias' A-Z da MLP)
    categorias = list(base_treino.classes)
    print(f"DEBUG: Classes detectadas no Fashion MNIST: {categorias}")

    # ---------------------------[Processamento das Imagens (X)]---------------------------
    # .data possui dimensão (N, H, W) = (60000, 28, 28) com tipo uint8 (inteiros de 0 a 255) e SEM o eixo de canais
    # 1) .float() converte uint8 -> float32 (necessário, pois os pesos da rede são float32)
    # 2) / 255.0 reescala os pixels de [0, 255] para [0, 1]
    # 3) * 2.0 - 1.0 reescala de [0, 1] para [-1, +1], reproduzindo o domínio bipolar (-1 / +1) dos pixels da MLP
    X_treino = (base_treino.data.float() / 255.0) * 2.0 - 1.0
    X_teste = (base_teste.data.float() / 255.0) * 2.0 - 1.0

    # Ajuste de formato (N, H, W) -> (N, C, H, W): unsqueeze(1) insere o eixo de canais C = 1 na posição 1
    # Este é o formato NCHW exigido pela camada Conv2d do PyTorch: (60000, 28, 28) -> (60000, 1, 28, 28)
    X_treino = X_treino.unsqueeze(1)
    X_teste = X_teste.unsqueeze(1)

    # ---------------------------[Processamento dos Rótulos (Y)]---------------------------
    # .targets possui dimensão (N,) com o índice inteiro da classe (0 a 9) de cada imagem
    # one_hot gera a matriz (N, 10) com 1 na classe correta e 0 nas demais; .float() converte para 1.0 / 0.0
    # (equivale ao pd.get_dummies(..., dtype=float) usado na MLP)
    Y_treino = torch.nn.functional.one_hot(base_treino.targets, num_classes=quantidade_classes).float()
    Y_teste = torch.nn.functional.one_hot(base_teste.targets, num_classes=quantidade_classes).float()

    print(f"DEBUG: Fashion MNIST carregado com sucesso a partir de '{diretorio_dados}'!")
    print("-" * 50)
    print(f"DEBUG: Total de amostras de treinamento (antes da validação): {X_treino.shape[0]}")
    print(f"DEBUG: Total de amostras de teste: {X_teste.shape[0]}")

    return X_treino, Y_treino, X_teste, Y_teste, categorias


def extrai_caracteristicas_hog(X_imagens, caminho_cache=None):
    """
    Substitui os pixels brutos pelo descritor HOG (Histogram of Oriented Gradients), extraído com a biblioteca
    especializada scikit-image (skimage.feature.hog), conforme exigido pelo enunciado para garantir a corretude.

    Funcionamento resumido do HOG:
    1) Calcula o gradiente de intensidade (magnitude e direção) em cada pixel da imagem.
    2) Divide a imagem em células de 4x4 pixels e acumula, em cada célula, um histograma de 9 direções
       (0° a 180°) ponderado pela magnitude do gradiente -> grade de 7x7 células.
    3) Agrupa as células em blocos 2x2 sobrepostos e normaliza cada bloco (L2-Hys), tornando o descritor
       robusto a variações de iluminação e contraste -> grade de 6x6 blocos com 2 x 2 x 9 = 36 valores cada.

    Ajuste de formato para a CNN: (N, 1, 28, 28) -> (N, 36, 6, 6)
    O HOG é mantido como mapa espacial (cada bloco ocupa uma posição (i, j) e seus 36 valores viram canais),
    em vez de achatado em um vetor de 1296 posições, para que a convolução continue explorando a vizinhança 2D.
    """
    # ---------------------------[Reaproveitamento do Cache]---------------------------
    # A extração percorre as imagens uma a uma; o resultado é salvo em .npy para evitar recalcular em cada execução
    if caminho_cache is not None and os.path.exists(caminho_cache):
        print(f"DEBUG: Descritores HOG carregados do cache '{caminho_cache}'")
        return torch.from_numpy(np.load(caminho_cache))

    # Desfaz a normalização bipolar [-1, +1] -> [0, 1] e remove o eixo de canais: (N, 1, 28, 28) -> (N, 28, 28)
    imagens = ((X_imagens.squeeze(1) + 1.0) / 2.0).numpy()

    lista_descritores = []
    for imagem in imagens:
        # feature_vector=False mantém a estrutura espacial do descritor:
        # dimensão (blocos_linha, blocos_coluna, celulas_bloco_linha, celulas_bloco_coluna, orientacoes) = (6, 6, 2, 2, 9)
        descritor = hog(imagem,
                        orientations=hog_orientacoes,
                        pixels_per_cell=hog_pixels_por_celula,
                        cells_per_block=hog_celulas_por_bloco,
                        block_norm='L2-Hys',
                        feature_vector=False)

        # (6, 6, 2, 2, 9) -> reshape -> (6, 6, 36) -> transpose -> (36, 6, 6) = (C, H, W)
        descritor = descritor.reshape(descritor.shape[0], descritor.shape[1], -1).transpose(2, 0, 1)
        lista_descritores.append(descritor)

    # Empilha as N amostras -> (N, 36, 6, 6). Após a normalização L2-Hys cada valor pertence a [0, 1];
    # a reescala * 2 - 1 leva os descritores ao mesmo domínio bipolar [-1, +1] adotado para os pixels
    X_hog = np.stack(lista_descritores).astype(np.float32) * 2.0 - 1.0

    if caminho_cache is not None:
        np.save(caminho_cache, X_hog)
        print(f"DEBUG: Descritores HOG salvos em cache em '{caminho_cache}'")

    return torch.from_numpy(X_hog)


def filtra_classes_binarias(X, Y, categorias, classes):
    """
    Constrói a tarefa de Classificação Binária a partir do conjunto multiclasse: mantém apenas as amostras
    pertencentes às duas classes escolhidas e reduz o vetor alvo t de m = 10 para m = 2 posições (One-Hot de 2 colunas).

    Exemplo para classes = (0, 6): t = [1, 0] -> T-shirt/top | t = [0, 1] -> Shirt
    """
    classe_a, classe_b = classes

    # Índice inteiro da classe de cada amostra: argmax do vetor One-Hot ao longo da dimensão 1 -> dimensão (N,)
    # (mesma regra Y[i].index(max(Y[i])) utilizada na MLP)
    indices_classe = Y.argmax(dim=1)

    # Máscara booleana de dimensão (N,): True somente para as amostras das duas classes selecionadas
    mascara = (indices_classe == classe_a) | (indices_classe == classe_b)

    # Seleciona as amostras filtradas (N_bin, 1, 28, 28) e as DUAS colunas de interesse do alvo -> (N_bin, 2)
    # A ordem [classe_a, classe_b] define: coluna 0 = classe_a e coluna 1 = classe_b
    X_bin = X[mascara]
    Y_bin = Y[mascara][:, [classe_a, classe_b]]

    categorias_bin = [categorias[classe_a], categorias[classe_b]]
    print(f"DEBUG: Tarefa binária configurada: {categorias_bin[0]} (t = [1, 0]) vs {categorias_bin[1]} (t = [0, 1])")
    print(f"DEBUG: Amostras mantidas após o filtro binário: {X_bin.shape[0]}")

    return X_bin, Y_bin, categorias_bin


def separar_validacao(X_treino, Y_treino, proporcao_validacao=0.1):
    """
    Separa uma fatia do conjunto de treinamento (10%) para compor o Conjunto de Validação,
    utilizado exclusivamente para monitorar a generalização da rede e acionar o Early Stopping
    sem contaminar o Conjunto de Teste. (Mesma lógica da MLP, agora aplicada diretamente sobre tensores.)
    """
    # Permutação aleatória dos índices 0..N-1: embaralha X e Y com a MESMA ordem, preservando o alinhamento
    # entre cada imagem de entrada e seu rótulo alvo (equivale ao random.shuffle(zip(X, Y)) da MLP)
    permutacao = torch.randperm(X_treino.shape[0])

    # Quantidade de amostras de validação: ex.: int(60000 * 0.1) = 6000
    tamanho_val = int(X_treino.shape[0] * proporcao_validacao)

    # Os primeiros 'tamanho_val' índices embaralhados formam a validação; os demais, o treino efetivo
    indices_val = permutacao[:tamanho_val]
    indices_treino_red = permutacao[tamanho_val:]

    # Indexação avançada: X[indices] mantém a dimensão (n, C, H, W) e Y[indices] mantém (n, m)
    X_val, Y_val = X_treino[indices_val], Y_treino[indices_val]
    X_treino_red, Y_treino_red = X_treino[indices_treino_red], Y_treino[indices_treino_red]

    return X_treino_red, Y_treino_red, X_val, Y_val


def cria_dataloaders(X_treino, Y_treino, X_val, Y_val, X_teste, Y_teste, tamanho_lote):
    """
    Empacota os tensores (x, t) de cada partição em DataLoaders, que fornecem à rede os mini-lotes de imagens:
    - Cada iteração do DataLoader devolve um par (x_lote, t_lote) com dimensões:
        x_lote: (B, C, H, W) = (64, 1, 28, 28)   |   t_lote: (B, m) = (64, 10)
      onde B é o tamanho do mini-lote (o último lote da época pode ter B menor).
    - Treino: shuffle=True reembaralha as amostras a CADA época (análogo a percorrer os pares (x : t) do Passo 2
      da Fausett em ordem aleatória), reduzindo a dependência da ordem dos dados no gradiente.
    - Validação e Teste: shuffle=False, pois apenas o Feedforward é executado e a ordem não altera as métricas.
    """
    # TensorDataset associa X[i] e Y[i] por índice, formando o par (x : t) de cada amostra
    conjunto_treino = TensorDataset(X_treino, Y_treino)
    conjunto_val = TensorDataset(X_val, Y_val)
    conjunto_teste = TensorDataset(X_teste, Y_teste)

    loader_treino = DataLoader(conjunto_treino, batch_size=tamanho_lote, shuffle=True)
    loader_val = DataLoader(conjunto_val, batch_size=tamanho_lote, shuffle=False)
    loader_teste = DataLoader(conjunto_teste, batch_size=tamanho_lote, shuffle=False)

    return loader_treino, loader_val, loader_teste


def verifica_formato_tensores(X, Y, nome_conjunto):
    """
    Imprime e valida as dimensões dos tensores de um conjunto: garante que a entrada está no formato (N, C, H, W),
    que o alvo está no formato (N, m) e que os valores pertencem ao intervalo [-1, +1] antes de seguir para a rede.
    (C, H, W) = (1, 28, 28) para pixels brutos ou (36, 6, 6) para o descritor HOG.
    """
    assert X.dim() == 4, f"X deveria ter 4 dimensões (N, C, H, W), mas possui {X.dim()}"
    assert X.min() >= -1.0 and X.max() <= 1.0, "Os valores de entrada deveriam pertencer a [-1, +1]"
    assert Y.dim() == 2 and Y.shape[0] == X.shape[0], f"Alvo desalinhado com a entrada: {tuple(Y.shape)}"
    assert torch.all(Y.sum(dim=1) == 1.0), "Cada vetor alvo t deveria ser One-Hot (soma 1)"

    print(f"DEBUG: [{nome_conjunto}] X: {tuple(X.shape)} (N, C, H, W) | Y: {tuple(Y.shape)} (N, m) | "
          f"valores em [{X.min().item():.1f}, {X.max().item():.1f}] | tipo: {X.dtype}")


# =================================================================================================================
# MODELAGEM DA ARQUITETURA INTEGRADA: EXTRATOR CONVOLUCIONAL + CABEÇOTE DENSO (MLP)
# =================================================================================================================
def calcula_dimensao_saida(dimensao_entrada, tamanho_kernel, passo, preenchimento):
    """
    Calcula a dimensão espacial (altura ou largura) na saída de uma Conv2d ou de um MaxPool2d:
        H_out = floor( (H_in + 2P - K) / S ) + 1
    - H_in: dimensão de entrada | K: kernel_size | S: stride | P: padding
    Exemplos com a arquitetura padrão:
    - Conv2d (K=3, S=1, P=1) sobre 28: floor((28 + 2 - 3) / 1) + 1 = 28   (preserva a dimensão)
    - MaxPool2d (K=2, S=2, P=0) sobre 28: floor((28 + 0 - 2) / 2) + 1 = 14   (reduz pela metade)
    """
    return (dimensao_entrada + 2 * preenchimento - tamanho_kernel) // passo + 1


class RedeNeuralCNN(nn.Module):
    """
    Rede Neural Convolucional composta por dois estágios acoplados pelo Flatten:

    1) EXTRATOR DE CARACTERÍSTICAS (L blocos convolucionais, um por elemento de 'canais_por_bloco'):
       Cada bloco aplica Conv2d -> ELU -> MaxPool2d.
       - Conv2d: cada um dos C_out kernels W[o] de dimensão (C_in, K, K) desliza sobre a entrada e calcula, em cada
         posição (i, j), a entrada líquida do "neurônio convolucional" (análoga ao z_in_j da Fausett):
             y_in[o, i, j] = b_o + sum_{c=1}^{C_in} sum_{u=0}^{K-1} sum_{v=0}^{K-1} W[o, c, u, v] * x[c, i*S + u - P, j*S + v - P]
         Diferença fundamental para a camada densa: os MESMOS pesos W[o] são compartilhados por todas as posições
         (compartilhamento de pesos) e cada neurônio enxerga apenas uma vizinhança K x K (campo receptivo local).
       - ELU: f(u) = u se u > 0, senão (exp(u) - 1) -> mesma ativação da camada escondida escolhida na MLP.
       - MaxPool2d: mantém o maior valor de cada janela 2x2 (sem pesos treináveis), reduzindo H e W pela metade e
         conferindo pequena invariância a translações.

    2) CABEÇOTE DENSO (a MLP do Objetivo 1, com uma camada escondida):
       - Flatten: reorganiza (B, C_L, H_L, W_L) em (B, n), onde n = in_features = C_L * H_L * W_L.
                  O vetor achatado desempenha o papel do vetor de entrada x = [x_1, ..., x_n] da MLP.
       - Camada escondida (Passo 4 - Fausett): z_in_j = v_{0j} + sum_{i=1}^{n} x_i * v_{ij}   |  z_j = ELU(z_in_j)
       - Camada de saída  (Passo 5 - Fausett): y_in_k = w_{0k} + sum_{j=1}^{p} z_j * w_{jk}   |  y_k = Sigmoid(y_in_k)

    Fluxo do gradiente no Backward (calculado automaticamente pelo autograd do PyTorch ao chamar loss.backward()):
    - Saída     : delta_k = (t_k - y_k) * f'(y_in_k)                          (Passo 6 - Fausett)
    - Escondida : delta_j = (sum_k delta_k * w_{jk}) * f'(z_in_j)            (Passo 7 - Fausett)
    - Flatten   : apenas reorganiza o vetor de gradientes (n,) de volta para (C_L, H_L, W_L), sem alterar valores
    - MaxPool   : o gradiente de cada janela é roteado SOMENTE para a posição que continha o máximo no Forward;
                  as demais posições da janela recebem gradiente zero
    - ELU       : multiplica o gradiente por f'(u) = 1 se u > 0, senão f(u) + 1
    - Conv2d    : dE/dW[o, c, u, v] = soma, sobre TODAS as posições (i, j) e amostras do lote, de delta[o, i, j] * x[c, ...]
                  (como o peso é compartilhado, as contribuições de todas as posições se somam);
                  dE/db_o = soma de delta[o, i, j] sobre as posições; e o delta repassado ao bloco anterior é a
                  convolução "completa" de delta com o kernel rotacionado em 180°.
    """

    def __init__(self, canais_entrada, altura_entrada, largura_entrada, canais_por_bloco,
                 neuronios_ocultos, neuronios_saida,
                 tamanho_kernel=3, passo_convolucao=1, preenchimento=1, tamanho_pooling=2):
        # Inicializa a superclasse nn.Module, que passa a registrar automaticamente todos os parâmetros treináveis
        # (pesos e bias) das subcamadas declaradas abaixo, tornando-os visíveis ao otimizador e ao autograd
        super().__init__()

        # ------------------------- Estágio 1: Blocos Convolucionais (Extrator de Características) -------------------------
        # nn.ModuleList armazena os L blocos; a quantidade de blocos é definida pelo comprimento de 'canais_por_bloco'
        self.blocos_convolucionais = nn.ModuleList()

        # Dimensões (C, H, W) acompanhadas analiticamente bloco a bloco para determinar o in_features do cabeçote
        canais_atual, altura_atual, largura_atual = canais_entrada, altura_entrada, largura_entrada
        self.dimensoes_por_bloco = []

        for canais_saida in canais_por_bloco:
            bloco = nn.Sequential(
                # in_channels  (C_in) : número de canais (mapas) que chegam ao bloco (1 na imagem bruta, 36 no HOG)
                # out_channels (C_out): número de kernels aprendidos = número de mapas de características produzidos
                # kernel_size  (K)    : lado do kernel quadrado K x K -> cada kernel possui C_in * K * K pesos + 1 bias
                # stride       (S)    : passo do deslizamento do kernel (S = 1 -> todas as posições são avaliadas)
                # padding      (P)    : moldura de zeros nas bordas (P = 1 com K = 3 -> preserva H e W)
                nn.Conv2d(in_channels=canais_atual, out_channels=canais_saida,
                          kernel_size=tamanho_kernel, stride=passo_convolucao, padding=preenchimento),
                # Ativação não linear aplicada elemento a elemento em cada mapa (não altera a dimensão)
                nn.ELU(),
                # Max Pooling com janela 2x2 e stride 2: reduz H e W pela metade (sem parâmetros treináveis)
                nn.MaxPool2d(kernel_size=tamanho_pooling, stride=tamanho_pooling),
            )
            self.blocos_convolucionais.append(bloco)

            # Atualiza (C, H, W): primeiro pela convolução, depois pelo pooling (padding do pooling = 0)
            altura_atual = calcula_dimensao_saida(altura_atual, tamanho_kernel, passo_convolucao, preenchimento)
            largura_atual = calcula_dimensao_saida(largura_atual, tamanho_kernel, passo_convolucao, preenchimento)
            altura_atual = calcula_dimensao_saida(altura_atual, tamanho_pooling, tamanho_pooling, 0)
            largura_atual = calcula_dimensao_saida(largura_atual, tamanho_pooling, tamanho_pooling, 0)
            canais_atual = canais_saida

            # Proteção: blocos em excesso reduziriam o mapa a dimensão nula (ex.: HOG 6x6 suporta no máximo 2 blocos)
            if altura_atual < 1 or largura_atual < 1:
                raise ValueError(f"Blocos convolucionais em excesso: o mapa de características ficou com dimensão "
                                 f"({canais_atual}, {altura_atual}, {largura_atual}). Reduza 'canais_por_bloco'.")

            self.dimensoes_por_bloco.append((canais_atual, altura_atual, largura_atual))

        # ------------------------- Acoplamento: Flatten -------------------------
        # in_features = C_L * H_L * W_L -> ex.: 32 * 7 * 7 = 1568 para a arquitetura padrão sobre pixels 28x28
        self.in_features = canais_atual * altura_atual * largura_atual

        # nn.Flatten(start_dim=1) preserva o eixo do lote B e achata (C, H, W): (B, C_L, H_L, W_L) -> (B, in_features)
        self.achatamento = nn.Flatten(start_dim=1)

        # ------------------------- Estágio 2: Cabeçote Denso (MLP com uma camada escondida) -------------------------
        # Camada Escondida: matriz V^T de dimensão (p, n) = (60, in_features) + bias v_0 de dimensão (p,) = (60,)
        self.camada_oculta = nn.Linear(in_features=self.in_features, out_features=neuronios_ocultos)
        self.ativacao_oculta = nn.ELU()

        # Camada de Saída: matriz W^T de dimensão (m, p) = (m, 60) + bias w_0 de dimensão (m,)
        # m = 10 (multiclasse) ou m = 2 (binária)
        self.camada_saida = nn.Linear(in_features=neuronios_ocultos, out_features=neuronios_saida)

        # Sigmoid na saída: imagem em ]0, 1[, compatível com os alvos One-Hot {0, 1} (mesma justificativa da MLP)
        self.ativacao_saida = nn.Sigmoid()

        # Passo 0 (Fausett): inicialização dos pesos e bias
        self.inicializa_pesos()

    def inicializa_pesos(self):
        """
        Passo 0 (Fausett) - Inicialização dos Pesos e Bias de TODAS as camadas treináveis (kernels convolucionais,
        V e W do cabeçote denso), sorteando valores com distribuição uniforme no intervalo [-0.1, +0.1],
        exatamente como a função criaCamada() da MLP. (Por padrão o PyTorch usaria a inicialização de Kaiming.)
        """
        for camada in self.modules():
            if isinstance(camada, (nn.Conv2d, nn.Linear)):
                nn.init.uniform_(camada.weight, -limite_inicializacao_pesos, limite_inicializacao_pesos)
                nn.init.uniform_(camada.bias, -limite_inicializacao_pesos, limite_inicializacao_pesos)

    def forward(self, x, exibir_dimensoes=False):
        """
        Feedforward completo (Passos 3, 4 e 5 da Fausett, precedidos pelo extrator convolucional).
        Dimensões indicadas para a arquitetura padrão (canais_por_bloco = [16, 32]) com pixels brutos e lote B = 64:
            x : (64, 1, 28, 28) -> ... -> y : (64, m)
        Se exibir_dimensoes=True, imprime a dimensão do tensor após cada operação (útil para conferência e para o vídeo).
        """
        def registra(nome, tensor):
            if exibir_dimensoes:
                print(f"    {nome:<32} -> {tuple(tensor.shape)}")

        # PASSO 3 (Fausett) - As unidades de entrada recebem o padrão x (agora uma imagem com C canais)
        registra("Entrada x", x)                                    # (B, 1, 28, 28)

        # ------------------------- Extrator de Características -------------------------
        for indice, bloco in enumerate(self.blocos_convolucionais, start=1):
            convolucao, ativacao, pooling = bloco

            # Conv2d: (B, C_in, H, W) -> (B, C_out, H, W), pois K=3, S=1, P=1 preservam H e W
            # Bloco 1: (B, 1, 28, 28) -> (B, 16, 28, 28) | Bloco 2: (B, 16, 14, 14) -> (B, 32, 14, 14)
            x = convolucao(x)
            registra(f"Bloco {indice} - Conv2d", x)

            # ELU elemento a elemento: dimensão inalterada
            x = ativacao(x)
            registra(f"Bloco {indice} - ELU", x)

            # MaxPool2d 2x2 / stride 2: (B, C_out, H, W) -> (B, C_out, H/2, W/2)
            # Bloco 1: (B, 16, 28, 28) -> (B, 16, 14, 14) | Bloco 2: (B, 32, 14, 14) -> (B, 32, 7, 7)
            x = pooling(x)
            registra(f"Bloco {indice} - MaxPool2d", x)

        # ------------------------- Acoplamento CNN -> MLP -------------------------
        # Flatten: (B, 32, 7, 7) -> (B, 1568). Cada linha é o vetor x = [x_1, ..., x_n] entregue ao cabeçote denso
        x = self.achatamento(x)
        registra("Flatten (vetor x da MLP)", x)

        # ------------------------- Cabeçote Denso -------------------------
        # PASSO 4 (Fausett) - Camada Escondida: z_in = x V + v_0 -> (B, 1568) @ (1568, 60) + (60,) = (B, 60) | z = ELU(z_in)
        z = self.ativacao_oculta(self.camada_oculta(x))
        registra("Camada escondida densa (z)", z)

        # PASSO 5 (Fausett) - Camada de Saída: y_in = z W + w_0 -> (B, 60) @ (60, m) + (m,) = (B, m) | y = Sigmoid(y_in)
        y = self.ativacao_saida(self.camada_saida(z))
        registra("Camada de saída (y)", y)

        return y


def conta_parametros(modelo):
    """
    Retorna o total de parâmetros treináveis (pesos + bias) da rede. Para conferência manual:
    - Conv2d: C_out * (C_in * K * K + 1)  |  Linear: n_saida * (n_entrada + 1)
    Arquitetura padrão (pixels, m = 10): 16*(1*9+1) + 32*(16*9+1) + 60*(1568+1) + 10*(60+1) = 160 + 4640 + 94140 + 610 = 99550
    """
    return sum(parametro.numel() for parametro in modelo.parameters() if parametro.requires_grad)


# =================================================================================================================
# NÚCLEO MATEMÁTICO: FUNÇÃO DE CUSTO E AVALIAÇÃO DE CONJUNTOS (Fausett / Haykin)
# =================================================================================================================
def calculaErroQuadraticoLote(t_lote, y_lote):
    """
    Calcula o erro quadrático do mini-lote, generalizando calculaSomaErrosQuadraticos() da MLP:
    - Erro instantâneo de cada padrão p (Fausett / Haykin): E_p = 0.5 * sum_{k=1}^{m} (t_k - y_k)^2
    - Erro do lote: média sobre os B padrões -> E_lote = (1 / B) * sum_{p=1}^{B} E_p
    Usar a MÉDIA (e não a soma) torna o tamanho do passo independente de B: o gradiente resultante é a média dos
    gradientes individuais dos padrões do lote. O fator 0.5 simplifica dE_p/dy_k = -(t_k - y_k), como na MLP.
    """
    # t_lote, y_lote: (B, m) -> (t - y)^2 elemento a elemento: (B, m) -> soma em k (dim=1): (B,) -> média em B: escalar
    return 0.5 * ((t_lote - y_lote) ** 2).sum(dim=1).mean()


def avaliar_conjunto(modelo, loader):
    """
    Executa apenas o Feedforward (sem Backpropagation) sobre um conjunto completo e retorna:
    - o erro quadrático médio por padrão: (1 / N) * sum_p E_p   (equivalente a calcular_erro_conjunto() da MLP)
    - a acurácia percentual (0-100%) pela regra argmax         (equivalente a calcular_acuracia_conjunto() da MLP)
    """
    # modo de avaliação: desliga comportamentos exclusivos do treino (ex.: Dropout/BatchNorm; não usados aqui,
    # mas a chamada mantém o código correto caso a arquitetura seja estendida)
    modelo.eval()

    soma_erros = 0.0
    acertos = 0
    total_amostras = 0

    # torch.no_grad(): o autograd NÃO registra o grafo computacional, pois não haverá Backward -> economiza memória
    with torch.no_grad():
        for x_lote, t_lote in loader:
            # x_lote: (B, C, H, W) | t_lote: (B, m) -> transferidos para o dispositivo onde estão os pesos da rede
            x_lote, t_lote = x_lote.to(dispositivo), t_lote.to(dispositivo)

            # Feedforward completo (Passos 3, 4 e 5): y_lote de dimensão (B, m)
            y_lote = modelo(x_lote)

            # O erro do lote é uma média; multiplicá-lo por B recupera a soma, para que a média final seja exata
            # mesmo quando o último lote é menor que os demais
            soma_erros += calculaErroQuadraticoLote(t_lote, y_lote).item() * x_lote.shape[0]

            # argmax em dim=1: índice do neurônio de saída de maior ativação (classe predita) vs. classe esperada
            acertos += (y_lote.argmax(dim=1) == t_lote.argmax(dim=1)).sum().item()
            total_amostras += x_lote.shape[0]

    return soma_erros / total_amostras, (acertos / total_amostras) * 100.0


# =================================================================================================================
# MOTOR DE TREINAMENTO: BACKPROPAGATION EM MINI-LOTES COM GRADIENTE DESCENDENTE + MOMENTO (Passos 1 a 9 - Fausett)
# =================================================================================================================
def treinar_rede(modelo, loader_treino, loader_val, taxa_aprendizagem, momento, epocas,
                 paciencia=5, delta_minimo=1e-4):
    """
    Executa o treinamento supervisionado da CNN completa (extrator convolucional + cabeçote denso) via
    Backpropagation, mantendo a mesma organização da função backpropagation() da MLP:
    - Passo 1: Laço de épocas de treinamento enquanto a condição de parada for falsa.
    - Passo 2: Laço sobre cada MINI-LOTE de pares (x : t) fornecido pelo DataLoader (na MLP: cada par individual).
    - Passos 3 a 5: Feedforward -> blocos Conv/ELU/Pool, Flatten, camada escondida e camada de saída (modelo(x)).
    - Passos 6 e 7: Retropropagação -> erro.backward() calcula, pela regra da cadeia, os gradientes locais (deltas)
                    de TODAS as camadas, da saída até o primeiro kernel convolucional (autograd do PyTorch).
    - Passo 8: Atualização dos pesos e bias -> otimizador.step() aplica o Gradiente Descendente com momento.
    - Passo 9: Teste da condição de parada -> limite de épocas ou Early Stopping no conjunto de validação.

    Retorna o histórico por época (erros e acurácias de treino/validação), o histórico de erro por iteração
    (mini-lote), o índice da melhor época e o número de épocas efetivamente executadas.
    """
    # ---- Otimizador: Gradiente Descendente Estocástico (SGD) com termo de momento ----
    # Para cada parâmetro w (kernel, bias, V ou W), a cada mini-lote o PyTorch executa:
    #   v(t+1) = mu * v(t) + dE/dw        (velocidade: acúmulo exponencial dos gradientes)
    #   w(t+1) = w(t) - alpha * v(t+1)
    # o que equivale exatamente à forma da Fausett: Delta w(t+1) = -alpha * dE/dw + mu * Delta w(t).
    # Como dE/dw = -delta * (entrada), o termo -alpha * dE/dw é o mesmo "+ alpha * delta * entrada" da MLP.
    otimizador = torch.optim.SGD(modelo.parameters(), lr=taxa_aprendizagem, momentum=momento)

    # Listas para armazenar o histórico por época (e por iteração/mini-lote)
    historico = {
        "erro_treino": [],
        "erro_val": [],
        "acuracia_treino": [],
        "acuracia_val": [],
        "erro_iteracoes": [],
    }

    # ---- Estado do Early Stopping (Parada Antecipada com Validação) ----
    melhor_erro_val     = float('inf')   # menor erro de validação observado até o momento
    contador_paciencia  = 0              # épocas consecutivas sem melhora acima de delta_minimo
    melhores_pesos      = None           # snapshot (cópia profunda) dos pesos da melhor época
    melhor_epoca        = 0              # índice (0-based) da época de menor erro na validação
    epocas_executadas   = 0

    # ------------------------- PASSO 1 (Fausett): Laço de Épocas -------------------------
    for epoca in range(epocas):
        # modo de treinamento (par de modelo.eval() usado na avaliação)
        modelo.train()
        inicio_epoca = time.perf_counter()
        epocas_executadas = epoca + 1

        soma_erros = 0.0
        acertos = 0
        total_amostras = 0

        # ------------------------- PASSO 2 (Fausett): Para cada mini-lote de pares (x : t) -------------------------
        # O DataLoader de treino reembaralha as amostras a cada época (shuffle=True)
        for x_lote, t_lote in loader_treino:
            # x_lote: (B, C, H, W) = (64, 1, 28, 28) | t_lote: (B, m) = (64, 10)
            x_lote, t_lote = x_lote.to(dispositivo), t_lote.to(dispositivo)

            # PASSOS 3, 4 e 5 (Fausett) - Feedforward completo:
            #   (B, 1, 28, 28) -> [Conv -> ELU -> Pool] x L -> Flatten (B, 1568) -> z (B, 60) -> y (B, m)
            # Durante o Forward o autograd registra o grafo computacional (cada operação e seus operandos),
            # necessário para aplicar a regra da cadeia no Backward
            y_lote = modelo(x_lote)

            # Erro quadrático médio do lote: E_lote = (1 / B) * sum_p 0.5 * sum_k (t_k - y_k)^2
            erro_lote = calculaErroQuadraticoLote(t_lote, y_lote)

            # Zera os gradientes do mini-lote anterior: o PyTorch ACUMULA (soma) gradientes em .grad a cada backward(),
            # então, sem este passo, os gradientes de lotes diferentes se misturariam
            otimizador.zero_grad()

            # PASSOS 6 e 7 (Fausett) - Retropropagação do Erro (calculada automaticamente pelo autograd):
            #   Saída     : delta_k = (t_k - y_k) * f'(y_in_k)                     -> gradiente de W e w_0
            #   Escondida : delta_j = (sum_k delta_k * w_jk) * f'(z_in_j)         -> gradiente de V e v_0
            #   Flatten   : o vetor de deltas (B, 1568) é remodelado de volta para (B, 32, 7, 7)
            #   MaxPool   : cada delta retorna apenas à posição que era o máximo da janela 2x2 (demais recebem 0)
            #   ELU       : delta multiplicado por f'(u) (1 se u > 0, senão f(u) + 1)
            #   Conv2d    : gradiente de cada peso do kernel = soma, em todas as posições e amostras, de delta * entrada
            # Resultado: o atributo .grad de cada parâmetro passa a conter dE_lote/dw
            erro_lote.backward()

            # PASSO 8 (Fausett) - Atualização de TODOS os pesos e bias (kernels, V, v_0, W, w_0) simultaneamente:
            #   w(novo) = w(antigo) + Delta w, com Delta w = -alpha * dE/dw + mu * Delta w(anterior)
            otimizador.step()

            # Acumula as métricas da época (o erro é média do lote; * B recupera a soma)
            tamanho_lote_atual = x_lote.shape[0]
            soma_erros += erro_lote.item() * tamanho_lote_atual
            acertos += (y_lote.argmax(dim=1) == t_lote.argmax(dim=1)).sum().item()
            total_amostras += tamanho_lote_atual

            # Erro cometido em cada iteração (mini-lote) do treinamento
            historico["erro_iteracoes"].append(erro_lote.item())

        # ---- Métricas de treino da época (acumuladas durante a própria época, com os pesos em evolução) ----
        erro_treino = soma_erros / total_amostras
        acuracia_treino = (acertos / total_amostras) * 100.0
        historico["erro_treino"].append(erro_treino)
        historico["acuracia_treino"].append(acuracia_treino)

        # ------------------------- PASSO 9 (Fausett): Condição de Parada e Early Stopping -------------------------
        erro_val, acuracia_val = avaliar_conjunto(modelo, loader_val)
        historico["erro_val"].append(erro_val)
        historico["acuracia_val"].append(acuracia_val)

        # Verifica se houve redução significativa (> delta_minimo) no erro de validação
        if erro_val < melhor_erro_val - delta_minimo:
            melhor_erro_val    = erro_val
            contador_paciencia = 0
            # state_dict() devolve REFERÊNCIAS aos tensores de pesos; deepcopy cria uma cópia independente
            # (equivalente a copiar_rede() da MLP), que não é alterada pelas atualizações seguintes
            melhores_pesos     = copy.deepcopy(modelo.state_dict())
            melhor_epoca       = epoca
        else:
            contador_paciencia += 1

        # Acompanhamento no console a cada época (as épocas da CNN são poucas e longas)
        tempo_epoca = time.perf_counter() - inicio_epoca
        print(f"Época {epoca+1:03d}/{epocas} - Erro Treino: {erro_treino:.6f} | "
              f"Acurácia Treino: {acuracia_treino:.2f}% | "
              f"Erro Validação: {erro_val:.6f} | "
              f"Acurácia Validação: {acuracia_val:.2f}% | "
              f"Paciência: {contador_paciencia}/{paciencia} | "
              f"Tempo: {tempo_epoca:.1f} s")

        # Critério de parada antecipada: paciência esgotada
        if contador_paciencia >= paciencia:
            print(f"\n[Early Stopping] Treinamento interrompido na época {epoca+1}.")
            print(f"[Early Stopping] Melhor época: {melhor_epoca+1} | "
                  f"Melhor erro de validação: {melhor_erro_val:.6f}")
            # load_state_dict sobrescreve os pesos atuais pelos da melhor época (equivalente a restaurar_rede() da MLP)
            modelo.load_state_dict(melhores_pesos)
            print("[Early Stopping] Pesos e bias restaurados para os da melhor época.")
            break

    # Caso o laço tenha atingido o limite de épocas sem disparar o break, mas uma época anterior
    # teve erro de validação menor, restaura mesmo assim os pesos da melhor época de validação
    if melhores_pesos is not None and contador_paciencia < paciencia:
        modelo.load_state_dict(melhores_pesos)
        print(f"\n[Early Stopping] Limite de {epocas} épocas atingido. "
              f"Pesos restaurados para a melhor época de validação ({melhor_epoca+1}, erro={melhor_erro_val:.6f}).")

    print(f"DEBUG: Treinamento concluído em {epocas_executadas} épocas (melhor época: {melhor_epoca+1})!")

    return historico, melhor_epoca, epocas_executadas


# =================================================================================================================
# EXPORTAÇÃO DE ARTEFATOS OBRIGATÓRIOS (HIPERPARÂMETROS, PESOS INICIAIS/FINAIS E HISTÓRICO DE ERROS)
# =================================================================================================================
def salvar_hiperparametros(caminho_arquivo, modelo, nome_tarefa, modo_entrada, canais_blocos,
                           taxa_aprend, mom, epocas_max, paciencia, delta_min,
                           qtd_treino, qtd_val, qtd_teste,
                           epocas_executadas=None, melhor_epoca=None, tempo_treino=None, tempo_teste=None):
    """
    Salva o arquivo contendo os hiperparâmetros finais da arquitetura da CNN (extrator convolucional + cabeçote MLP),
    os hiperparâmetros de inicialização e as configurações de treinamento/validação, mantendo o mesmo padrão
    estrutural do arquivo 'hiperparametros.txt' da MLP e incluindo a identificação completa do grupo.
    """
    total_parametros = conta_parametros(modelo)
    n_ocultos = modelo.camada_oculta.out_features
    n_saidas = modelo.camada_saida.out_features

    with open(caminho_arquivo, "w", encoding="utf-8") as arquivo:
        arquivo.write("--- HIPERPARÂMETROS DA ARQUITETURA, INICIALIZAÇÃO E TREINAMENTO DA REDE NEURAL (CNN) ---\n\n")
        arquivo.write(CABECALHO_GRUPO + "\n")

        arquivo.write("--- Identificação da Tarefa e Representação de Entrada ---\n")
        arquivo.write(f"Tarefa Experimental: {nome_tarefa}\n")
        arquivo.write(f"Representação dos Dados de Entrada: {modo_entrada}\n")
        if "HOG" in modo_entrada:
            arquivo.write(f"Parâmetros do Descritor HOG (scikit-image): orientacoes={hog_orientacoes}, "
                          f"pixels_por_celula={hog_pixels_por_celula}, celulas_por_bloco={hog_celulas_por_bloco}, norm='L2-Hys'\n")
        arquivo.write("\n")

        arquivo.write("--- Hiperparâmetros Finais da Arquitetura (Extrator Convolucional + Cabeçote MLP) ---\n")
        arquivo.write(f"Número de Blocos Convolucionais (Conv2d -> ELU -> MaxPool2d): {len(canais_blocos)}\n")
        for idx, (bloco, dim_saida) in enumerate(zip(modelo.blocos_convolucionais, modelo.dimensoes_por_bloco), start=1):
            conv = bloco[0]
            pool = bloco[2]
            params_conv = conv.weight.numel() + conv.bias.numel()
            arquivo.write(
                f"  Bloco {idx}: Conv2d(in_channels={conv.in_channels}, out_channels={conv.out_channels}, "
                f"kernel_size={conv.kernel_size}, stride={conv.stride}, padding={conv.padding}) -> ELU -> "
                f"MaxPool2d(kernel_size={pool.kernel_size}, stride={pool.stride}) | "
                f"Saída (C, H, W) = {dim_saida} | Parâmetros = {params_conv}\n"
            )
        arquivo.write(f"Dimensão Após Achatamento / Flatten (in_features = n): {modelo.in_features}\n")
        arquivo.write(f"Neurônios na Camada Escondida Densa (p): {n_ocultos} (Ativação: ELU)\n")
        arquivo.write(f"Neurônios na Camada de Saída Densa (m): {n_saidas} (Ativação: Sigmoid)\n")
        arquivo.write(f"Dimensão da Matriz de Pesos da Camada Escondida (V^T): ({n_ocultos}, {modelo.in_features}) + Bias v_0: ({n_ocultos},)\n")
        arquivo.write(f"Dimensão da Matriz de Pesos da Camada de Saída (W^T): ({n_saidas}, {n_ocultos}) + Bias w_0: ({n_saidas},)\n")
        arquivo.write(f"Total de Parâmetros Treináveis (Kernels + Pesos Densos + Bias): {total_parametros}\n\n")

        arquivo.write("--- Hiperparâmetros de Inicialização e Particionamento ---\n")
        arquivo.write(f"Semente Aleatória (Python / NumPy / PyTorch): {semente_aleatoria}\n")
        arquivo.write(f"Distribuição de Inicialização dos Pesos e Kernels: Uniforme Aleatória em [-{limite_inicializacao_pesos}, +{limite_inicializacao_pesos}]\n")
        arquivo.write(f"Distribuição de Inicialização dos Bias: Uniforme Aleatória em [-{limite_inicializacao_pesos}, +{limite_inicializacao_pesos}]\n")
        arquivo.write(f"Domínio dos Atributos de Entrada: Normalizado Bipolar em [-1.0, +1.0]\n")
        arquivo.write(f"Método de Particionamento: Divisão Oficial Fashion MNIST + {round(proporcao_validacao_padrao * 100)}% do Treino separado para Validação\n")
        arquivo.write(f"Amostras por Subconjunto: Treinamento = {qtd_treino} | Validação = {qtd_val} | Teste = {qtd_teste}\n\n")

        arquivo.write("--- Configurações de Aprendizado (Backpropagation / SGD em Mini-Lotes com Momento) ---\n")
        arquivo.write(f"Modo de Atualização de Pesos: Mini-Batch SGD (Tamanho do Lote B = {tamanho_lote})\n")
        arquivo.write("Função de Custo (Erro): Erro Quadrático Médio por Padrão E_p = 0.5 * sum_k (t_k - y_k)^2\n")
        arquivo.write(f"Taxa de Aprendizagem (Alpha): {taxa_aprend}\n")
        arquivo.write(f"Termo de Momento (Mu): {mom}\n")
        arquivo.write(f"Total de Épocas (Máximo): {epocas_max}\n")
        if epocas_executadas is not None and melhor_epoca is not None:
            arquivo.write(f"Épocas Executadas: {epocas_executadas} | Melhor Época (Validação): {melhor_epoca + 1}\n")
        arquivo.write("\n")

        arquivo.write("--- Configurações de Parada Antecipada (Early Stopping) ---\n")
        arquivo.write(f"Paciência (épocas consecutivas sem melhora na validação): {paciencia}\n")
        arquivo.write(f"Delta Mínimo (redução mínima no erro de validação): {delta_min}\n\n")

        # Hardware utilizado e tempo gasto, para documentar o custo computacional de cada experimento
        arquivo.write("--- Hardware Utilizado e Tempo de Execução ---\n")
        arquivo.write(f"Hardware: {DESCRICAO_HARDWARE}\n")
        arquivo.write(f"Dispositivo de Processamento do PyTorch: {dispositivo}\n")
        if tempo_treino is not None:
            arquivo.write(f"Tempo de Treinamento: {int(tempo_treino // 60)} min e {tempo_treino % 60:.2f} s\n")
        if tempo_teste is not None:
            arquivo.write(f"Tempo de Teste: {tempo_teste:.2f} s\n")

    print(f"DEBUG: Hiperparâmetros salvos em '{caminho_arquivo}'!")


def salvar_pesos(nome_arquivo, modelo):
    """
    Salva todos os parâmetros treináveis da CNN em arquivo de texto formatados com 6 casas decimais:
    1) Kernels e bias de cada camada convolucional Conv2d (organizados por bloco e por filtro de saída o);
    2) Matriz V^T e vetor de bias v_0 da camada escondida densa;
    3) Matriz W^T e vetor de bias w_0 da camada de saída densa.
    Replica estritamente a organização legível por camada/neurônio de salvar_pesos() da MLP.
    """
    with open(nome_arquivo, "w", encoding="utf-8") as arquivo:
        arquivo.write(CABECALHO_GRUPO + "\n")

        # 1. Camadas Convolucionais: tensores de dimensão (C_out, C_in, K, K) e bias (C_out,)
        for idx_bloco, bloco in enumerate(modelo.blocos_convolucionais, start=1):
            conv = bloco[0]
            pesos_conv = conv.weight.detach().cpu().numpy()
            bias_conv = conv.bias.detach().cpu().numpy()
            c_out, c_in, k_h, k_w = pesos_conv.shape

            arquivo.write(
                f"Bloco Convolucional {idx_bloco} - Conv2d "
                f"(filtros_out={c_out}, canais_in={c_in}, kernel={k_h}x{k_w}, pesos_por_filtro={c_in * k_h * k_w})\n"
            )
            for o in range(c_out):
                pesos_achatados = pesos_conv[o].reshape(-1)
                linha_pesos = " ".join(f"{w:.6f}" for w in pesos_achatados)
                arquivo.write(f"Filtro {o:02d} | Bias (b_{o}): {bias_conv[o]:.6f} | Pesos Kernel: {linha_pesos}\n")
            arquivo.write("\n")

        # 2. Camada Escondida Densa: matriz V^T (p x n) e vetor de bias v_0 (p,)
        pesos_hidden = modelo.camada_oculta.weight.detach().cpu().numpy()
        bias_hidden = modelo.camada_oculta.bias.detach().cpu().numpy()
        arquivo.write(
            f"Camada Oculta Densa (neuronios={pesos_hidden.shape[0]}, entradas_por_neuronio={pesos_hidden.shape[1]})\n"
        )
        for j in range(pesos_hidden.shape[0]):
            linha_pesos = " ".join(f"{w:.6f}" for w in pesos_hidden[j])
            arquivo.write(f"Neuronio {j:02d} | Bias (v_0,{j}): {bias_hidden[j]:.6f} | Pesos (v_i,{j}): {linha_pesos}\n")

        arquivo.write("\n")

        # 3. Camada de Saída Densa: matriz W^T (m x p) e vetor de bias w_0 (m,)
        pesos_saida = modelo.camada_saida.weight.detach().cpu().numpy()
        bias_saida = modelo.camada_saida.bias.detach().cpu().numpy()
        arquivo.write(
            f"Camada Saída Densa (neuronios={pesos_saida.shape[0]}, entradas_por_neuronio={pesos_saida.shape[1]})\n"
        )
        for k in range(pesos_saida.shape[0]):
            linha_pesos = " ".join(f"{w:.6f}" for w in pesos_saida[k])
            arquivo.write(f"Neuronio {k:02d} | Bias (w_0,{k}): {bias_saida[k]:.6f} | Pesos (w_j,{k}): {linha_pesos}\n")

    print(f"DEBUG: Pesos e bias salvos em '{nome_arquivo}'!")


def salvar_historico_erros(diretorio_saida, historico):
    """
    Exporta o erro cometido pela rede neural durante o treinamento em dois níveis de granularidade:
    1) 'cnn_erros_treinamento.txt': erro quadrático médio por época (treino e validação), espelhando a MLP;
    2) 'cnn_erros_iteracoes.txt'  : erro quadrático médio cometido em cada iteração (mini-lote) do treinamento.
    Ambos os arquivos incluem o cabeçalho com nome completo e número USP dos integrantes do grupo.
    """
    caminho_epocas = os.path.join(diretorio_saida, "cnn_erros_treinamento.txt")
    with open(caminho_epocas, "w", encoding="utf-8") as arq:
        arq.write(CABECALHO_GRUPO)
        arq.write("# Epoca\tErro_Medio_Treino\tErro_Medio_Validacao\tAcuracia_Treino(%)\tAcuracia_Validacao(%)\n")
        for ep in range(len(historico["erro_treino"])):
            arq.write(
                f"{ep + 1:03d}\t{historico['erro_treino'][ep]:.6f}\t{historico['erro_val'][ep]:.6f}\t"
                f"{historico['acuracia_treino'][ep]:.2f}\t{historico['acuracia_val'][ep]:.2f}\n"
            )
    print(f"DEBUG: Histórico de erros por época salvo em '{caminho_epocas}'!")

    caminho_iteracoes = os.path.join(diretorio_saida, "cnn_erros_iteracoes.txt")
    with open(caminho_iteracoes, "w", encoding="utf-8") as arq:
        arq.write(CABECALHO_GRUPO)
        arq.write("# Iteracao_MiniLote\tErro_Quadratico_Medio_Lote\n")
        for idx_it, erro_it in enumerate(historico["erro_iteracoes"], start=1):
            arq.write(f"{idx_it:06d}\t{erro_it:.6f}\n")
    print(f"DEBUG: Histórico de erros por iteração (mini-lote) salvo em '{caminho_iteracoes}'!")


# =================================================================================================================
# VISUALIZAÇÃO GRÁFICA (CURVAS DE ERRO, ACURÁCIA E MATRIZ DE CONFUSÃO)
# =================================================================================================================
RODAPE_GRAFICO = (
    "EACH-USP | ACH2016 - Tae Jin Chun (15675241) | Yago B. Costa (15526071) | "
    "Lucas P. Agifu (15639581) | Rafael V. Nunes (10751960) | Pedro N. Martins (14603311)"
)


def plotar_grafico_erro(diretorio_saida, historico, epoca_parada=None, sufixo_titulo=""):
    """
    Plota e salva as curvas de treinamento e validação da CNN replicando o padrão estético da MLP:
    - Gráfico 1: Decaimento do Erro Quadrático Médio por Época (Treino vs. Validação + linha da melhor época);
    - Gráfico 2: Evolução da Acurácia (%) por Época (Treino vs. Validação + linha da melhor época);
    - Gráfico 3: Decaimento do Erro Quadrático por Iteração (mini-lote).
    """
    complemento = f" ({sufixo_titulo})" if sufixo_titulo else ""
    eixo_epocas = list(range(1, len(historico["erro_treino"]) + 1))

    # ---- Gráfico 1: Decaimento do Erro Quadrático Médio por Época ----
    plt.figure(figsize=(10, 6))
    plt.plot(eixo_epocas, historico["erro_treino"], color='blue', linewidth=2, marker='o', markersize=4,
             label='Erro Médio de Treino')
    if historico["erro_val"]:
        plt.plot(eixo_epocas, historico["erro_val"], color='orange', linewidth=2, linestyle='--', marker='s',
                 markersize=4, label='Erro Médio de Validação')
    if epoca_parada is not None:
        plt.axvline(x=epoca_parada + 1, color='red', linestyle=':', linewidth=1.8,
                    label=f'Melhor Época / Early Stopping (época {epoca_parada + 1})')

    plt.title(f'Decaimento do Erro Quadrático Médio ao Longo das Épocas{complemento}')
    plt.xlabel('Épocas')
    plt.ylabel('Erro Quadrático Médio por Padrão')
    plt.legend()
    plt.grid(True)
    plt.figtext(0.5, -0.02, RODAPE_GRAFICO, ha='center', fontsize=8, color='dimgray')

    caminho_erro = os.path.join(diretorio_saida, 'cnn_grafico_decaimento_erro.png')
    plt.savefig(caminho_erro, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"DEBUG: Gráfico de Erros ao longo das Épocas salvo em '{caminho_erro}'!")

    # ---- Gráfico 2: Evolução da Acurácia por Época ----
    if historico["acuracia_treino"]:
        plt.figure(figsize=(10, 6))
        plt.plot(eixo_epocas, historico["acuracia_treino"], color='blue', linewidth=2, marker='o', markersize=4,
                 label='Acurácia de Treino')
        if historico["acuracia_val"]:
            plt.plot(eixo_epocas, historico["acuracia_val"], color='orange', linewidth=2, linestyle='--', marker='s',
                     markersize=4, label='Acurácia de Validação')
        if epoca_parada is not None:
            plt.axvline(x=epoca_parada + 1, color='red', linestyle=':', linewidth=1.8,
                        label=f'Melhor Época / Early Stopping (época {epoca_parada + 1})')

        plt.title(f'Acurácia ao Longo das Épocas{complemento}')
        plt.xlabel('Épocas')
        plt.ylabel('Acurácia (%)')
        plt.ylim(0, 105)
        plt.legend()
        plt.grid(True)
        plt.figtext(0.5, -0.02, RODAPE_GRAFICO, ha='center', fontsize=8, color='dimgray')

        caminho_acuracia = os.path.join(diretorio_saida, 'cnn_grafico_acuracia.png')
        plt.savefig(caminho_acuracia, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"DEBUG: Gráfico de Acurácia ao longo das Épocas salvo em '{caminho_acuracia}'!")

    # ---- Gráfico 3: Decaimento do Erro por Iteração (Mini-Lote) ----
    if historico["erro_iteracoes"]:
        plt.figure(figsize=(10, 5))
        plt.plot(historico["erro_iteracoes"], color='steelblue', linewidth=0.8, alpha=0.85,
                 label='Erro Quadrático do Mini-Lote')
        plt.title(f'Decaimento do Erro por Iteração de Mini-Lote{complemento}')
        plt.xlabel('Iterações (Mini-Lotes)')
        plt.ylabel('Erro Quadrático Médio no Lote')
        plt.legend()
        plt.grid(True)
        plt.figtext(0.5, -0.03, RODAPE_GRAFICO, ha='center', fontsize=8, color='dimgray')

        caminho_iter = os.path.join(diretorio_saida, 'cnn_grafico_erro_iteracoes.png')
        plt.savefig(caminho_iter, dpi=300, bbox_inches='tight')
        plt.close()


def plotar_matriz_confusao(diretorio_saida, lista_esperados, lista_previstos, categorias,
                           nome_arquivo='cnn_matriz_confusao_teste.png', sufixo_titulo=""):
    """
    Constrói e salva a Matriz de Confusão do conjunto de teste utilizando pandas.crosstab e seaborn.heatmap,
    cruzando as classes reais ('Esperado') nas linhas com as classes preditas pela CNN ('Previsto') nas colunas,
    seguindo exatamente o mesmo padrão visual da função plotar_matriz_confusao() da MLP.
    """
    serie_esperado = pd.Categorical(lista_esperados, categories=categorias, ordered=True)
    serie_previsto = pd.Categorical(lista_previstos, categories=categorias, ordered=True)

    matriz = pd.crosstab(
        pd.Series(serie_esperado, name='Esperado'),
        pd.Series(serie_previsto, name='Previsto'),
        dropna=False
    )

    largura_fig = 12 if len(categorias) > 2 else 7
    altura_fig = 10 if len(categorias) > 2 else 6
    plt.figure(figsize=(largura_fig, altura_fig))
    sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues', cbar=False)

    complemento = f" ({sufixo_titulo})" if sufixo_titulo else ""
    plt.title(f'Matriz de Confusão dos Resultados do Teste{complemento}')
    plt.xticks(rotation=35, ha='right')
    plt.yticks(rotation=0)
    y_rodape = -0.03 if len(categorias) > 2 else -0.09
    plt.figtext(0.5, y_rodape, RODAPE_GRAFICO, ha='center', fontsize=8, color='dimgray')

    caminho_arquivo = os.path.join(diretorio_saida, nome_arquivo)
    plt.savefig(caminho_arquivo, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"DEBUG: Matriz de Confusão dos Resultados do Teste salva em '{caminho_arquivo}'!")


# =================================================================================================================
# AVALIAÇÃO FINAL NO CONJUNTO DE TESTE E EXPORTAÇÃO DAS SAÍDAS
# =================================================================================================================
def testar_rede(modelo, loader_teste, mapeamento_classes, diretorio_saida, sufixo_titulo="",
                exibir_amostras_console=20):
    """
    Executa apenas a etapa de Feedforward sobre o conjunto de teste (dados nunca vistos no treino nem na validação),
    discretiza o vetor de saída y = [y_1, ..., y_m] pelo critério argmax (neurônio de maior ativação), calcula o
    erro quadrático médio e a acurácia final, grava TODAS as amostras em 'cnn_saidas_teste.txt' e gera a Matriz de Confusão.
    """
    modelo.eval()

    lista_esperados = []
    lista_previstos = []
    linhas_arquivo_saida = []

    acertos_teste = 0
    soma_erros_teste = 0.0
    indice_global = 0

    print("-" * 85)
    print("Resultados do Conjunto de Teste (amostragem inicial no console; total gravado em arquivo):")
    print("Amostra   | Classe Esperada  | Classe Predita   | Confiança")
    print("-" * 85)

    with torch.no_grad():
        for x_lote, t_lote in loader_teste:
            x_lote = x_lote.to(dispositivo)
            t_lote = t_lote.to(dispositivo)

            # ------------------------- Feedforward Completo (CNN + Cabeçote MLP) -------------------------
            y_lote = modelo(x_lote)
            soma_erros_teste += calculaErroQuadraticoLote(t_lote, y_lote).item() * x_lote.shape[0]

            # Transfere o lote de predições e alvos para a CPU para formatação textual e estatísticas
            y_np = y_lote.cpu().numpy()
            t_np = t_lote.cpu().numpy()

            for b in range(y_np.shape[0]):
                indice_global += 1
                y_previsto = y_np[b]
                t_real = t_np[b]

                # ------------------------- Discretização (argmax) e Avaliação da Amostra -------------------------
                idx_esperado = int(np.argmax(t_real))
                idx_previsto = int(np.argmax(y_previsto))

                classe_esperada = mapeamento_classes[idx_esperado]
                classe_prevista = mapeamento_classes[idx_previsto]
                confianca = float(np.max(y_previsto))

                lista_esperados.append(classe_esperada)
                lista_previstos.append(classe_prevista)

                if idx_previsto == idx_esperado:
                    acertos_teste += 1

                if indice_global <= exibir_amostras_console:
                    print(f"Teste {indice_global:03d} | Esperada: {classe_esperada:<14} | "
                          f"Predita: {classe_prevista:<14} | Confiança: {confianca:.4f}")

                # Formata o vetor de saídas contínuas y = [y_1, ..., y_m] para registro integral no arquivo
                vetor_y_formatado = "[" + ", ".join(f"{val:.4f}" for val in y_previsto) + "]"
                linhas_arquivo_saida.append(
                    f"Amostra {indice_global:05d}: Esperada={classe_esperada}, Predita={classe_prevista}, "
                    f"Confianca={confianca:.4f}, Saidas_Rede={vetor_y_formatado}\n"
                )

    if indice_global > exibir_amostras_console:
        print(f"... ({indice_global - exibir_amostras_console} amostras adicionais gravadas integralmente em 'cnn_saidas_teste.txt') ...")

    # ------------------------- Cálculo da Acurácia, Taxa de Erro e Erro Médio no Teste -------------------------
    erro_medio_teste = soma_erros_teste / indice_global
    acuracia_teste = (acertos_teste / indice_global) * 100.0
    taxa_erro_teste = 100.0 - acuracia_teste

    print("-" * 85)
    print(f"Acurácia no Conjunto de Teste: {acertos_teste}/{indice_global} amostras corretas "
          f"({acuracia_teste:.2f}% | Taxa de Erro: {taxa_erro_teste:.2f}% | Erro Médio: {erro_medio_teste:.6f})")

    # ------------------------- Exportação do Arquivo Obrigatório de Saídas de Teste -------------------------
    caminho_saidas = os.path.join(diretorio_saida, "cnn_saidas_teste.txt")
    with open(caminho_saidas, "w", encoding="utf-8") as arquivo_teste:
        arquivo_teste.write(CABECALHO_GRUPO + "\n")
        arquivo_teste.writelines(linhas_arquivo_saida)
        arquivo_teste.write(
            f"\nAcurácia Final: {acertos_teste}/{indice_global} ({acuracia_teste:.2f}%) | "
            f"Taxa de Erro: {taxa_erro_teste:.2f}% | Erro Quadrático Médio: {erro_medio_teste:.6f}\n"
        )

    print(f"DEBUG: Resultados completos do teste salvos em '{caminho_saidas}'!")

    # Gera e salva a Matriz de Confusão do conjunto de teste
    plotar_matriz_confusao(diretorio_saida, lista_esperados, lista_previstos, mapeamento_classes,
                           sufixo_titulo=sufixo_titulo)

    return erro_medio_teste, acuracia_teste


# =================================================================================================================
# VARIAÇÕES AUTORAIS DO CONJUNTO DE TESTE (AVALIAÇÃO DE ROBUSTEZ E INVARIÂNCIA - ITEM DA CHECKLIST)
# =================================================================================================================
def gerar_variacoes_autorais_teste(X_teste):
    """
    Constrói três variações autorais controladas sobre o conjunto de teste X_teste (N, 1, 28, 28) para avaliar a
    capacidade de generalização e invariância espacial da CNN já treinada (sem re-treinamento):
    1) Ruído Gaussiano Aditivo (sigma = 0.25): simula degradação de sensor/iluminação, truncado ao domínio [-1, +1];
    2) Translação Espacial (+2 pixels à direita e +2 pixels para baixo, preenchido com fundo -1.0): avalia na prática
       a invariância local a pequenos deslocamentos proporcionada pelos filtros compartilhados e pelo MaxPool2d;
    3) Oclusão Parcial Central 6x6 (Cutout): apaga uma janela 6x6 no centro da peça (valor de fundo -1.0), testando
       se a CNN classifica corretamente a partir das características locais periféricas (golas, mangas, solados).
    """
    gerador = torch.Generator().manual_seed(semente_aleatoria)

    # 1. Ruído Gaussiano Aditivo: x_ruido = clip(x + N(0, 0.25^2), -1, +1)
    ruido = torch.randn(X_teste.shape, generator=gerador, dtype=X_teste.dtype) * 0.25
    X_ruido = torch.clamp(X_teste + ruido, -1.0, 1.0)

    # 2. Translação Espacial (+2 pixels na vertical e +2 pixels na horizontal, fundo = -1.0)
    deslocamento = 2
    X_transladado = torch.full_like(X_teste, -1.0)
    X_transladado[:, :, deslocamento:, deslocamento:] = X_teste[:, :, :-deslocamento, :-deslocamento]

    # 3. Oclusão Parcial Central (janela 6x6 nas coordenadas 11..16 zerada para o fundo -1.0)
    X_oclusao = X_teste.clone()
    X_oclusao[:, :, 11:17, 11:17] = -1.0

    return {
        "Original (Sem Perturbação)": X_teste,
        "Ruído Gaussiano (sigma=0.25)": X_ruido,
        "Translação Espacial (+2px, +2px)": X_transladado,
        "Oclusão Central 6x6 (Cutout)": X_oclusao,
    }


def avaliar_variacoes_autorais(modelo, X_teste, Y_teste, categorias, diretorio_saida, sufixo_titulo=""):
    """
    Avalia a CNN treinada sobre o conjunto de teste original e sobre as três variações autorais, exportando um
    relatório comparativo ('cnn_variacoes_autorais_teste.txt') e uma prancha visual ('cnn_amostras_variacoes_autorais.png')
    que ilustra o efeito de cada transformação e a classe predita pela rede.
    """
    variacoes = gerar_variacoes_autorais_teste(X_teste)
    resultados = []

    print("\n" + "-" * 85)
    print("Avaliação de Robustez em Variações Autorais do Conjunto de Teste:")
    print(f"{'Cenário de Teste':<36} | {'Erro Médio':<12} | {'Acurácia (%)':<14} | {'Taxa de Erro (%)'}")
    print("-" * 85)

    for nome_var, X_var in variacoes.items():
        loader_var = DataLoader(TensorDataset(X_var, Y_teste), batch_size=tamanho_lote, shuffle=False)
        erro_var, acuracia_var = avaliar_conjunto(modelo, loader_var)
        taxa_erro_var = 100.0 - acuracia_var
        resultados.append((nome_var, erro_var, acuracia_var, taxa_erro_var))
        print(f"{nome_var:<36} | {erro_var:<12.6f} | {acuracia_var:<14.2f} | {taxa_erro_var:.2f}")

    # Salva relatório textual das variações autorais com identificação do grupo
    caminho_relatorio = os.path.join(diretorio_saida, "cnn_variacoes_autorais_teste.txt")
    with open(caminho_relatorio, "w", encoding="utf-8") as arq:
        arq.write("--- AVALIAÇÃO EM VARIAÇÕES AUTORAIS DO CONJUNTO DE TESTE (CNN) ---\n\n")
        arq.write(CABECALHO_GRUPO + "\n")
        arq.write(f"{'Cenário de Teste':<36}\t{'Erro_Medio':<12}\t{'Acuracia(%)':<12}\t{'Taxa_Erro(%)'}\n")
        for nome_var, erro_var, acuracia_var, taxa_erro_var in resultados:
            arq.write(f"{nome_var:<36}\t{erro_var:<12.6f}\t{acuracia_var:<12.2f}\t{taxa_erro_var:.2f}\n")
    print(f"DEBUG: Relatório das variações autorais salvo em '{caminho_relatorio}'!")

    # Salva prancha visual (4 amostras x 4 versões) mostrando a imagem e a predição da CNN
    modelo.eval()
    nomes_colunas = list(variacoes.keys())
    qtd_exemplos = 4
    fig, eixos = plt.subplots(qtd_exemplos, len(nomes_colunas), figsize=(13, 10))

    with torch.no_grad():
        for lin in range(qtd_exemplos):
            classe_real = categorias[int(Y_teste[lin].argmax().item())]
            for col, nome_var in enumerate(nomes_colunas):
                amostra = variacoes[nome_var][lin:lin + 1].to(dispositivo)
                saida = modelo(amostra)
                classe_pred = categorias[int(saida.argmax(dim=1).item())]
                img_2d = ((amostra.cpu().squeeze().numpy() + 1.0) / 2.0)

                eixo = eixos[lin, col]
                eixo.imshow(img_2d, cmap='gray', vmin=0.0, vmax=1.0)
                cor_titulo = 'darkgreen' if classe_pred == classe_real else 'crimson'
                if lin == 0:
                    eixo.set_title(f"{nome_var}\nReal: {classe_real} | Pred: {classe_pred}", fontsize=8.5, color=cor_titulo)
                else:
                    eixo.set_title(f"Real: {classe_real} | Pred: {classe_pred}", fontsize=8.5, color=cor_titulo)
                eixo.axis('off')

    complemento = f" ({sufixo_titulo})" if sufixo_titulo else ""
    fig.suptitle(f"Exemplos das Variações Autorais do Conjunto de Teste e Predições da CNN{complemento}", fontsize=12)
    plt.figtext(0.5, 0.01, RODAPE_GRAFICO, ha='center', fontsize=8, color='dimgray')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    caminho_prancha = os.path.join(diretorio_saida, "cnn_amostras_variacoes_autorais.png")
    plt.savefig(caminho_prancha, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"DEBUG: Ilustração das variações autorais salva em '{caminho_prancha}'!")

    return resultados


# =================================================================================================================
# ORQUESTRAÇÃO DOS CENÁRIOS EXPERIMENTAIS E INTERFACE DE CONSOLE (FUNÇÃO PRINCIPAL)
# =================================================================================================================
def executar_experimento(nome_pasta, nome_tarefa, X_treino_total, Y_treino_total, X_teste, Y_teste,
                         categorias, canais_blocos, modo_entrada, diretorio_raiz_resultados,
                         epocas=epocas_treino, avaliar_robustez=False):
    """
    Executa de ponta a ponta um experimento completo da CNN (particionamento da validação, instanciação da rede,
    exportação dos pesos iniciais e hiperparâmetros, treinamento com Early Stopping, exportação dos pesos finais,
    erros, gráficos, avaliação no conjunto de teste e, opcionalmente, avaliação nas variações autorais).
    """
    fixa_semente(semente_aleatoria)
    diretorio_saida = os.path.join(diretorio_raiz_resultados, nome_pasta)
    os.makedirs(diretorio_saida, exist_ok=True)

    print("\n" + "=" * 95)
    print(f"EXPERIMENTO: {nome_tarefa}")
    print(f"Pasta de artefatos: '{diretorio_saida}'")
    print("=" * 95)

    # 1. Separação de 10% do treino para Validação (Early Stopping), preservando o teste oficial intacto
    X_treino, Y_treino, X_val, Y_val = separar_validacao(
        X_treino_total, Y_treino_total, proporcao_validacao=proporcao_validacao_padrao
    )
    verifica_formato_tensores(X_treino, Y_treino, "Treino")
    verifica_formato_tensores(X_val, Y_val, "Validação")
    verifica_formato_tensores(X_teste, Y_teste, "Teste")

    # 2. Empacotamento em DataLoaders (mini-lotes B = 64)
    loader_treino, loader_val, loader_teste = cria_dataloaders(
        X_treino, Y_treino, X_val, Y_val, X_teste, Y_teste, tamanho_lote
    )

    # 3. Instanciação da CNN acoplada ao cabeçote MLP e inspeção das dimensões dos tensores no Forward
    _, c_in, h_in, w_in = X_treino.shape
    m_saidas = Y_treino.shape[1]
    modelo = RedeNeuralCNN(
        c_in, h_in, w_in, canais_blocos, neuronios_ocultos, m_saidas,
        tamanho_kernel, passo_convolucao, preenchimento, tamanho_pooling
    ).to(dispositivo)

    print(f"\n--> Dispositivo de execução: {dispositivo}")
    print(f"--> Blocos Convolucionais (out_channels): {canais_blocos}")
    print(f"--> Acoplamento Flatten -> Cabeçote MLP: [{modelo.in_features}, {neuronios_ocultos}, {m_saidas}]")
    print(f"--> Total de Parâmetros Treináveis: {conta_parametros(modelo)}")
    print("--> Rastreamento das dimensões em um mini-lote no Feedforward:")
    x_exemplo, _ = next(iter(loader_treino))
    with torch.no_grad():
        modelo(x_exemplo.to(dispositivo), exibir_dimensoes=True)
    print("-" * 85)

    # 4. Exportação dos pesos iniciais (antes do treinamento)
    caminho_pesos_iniciais = os.path.join(diretorio_saida, "cnn_pesos_iniciais.txt")
    salvar_pesos(caminho_pesos_iniciais, modelo)

    # 5. Treinamento via Backpropagation em mini-lotes + Early Stopping
    inicio_treino = time.perf_counter()
    print("\nIniciando o Treinamento da Rede Neural Convolucional (CNN)...\n")
    historico, melhor_epoca, epocas_executadas = treinar_rede(
        modelo, loader_treino, loader_val, taxa_aprendizagem, momento, epocas,
        paciencia=paciencia_early_stopping, delta_minimo=delta_minimo_early_stopping
    )
    tempo_total_treino = time.perf_counter() - inicio_treino
    min_tr, seg_tr = int(tempo_total_treino // 60), tempo_total_treino % 60
    print(f"Tempo gasto no treinamento: {min_tr} min e {seg_tr:.2f} s")
    print("-" * 85)

    # 6. Exportação dos hiperparâmetros finais, pesos finais, histórico de erros e gráficos
    caminho_hiperparametros = os.path.join(diretorio_saida, "cnn_hiperparametros.txt")
    salvar_hiperparametros(
        caminho_hiperparametros, modelo, nome_tarefa, modo_entrada, canais_blocos,
        taxa_aprendizagem, momento, epocas, paciencia_early_stopping, delta_minimo_early_stopping,
        qtd_treino=X_treino.shape[0], qtd_val=X_val.shape[0], qtd_teste=X_teste.shape[0],
        epocas_executadas=epocas_executadas, melhor_epoca=melhor_epoca, tempo_treino=tempo_total_treino
    )

    caminho_pesos_finais = os.path.join(diretorio_saida, "cnn_pesos_finais.txt")
    salvar_pesos(caminho_pesos_finais, modelo)

    salvar_historico_erros(diretorio_saida, historico)
    plotar_grafico_erro(diretorio_saida, historico, epoca_parada=melhor_epoca, sufixo_titulo=nome_tarefa)

    # 7. Avaliação no Conjunto de Teste Oficial
    inicio_teste = time.perf_counter()
    erro_teste, acuracia_teste = testar_rede(
        modelo, loader_teste, categorias, diretorio_saida, sufixo_titulo=nome_tarefa
    )
    tempo_teste = time.perf_counter() - inicio_teste
    print(f"Tempo gasto no teste: {tempo_teste:.2f} s")

    # 8. Avaliação adicional em Variações Autorais do Conjunto de Teste (quando aplicável a imagens brutas)
    if avaliar_robustez:
        avaliar_variacoes_autorais(modelo, X_teste, Y_teste, categorias, diretorio_saida, sufixo_titulo=nome_tarefa)

    return {
        "tarefa": nome_tarefa,
        "canais_blocos": canais_blocos,
        "in_features": modelo.in_features,
        "parametros": conta_parametros(modelo),
        "epocas_executadas": epocas_executadas,
        "melhor_epoca": melhor_epoca + 1,
        "erro_teste": erro_teste,
        "acuracia_teste": acuracia_teste,
        "historico": historico,
        "tempo_treino": tempo_total_treino,
    }


def executar_variacao_camadas(X_treino_total, Y_treino_total, X_teste, Y_teste, categorias,
                              diretorio_raiz_resultados, epocas=epocas_treino):
    """
    Atende ao quesito obrigatório da Checklist 'Variação com o número de camadas de convolução e de pooling':
    treina e avalia três arquiteturas com profundidades crescentes no extrator convolucional:
    - 1 Bloco  ([16])         : (1, 28, 28) -> (16, 14, 14) -> Flatten (in_features = 3136)
    - 2 Blocos ([16, 32])     : (1, 28, 28) -> (32, 7, 7)   -> Flatten (in_features = 1568)
    - 3 Blocos ([16, 32, 64]) : (1, 28, 28) -> (64, 3, 3)   -> Flatten (in_features = 576)
    Exporta os artefatos individuais de cada arquitetura, um resumo comparativo textual e um gráfico conjunto.
    """
    configuracoes = [
        ("variacao_1_bloco", "1 Bloco Conv+Pool [16]", [16]),
        ("variacao_2_blocos", "2 Blocos Conv+Pool [16, 32]", [16, 32]),
        ("variacao_3_blocos", "3 Blocos Conv+Pool [16, 32, 64]", [16, 32, 64]),
    ]

    resumos = []
    for pasta, descricao, blocos in configuracoes:
        res = executar_experimento(
            nome_pasta=pasta,
            nome_tarefa=f"Multiclasse - {descricao}",
            X_treino_total=X_treino_total,
            Y_treino_total=Y_treino_total,
            X_teste=X_teste,
            Y_teste=Y_teste,
            categorias=categorias,
            canais_blocos=blocos,
            modo_entrada="Pixels Brutos (1, 28, 28) em [-1, +1]",
            diretorio_raiz_resultados=diretorio_raiz_resultados,
            epocas=epocas,
            avaliar_robustez=False,
        )
        resumos.append(res)

    # Salva tabela comparativa consolidada
    caminho_resumo = os.path.join(diretorio_raiz_resultados, "cnn_comparacao_numero_camadas.txt")
    with open(caminho_resumo, "w", encoding="utf-8") as arq:
        arq.write("--- COMPARAÇÃO DO NÚMERO DE CAMADAS DE CONVOLUÇÃO E DE POOLING (FASHION MNIST) ---\n\n")
        arq.write(CABECALHO_GRUPO + "\n")
        arq.write(f"{'Arquitetura':<38}\t{'in_features':<12}\t{'Parametros':<12}\t"
                  f"{'Melhor_Epoca':<14}\t{'Erro_Teste':<12}\t{'Acuracia_Teste(%)':<18}\t{'Tempo_Treino(s)'}\n")
        for r in resumos:
            arq.write(f"{r['tarefa']:<38}\t{r['in_features']:<12}\t{r['parametros']:<12}\t"
                      f"{r['melhor_epoca']:<14}\t{r['erro_teste']:<12.6f}\t{r['acuracia_teste']:<18.2f}\t"
                      f"{r['tempo_treino']:.1f}\n")
        arq.write(f"\nHardware: {DESCRICAO_HARDWARE}\n")
    print(f"\nDEBUG: Resumo comparativo de camadas salvo em '{caminho_resumo}'!")

    # Plota comparação direta das curvas de validação (Erro e Acurácia) das 3 profundidades
    fig, (ax_erro, ax_acc) = plt.subplots(1, 2, figsize=(14, 5.5))
    cores = ['royalblue', 'darkorange', 'seagreen']
    for r, cor in zip(resumos, cores):
        ep_x = list(range(1, len(r["historico"]["erro_val"]) + 1))
        rotulo = f"{len(r['canais_blocos'])} bloco(s) {r['canais_blocos']} (Teste: {r['acuracia_teste']:.2f}%)"
        ax_erro.plot(ep_x, r["historico"]["erro_val"], marker='o', linewidth=2, color=cor, label=rotulo)
        ax_acc.plot(ep_x, r["historico"]["acuracia_val"], marker='o', linewidth=2, color=cor, label=rotulo)

    ax_erro.set_title("Erro de Validação por Número de Blocos Conv+Pool")
    ax_erro.set_xlabel("Épocas")
    ax_erro.set_ylabel("Erro Quadrático Médio")
    ax_erro.grid(True)
    ax_erro.legend(fontsize=8.5)

    ax_acc.set_title("Acurácia de Validação por Número de Blocos Conv+Pool")
    ax_acc.set_xlabel("Épocas")
    ax_acc.set_ylabel("Acurácia (%)")
    ax_acc.set_ylim(70, 100)
    ax_acc.grid(True)
    ax_acc.legend(fontsize=8.5)

    plt.figtext(0.5, -0.02, RODAPE_GRAFICO, ha='center', fontsize=8, color='dimgray')
    plt.tight_layout()
    caminho_graf_comp = os.path.join(diretorio_raiz_resultados, "cnn_comparacao_numero_camadas.png")
    plt.savefig(caminho_graf_comp, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"DEBUG: Gráfico comparativo de camadas salvo em '{caminho_graf_comp}'!")

    return resumos


def main():
    """
    Ponto de entrada: carrega o Fashion MNIST, permite escolher o experimento (menu interativo ou argumento
    de linha de comando '1'..'5') e executa os cenários da Checklist, salvando os artefatos em 'resultados_cnn/'.
    """
    print("Rede Neural Convolucional (CNN) - Reconhecimento de Vestuário (Fashion MNIST)\n")
    diretorio_do_script = os.path.dirname(os.path.abspath(__file__))
    diretorio_dados = os.path.join(diretorio_do_script, 'files-sarajane', 'FASHION MNIST')
    diretorio_resultados = os.path.join(diretorio_do_script, 'resultados_cnn')
    os.makedirs(diretorio_resultados, exist_ok=True)

    fixa_semente(semente_aleatoria)

    # 1. Carregamento da base oficial Fashion MNIST (60.000 treino + 10.000 teste, 10 classes)
    X_treino, Y_treino, X_teste, Y_teste, categorias = carrega_dataset(diretorio_dados)

    # 2. Seleção do modo de execução (interativo via console ou direto via argumento de linha de comando)
    opcoes_menu = {
        "1": "Tarefa Multiclasse (10 classes, Pixels Brutos, 2 blocos [16, 32]) + Variações Autorais de Teste",
        "2": f"Tarefa Binária ({categorias[classes_binarias[0]]} vs {categorias[classes_binarias[1]]}, Pixels Brutos) + Variações Autorais",
        "3": "Exploração da CNN: Variação do nº de camadas de Convolução e Pooling (1, 2 e 3 blocos)",
        "4": "Extrator de Características HOG (scikit-image) + CNN (10 classes, 1 bloco [16])",
        "5": "Executar TODOS os experimentos da Checklist em sequência (1 + 2 + 3 + 4)",
    }

    print("\nEscolha o experimento da CNN que deseja executar:")
    for chave, descricao in opcoes_menu.items():
        print(f"  {chave}: {descricao}")

    if len(sys.argv) > 1 and sys.argv[1] in opcoes_menu:
        escolha = sys.argv[1]
        print(f"\nDEBUG: Opção '{escolha}' selecionada via argumento de linha de comando.")
    else:
        escolha = input("\nDigite o número correspondente da sua escolha: ").strip()
        while escolha not in opcoes_menu:
            print("Opção inválida. Digite um número entre 1 e 5.")
            escolha = input("Digite o número correspondente: ").strip()

    # Opção 1: Multiclasse padrão + Variações Autorais
    if escolha in ("1", "5"):
        executar_experimento(
            nome_pasta="multiclasse_padrao",
            nome_tarefa="Classificação Multiclasse (10 classes - Fashion MNIST)",
            X_treino_total=X_treino,
            Y_treino_total=Y_treino,
            X_teste=X_teste,
            Y_teste=Y_teste,
            categorias=categorias,
            canais_blocos=canais_por_bloco,
            modo_entrada="Pixels Brutos (1, 28, 28) em [-1, +1]",
            diretorio_raiz_resultados=diretorio_resultados,
            epocas=epocas_treino,
            avaliar_robustez=True,
        )

    # Opção 2: Classificação Binária + Variações Autorais
    if escolha in ("2", "5"):
        X_tr_bin, Y_tr_bin, categorias_bin = filtra_classes_binarias(X_treino, Y_treino, categorias, classes_binarias)
        X_te_bin, Y_te_bin, _ = filtra_classes_binarias(X_teste, Y_teste, categorias, classes_binarias)
        executar_experimento(
            nome_pasta="binaria_tshirt_vs_shirt",
            nome_tarefa=f"Classificação Binária ({categorias_bin[0]} vs {categorias_bin[1]})",
            X_treino_total=X_tr_bin,
            Y_treino_total=Y_tr_bin,
            X_teste=X_te_bin,
            Y_teste=Y_te_bin,
            categorias=categorias_bin,
            canais_blocos=canais_por_bloco,
            modo_entrada="Pixels Brutos (1, 28, 28) em [-1, +1]",
            diretorio_raiz_resultados=diretorio_resultados,
            epocas=epocas_treino,
            avaliar_robustez=True,
        )

    # Opção 3: Variação do número de camadas de Convolução e Pooling (1, 2 e 3 blocos)
    if escolha in ("3", "5"):
        executar_variacao_camadas(
            X_treino_total=X_treino,
            Y_treino_total=Y_treino,
            X_teste=X_teste,
            Y_teste=Y_teste,
            categorias=categorias,
            diretorio_raiz_resultados=diretorio_resultados,
            epocas=epocas_treino,
        )

    # Opção 4: Extrator de Características HOG (scikit-image) + CNN
    if escolha in ("4", "5"):
        X_hog_treino = extrai_caracteristicas_hog(X_treino, os.path.join(diretorio_dados, 'hog_treino.npy'))
        X_hog_teste = extrai_caracteristicas_hog(X_teste, os.path.join(diretorio_dados, 'hog_teste.npy'))
        executar_experimento(
            nome_pasta="hog_multiclasse",
            nome_tarefa="Multiclasse com Descritor HOG (scikit-image)",
            X_treino_total=X_hog_treino,
            Y_treino_total=Y_treino,
            X_teste=X_hog_teste,
            Y_teste=Y_teste,
            categorias=categorias,
            canais_blocos=canais_por_bloco_hog,
            modo_entrada="Descritor HOG Espacial (36, 6, 6) em [-1, +1]",
            diretorio_raiz_resultados=diretorio_resultados,
            epocas=epocas_treino,
            avaliar_robustez=False,
        )

    print("\n" + "=" * 95)
    print(f"Execução finalizada com sucesso! Todos os artefatos estão salvos em: '{diretorio_resultados}'")
    print("=" * 95)


if __name__ == "__main__":
    main()
