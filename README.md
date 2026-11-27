# ACH2016 – Inteligência Artificial (EACH-USP, 2026) – EP1: CNN (Fashion MNIST)

Docente: Profa. Dra. Sarajane Marques Peres

Integrantes:
- Arthur Jacintho de Oliveira Santos – 15635041
- Diogo Leonel dos Santos – 15580980
- Tae Jin Chun – 15675241
- Ygor Araujo da Silva – 15506033

## Conteúdo
- `rede_neural_CNN.py` – CNN em PyTorch (Conv → ELU → MaxPool) com cabeçote denso (MLP), Early Stopping, variações autorais de teste e extrator HOG (scikit-image).
- `resultados_cnn/` – artefatos de cada experimento (hiperparâmetros, pesos iniciais/finais, erros por época, saídas de teste, gráficos).

## Como executar
```bash
pip install -r requirements.txt
python rede_neural_CNN.py <1-5>
```
1 = multiclasse | 2 = binária (T-shirt/top vs Shirt) | 3 = variação do nº de camadas | 4 = HOG + CNN | 5 = todos.

O Fashion MNIST é baixado automaticamente em `files-sarajane/FASHION MNIST/` na primeira execução.
