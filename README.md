# ACH2016 – Inteligência Artificial (EACH-USP, 2026) – EP1: CNN (Fashion MNIST)

Docente: Profa. Dra. Sarajane Marques Peres

Integrantes:
- Tae Jin Chun – 15675241
- Yago Bueno Costa – 15526071
- Lucas Puga Agifu – 15639581
- Rafael Vinicius Nunes – 10751960
- Pedro Neves Martins – 14603311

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
