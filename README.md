# Classificação da posição tática com rede neural densa — UEFA Nations League 2026/27

Trabalho 2 da disciplina **ELE0604 - Redes Neurais Artificiais** (DEE / UFRN).

Treinamento de uma MLP para **descobrir a posição tática de um jogador a partir das suas
estatísticas de desempenho em campo**, continuando a análise exploratória do
[trabalho 1](https://github.com/leonardolima013/ELE0604-redes-neurais-EDA).

**Autores:** Leonardo Barbosa e Mateus Salviano
**Professor:** Allan Martins

| | |
|---|---|
| Relatório final | [`relatorio_final.pdf`](relatorio_final.pdf) (19 páginas, inclui a síntese da EDA) |
| Fonte LaTeX | [`relatorio/`](relatorio/) |
| Modelos treinados | [`modelos/`](modelos/) |
| Comparação no teste | [`comparacao_teste.csv`](comparacao_teste.csv) |

---

## Resultado

| | Experimento A: 4 classes | Experimento B: só jogadores de linha |
|---|---|---|
| Classes | `GOALKEEPER`, `DEFENDER`, `MIDFIELDER`, `FORWARD` | `DEFENDER`, `MIDFIELDER`, `FORWARD` |
| Amostras (treino / val. / teste) | 863 / 185 / 185 | 802 / 172 / 173 |
| Baseline (classe majoritária) | 38,38% | 41,62% |
| **Acurácia no teste** | **69,19%** | **67,05%** |
| **F1-macro no teste** | **74,77%** | **66,89%** |

A classe `GOALKEEPER` é trivialmente separável (F1 = 100%), por isso o Experimento B, sem
goleiros, é o que mede a dificuldade real do problema.

![Comparação final entre baselines e rede no conjunto de teste](figuras/fig13_comparacao.png)

## O modelo

```
25 entradas → 16 (ReLU) → dropout 0,2 → 4 (softmax)        484 parâmetros
```

| | |
|---|---|
| Regularização | L2 = 10⁻³ nas duas camadas densas |
| Função de custo | Entropia cruzada categórica |
| Otimizador | Adam, taxa de aprendizado 10⁻³, lote 32 |
| Parada antecipada | perda de validação, paciência 40, melhores pesos restaurados |
| Épocas | A: parou em 154 (melhor 114) · B: parou em 79 (melhor 39) |

A arquitetura foi escolhida entre 18 configurações (de nenhuma a duas camadas ocultas, com
e sem L2 e dropout) por validação cruzada dentro do treino. Todas caíram na mesma faixa de
F1-macro, e a escolhida foi a menor entre as melhores.

![Comparação das arquiteturas testadas](figuras/fig12_arquiteturas.png)

## Principais achados

**1. A preparação dos dados pesou mais que a arquitetura.** A normalização por 90 minutos,
que remove o efeito do tempo em campo, teve mais impacto sobre o desempenho do que
qualquer escolha de topologia.

**2. A rede não supera a regressão logística de forma demonstrável.** No mesmo conjunto
de teste, o teste de McNemar não rejeita a equivalência entre os dois modelos em nenhum
dos experimentos (A: p = 0,815; B: p = 0,523). Com 185 amostras de teste não há
resolução para afirmar superioridade da camada oculta.

| Modelo | A: acurácia | A: F1-macro | B: acurácia | B: F1-macro |
|---|---|---|---|---|
| Classe majoritária | 38,38 | 13,87 | 41,62 | 19,59 |
| Regressão logística | 70,27 | 75,89 | 64,74 | 64,79 |
| Logística + `class_weight` | 69,19 | 75,02 | 64,74 | 64,85 |
| **MLP (rede final)** | **69,19** | **74,77** | **67,05** | **66,89** |

**3. A confusão está toda entre vizinhos de campo.** Dos 57 erros no teste de jogadores de
linha, só 6 trocam zagueiro por atacante; o meia, que fica no meio do gradiente
defesa-ataque, está envolvido nos outros 51.

![Matriz de confusão, jogadores de linha](figuras/fig09_confusao_linha.png)

**4. Passes, cortes e velocidade máxima são o que a rede mais usa.** Pela importância por
permutação, `passes_attempted_p90`, `clearance_attempted_p90` e `top_speed` são as
variáveis cuja perda mais derruba o F1 no experimento de jogadores de linha.

![Importância por permutação, jogadores de linha](figuras/fig11_importancia_linha.png)

**5. Parte do erro parece estar no rótulo.** Os erros mais confiantes são de jogadores de
função híbrida (laterais que jogam como meias, por exemplo), cuja classificação oficial
da UEFA em uma única categoria é discutível. A lista está em
[`erros_teste_linha.csv`](erros_teste_linha.csv).

## Protocolo

- O conjunto de **teste é avaliado uma única vez**, no fim da etapa 4.
- A arquitetura é escolhida por validação cruzada **dentro do treino**. Dentro de cada
  fold, 15% da parte de treino é separada só para o early stopping, de modo que o fold de
  avaliação nunca influencia quando o treinamento para.
- A validação serve só para o early stopping do modelo final e para a escolha entre usar
  ou não `class_weight`.
- Imputação (mediana global), winsorização (p1–p99) e padronização são ajustadas
  **só no treino**.
- Todas as sementes estão fixadas em 42.

## Estrutura do repositório

```
.
├── relatorio_final.pdf           relatório entregue (19 páginas)
├── preparacao.py                 monta as 25 features, divide 70/15/15 e pré-processa
├── modelo.py                     constrói e treina as MLPs em Keras, com early stopping
├── avaliacao.py                  métricas, tabelas por classe e matriz de confusão
├── graficos.py                   padrão visual das figuras, o mesmo do trabalho 1
├── etapa02_baselines.py          baselines (classe majoritária, regra, logística)
├── etapa03_arquitetura.py        busca de arquitetura por validação cruzada
├── etapa04_final.py              treino do modelo final e avaliação no teste
├── etapa05_diagnostico.py        overfitting, importância por permutação, erros
├── etapa06_consolidar.py         tabelas e figuras de fechamento
├── etapa07_comparacao_teste.py   baselines e rede no mesmo teste + McNemar
├── dados/                        players_summary.csv (o único CSV usado)
├── dados_preparados.npz          conjunto dividido e pré-processado
├── modelos/                      modelos .keras e previsões no teste
├── figuras/                      fig08 a fig13
├── relatorio/                    fonte LaTeX do relatório e suas figuras
└── *.csv, *.json                 resultados de cada etapa
```

## Como executar

```bash
pip install tensorflow-cpu scikit-learn pandas numpy matplotlib scipy
```

Testado com TensorFlow 2.22 / Keras 3.15, scikit-learn 1.9 e pandas 3.0.

```bash
python3 preparacao.py                     # 1. refaz o split e salva dados_preparados.npz
python3 etapa02_baselines.py              # 2. baselines, 4 classes
python3 etapa02_baselines.py linha        #    baselines, só jogadores de linha
python3 etapa03_arquitetura.py 2          # 3. busca de arquitetura (~26 min)
python3 etapa04_final.py                  # 4. modelo final, 4 classes
python3 etapa04_final.py linha            #    modelo final, jogadores de linha
python3 etapa05_diagnostico.py 4classes   # 5. overfitting, importância, erros
python3 etapa05_diagnostico.py linha
python3 etapa06_consolidar.py             # 6. tabelas e figuras de fechamento
python3 etapa07_comparacao_teste.py       # 7. comparação no teste + McNemar
```

A etapa 3 é a única demorada; as outras rodam em segundos. Para reproduzir só os
resultados finais, o `resultado_arquiteturas.csv` já está no repositório e a etapa 4 pode
ser rodada direto. Os scripts procuram o CSV em `dados/` e, se não encontrarem, no próprio
diretório.

## Saídas

| Arquivo | Conteúdo |
|---|---|
| `resultado_arquiteturas.csv` | ranking das 18 configurações testadas |
| `resultado_{4classes,linha}.json` | métricas do modelo final |
| `resultado_baselines_{4classes,linha}.json` | métricas dos baselines |
| `importancia_{4classes,linha}.csv` | importância por permutação |
| `erros_teste_{4classes,linha}.csv` | jogadores classificados errado, com nome |
| `tabela_final.csv` | comparação consolidada (validação e teste) |
| `comparacao_teste.{csv,json}` | baselines e rede no mesmo teste |
| `modelos/modelo_{4classes,linha}.keras` | modelos treinados |

## Carregando um modelo treinado

```python
import keras
from preparacao import preparar

d, _ = preparar()                                   # mesmo pré-processamento do treino
modelo = keras.models.load_model("modelos/modelo_4classes.keras")
probs = modelo.predict(d["X_test"])
```

## Fonte dos dados

SUBHASH B. *UEFA Nations League 2026*. Kaggle, 2026. Licença CC BY-SA 4.0.
<https://www.kaggle.com/datasets/subhashb21022/uefa-nations-league-2026>

Os dados originais foram coletados pelo autor a partir dos endpoints oficiais da UEFA
(`compstats.uefa.com` e `match.uefa.com`). O CSV em `dados/` é redistribuído aqui sob a
mesma licença.
