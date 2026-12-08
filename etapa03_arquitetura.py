"""Etapa 3: escolha da arquitetura por validacao cruzada no TREINO.

A validacao e o teste nao participam desta etapa. Dentro de cada fold, 15% da
parte de treino e separada so para o early stopping, de modo que o fold de
avaliacao nunca influencia quando o treinamento para.

Uso: python3 etapa03_arquitetura.py [n_sementes]
"""
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, accuracy_score

import logging
import modelo as md
logging.getLogger('tensorflow').setLevel(logging.ERROR)
from preparacao import preparar

N_SEMENTES = int(sys.argv[1]) if len(sys.argv) > 1 else 3
N_FOLDS = 5

ARQUITETURAS = [[], [8], [16], [32], [16, 8], [32, 16]]
REGULARIZACOES = [("nenhuma", 0.0, 0.0),
                  ("L2=1e-3", 1e-3, 0.0),
                  ("L2=1e-3+drop0.2", 1e-3, 0.2)]

d, _ = preparar()
classes = list(d["classes"])
X, Y, ylab = d["X_train"], d["y_train"], d["y_train_lab"]
n_ent, n_sai = X.shape[1], len(classes)

print("=" * 78)
print(f"ETAPA 3 — BUSCA DE ARQUITETURA  ({N_FOLDS}-fold x {N_SEMENTES} sementes "
      f"x {len(ARQUITETURAS) * len(REGULARIZACOES)} configuracoes)")
print("=" * 78)
print(f"treino: {len(X)} amostras, {n_ent} features, {n_sai} classes\n")

linhas = []
t0 = time.time()
for ocultas in ARQUITETURAS:
    npar = md.n_parametros(ocultas, n_ent, n_sai)
    nome_arq = "sem oculta" if not ocultas else "+".join(map(str, ocultas))
    for nome_reg, l2, drop in REGULARIZACOES:
        f1s, accs, epocas = [], [], []
        for s in range(N_SEMENTES):
            md.semear(md.SEMENTE + s)
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                  random_state=md.SEMENTE + s)
            for i_fit, i_aval in skf.split(X, ylab):
                # dentro do fold: separa um pedaco so para o early stopping
                i_sub, i_es = train_test_split(
                    i_fit, test_size=0.15, stratify=ylab[i_fit],
                    random_state=md.SEMENTE + s)
                m = md.compilar(md.construir(ocultas, n_ent, n_sai, l2, drop))
                h = md.treinar(m, X[i_sub], Y[i_sub], X[i_es], Y[i_es],
                               epocas=150, paciencia=15, batch=64)
                pred = md.prever_rotulos(m, X[i_aval], classes)
                f1s.append(f1_score(ylab[i_aval], pred, average="macro",
                                    zero_division=0))
                accs.append(accuracy_score(ylab[i_aval], pred))
                epocas.append(len(h.history["loss"]))
                keras_limpar = getattr(md.keras.backend, "clear_session", None)
                if keras_limpar:
                    keras_limpar()
        linhas.append({
            "arquitetura": nome_arq, "regularizacao": nome_reg,
            "parametros": npar, "amostras/par": round(len(X) / npar, 2),
            "f1_macro": np.mean(f1s), "desvio": np.std(f1s),
            "acuracia": np.mean(accs), "epocas_med": int(np.mean(epocas)),
        })
        print(f"  {nome_arq:<10} {nome_reg:<16} par={npar:>5}  "
              f"F1={np.mean(f1s)*100:5.2f} +-{np.std(f1s)*100:4.2f}  "
              f"acc={np.mean(accs)*100:5.2f}  epocas~{int(np.mean(epocas)):>3}  "
              f"[{time.time()-t0:5.0f}s]")

res = pd.DataFrame(linhas).sort_values("f1_macro", ascending=False)
res.to_csv("resultado_arquiteturas.csv", index=False)

print("\n" + "=" * 78)
print("RANKING (F1-macro medio nos folds, em %)")
print("=" * 78)
mostra = res.copy()
for c in ["f1_macro", "desvio", "acuracia"]:
    mostra[c] = (mostra[c] * 100).round(2)
print(mostra.to_string(index=False))

melhor = res.iloc[0]
print(f"\nMelhor: {melhor.arquitetura} com {melhor.regularizacao} "
      f"({melhor.parametros} parametros) -> F1-macro {melhor.f1_macro*100:.2f}%")
print(f"tempo total: {time.time()-t0:.0f}s")
