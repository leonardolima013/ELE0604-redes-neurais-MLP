"""Etapa 7: baselines e rede avaliados no MESMO conjunto de teste.

Os baselines foram definidos antes de qualquer treino e o modelo final ja esta
fechado desde a etapa 4. Nada e escolhido aqui: este script so coloca os
numeros lado a lado, na mesma regua.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

import avaliacao as av
import modelo as md
from preparacao import preparar, CLASSES

SEMENTE = 42
linhas, por_classe = [], {}

for tag, nome_exp, classes_exp in [
        ("4classes", "A: 4 classes", CLASSES),
        ("linha", "B: jogadores de linha", ["DEFENDER", "MIDFIELDER", "FORWARD"])]:

    d, _ = preparar(classes=classes_exp)
    classes = list(d["classes"])
    Xtr, ytr = d["X_train"], d["y_train_lab"]
    Xte, yte = d["X_test"], d["y_test_lab"]

    # todos os modelos ajustados apenas no TREINO, como a rede foi
    competidores = {
        "classe majoritaria": DummyClassifier(strategy="most_frequent"),
        "regressao logistica": LogisticRegression(max_iter=5000, random_state=SEMENTE),
        "logistica + class_weight": LogisticRegression(
            max_iter=5000, class_weight="balanced", random_state=SEMENTE),
    }
    for nome, clf in competidores.items():
        pred = clf.fit(Xtr, ytr).predict(Xte)
        linhas.append({"experimento": nome_exp, "modelo": nome,
                       **av.metricas(yte, pred, classes)})
        if nome == "regressao logistica":
            por_classe[nome_exp] = av.por_classe(yte, pred, classes)

    m = keras.models.load_model(f"modelos/modelo_{tag}.keras")
    pred_mlp = md.prever_rotulos(m, Xte, classes)
    linhas.append({"experimento": nome_exp, "modelo": "MLP (rede final)",
                   **av.metricas(yte, pred_mlp, classes)})

tab = pd.DataFrame(linhas)
num = [c for c in tab.columns if c not in ("experimento", "modelo")]
tab[num] = (tab[num] * 100).round(2)

print("=" * 78)
print("ETAPA 7 — TODOS OS MODELOS NO MESMO CONJUNTO DE TESTE")
print("=" * 78)
for exp in tab.experimento.unique():
    print(f"\n{exp}")
    print("-" * 78)
    sub = tab[tab.experimento == exp].drop(columns="experimento")
    print(sub.to_string(index=False))

    mlp = sub[sub.modelo == "MLP (rede final)"].iloc[0]
    log = sub[sub.modelo == "regressao logistica"].iloc[0]
    dif = mlp.f1_macro - log.f1_macro
    print(f"\n  rede - logistica: {dif:+.2f} p.p. de F1-macro, "
          f"{mlp.acuracia - log.acuracia:+.2f} p.p. de acuracia")

print("\n" + "=" * 78)
print("POR CLASSE — regressao logistica no teste (para comparar com a rede)")
print("=" * 78)
for exp, pc in por_classe.items():
    print(f"\n{exp}")
    print(pc.to_string())

tab.to_csv("comparacao_teste.csv", index=False)
json.dump(tab.to_dict("records"), open("comparacao_teste.json", "w"),
          indent=2, ensure_ascii=False)
print("\nsalvos: comparacao_teste.csv, comparacao_teste.json")

# ---------------------------------------------------------------------------
# As diferencas sobrevivem ao tamanho do conjunto de teste?
# McNemar compara os dois classificadores nos MESMOS exemplos (pareado).
# ---------------------------------------------------------------------------
from scipy.stats import binomtest

print("\n" + "=" * 78)
print("AS DIFERENCAS SAO REAIS?  (teste de McNemar, pareado)")
print("=" * 78)
for tag, nome_exp, classes_exp in [
        ("4classes", "A: 4 classes", CLASSES),
        ("linha", "B: jogadores de linha", ["DEFENDER", "MIDFIELDER", "FORWARD"])]:
    d, _ = preparar(classes=classes_exp)
    classes = list(d["classes"])
    Xtr, ytr, Xte, yte = (d["X_train"], d["y_train_lab"],
                          d["X_test"], d["y_test_lab"])
    log = LogisticRegression(max_iter=5000, random_state=SEMENTE).fit(Xtr, ytr)
    m = keras.models.load_model(f"modelos/modelo_{tag}.keras")
    ok_log = log.predict(Xte) == yte
    ok_mlp = md.prever_rotulos(m, Xte, classes) == yte

    b = int((ok_mlp & ~ok_log).sum())   # so a rede acertou
    c = int((~ok_mlp & ok_log).sum())   # so a logistica acertou
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    print(f"\n{nome_exp}  (n = {len(yte)})")
    print(f"   so a rede acertou:      {b}")
    print(f"   so a logistica acertou: {c}")
    print(f"   ambas iguais:           {len(yte) - b - c}")
    print(f"   p-valor de McNemar:     {p:.3f}  -> "
          f"{'diferenca significativa' if p < 0.05 else 'NAO da para afirmar que uma e melhor'}")
