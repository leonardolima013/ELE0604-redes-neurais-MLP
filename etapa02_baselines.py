"""Etapa 2: baselines contra os quais a rede precisa competir.

- classe majoritaria
- regra trivial 'saves > 0' para medir o quanto a classe GOALKEEPER e de graca
- regressao logistica multinomial, que e a mesma rede sem camada oculta

A regressao logistica e avaliada por 5-fold estratificado no TREINO (estimativa
estavel) e tambem na validacao. O teste nao e tocado em nenhuma etapa alem da final.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

import avaliacao as av
from preparacao import preparar, FEATURES, CLASSES

SEMENTE = 42
LINHA = len(sys.argv) > 1 and sys.argv[1].startswith("linha")
CLASSES_EXP = ["DEFENDER", "MIDFIELDER", "FORWARD"] if LINHA else CLASSES
TAG = "linha" if LINHA else "4classes"

d, _ = preparar(classes=CLASSES_EXP)
classes = list(d["classes"])
Xtr, ytr = d["X_train"], d["y_train_lab"]
Xva, yva = d["X_val"], d["y_val_lab"]

print("=" * 72)
print(f"ETAPA 2 — BASELINES   ({len(classes)} classes)")
print("=" * 72)

res_val, res_cv = {}, {}

# ---------------------------------------------------------------- majoritaria
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
res_val["classe majoritaria"] = av.metricas(yva, dummy.predict(Xva), classes)

# ---------------------------------------------------- regra trivial do goleiro
if "GOALKEEPER" in classes:
  i_saves = FEATURES.index("saves_p90")
  limiar = np.sort(np.unique(Xtr[:, i_saves]))[0]   # 'sem defesas' apos padronizar
  regra = np.where(Xva[:, i_saves] > limiar, "GOALKEEPER", "MIDFIELDER")
  res_val["regra 'saves > 0'"] = av.metricas(yva, regra, classes)
  acertos = ((regra == "GOALKEEPER") & (yva == "GOALKEEPER")).sum()
  falsos = ((regra == "GOALKEEPER") & (yva != "GOALKEEPER")).sum()
  print(f"\nRegra 'saves > 0' na validacao: pega {acertos} dos "
        f"{(yva == 'GOALKEEPER').sum()} goleiros, com {falsos} falso(s) positivo(s).")

# ------------------------------------------------------- regressao logistica
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
for nome, peso in [("logistica", None), ("logistica + class_weight", "balanced")]:
    lr = LogisticRegression(max_iter=5000, class_weight=peso, random_state=SEMENTE)
    s = cross_validate(lr, Xtr, ytr, cv=cv,
                       scoring=["accuracy", "f1_macro"], n_jobs=-1)
    res_cv[nome] = {"acuracia": s["test_accuracy"].mean(),
                    "f1_macro": s["test_f1_macro"].mean(),
                    "desvio_f1": s["test_f1_macro"].std()}
    lr.fit(Xtr, ytr)
    res_val[nome] = av.metricas(yva, lr.predict(Xva), classes)

print("\n" + "-" * 72)
print("5-fold estratificado no treino (media +- desvio entre folds)")
print("-" * 72)
print(av.tabela(res_cv).to_string())

print("\n" + "-" * 72)
print("Conjunto de validacao (n = %d)" % len(yva))
print("-" * 72)
print(av.tabela(res_val).to_string())

print("\n" + "-" * 72)
print("Por classe — regressao logistica sem peso, na validacao")
print("-" * 72)
lr = LogisticRegression(max_iter=5000, random_state=SEMENTE).fit(Xtr, ytr)
print(av.por_classe(yva, lr.predict(Xva), classes).to_string())

print("\nAlvo que a rede precisa superar: F1-macro de "
      f"{max(v['f1_macro'] for v in res_val.values())*100:.2f}% na validacao.")


json.dump({"validacao": {k: {kk: float(vv) for kk, vv in v.items()}
                         for k, v in res_val.items()},
           "cv_treino": {k: {kk: float(vv) for kk, vv in v.items()}
                         for k, v in res_cv.items()}},
          open(f"resultado_baselines_{TAG}.json", "w"), indent=2, ensure_ascii=False)
print(f"\nsalvo: resultado_baselines_{TAG}.json")
