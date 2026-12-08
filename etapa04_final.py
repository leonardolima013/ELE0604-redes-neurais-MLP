"""Etapa 4: treina o modelo final e avalia no teste (uma unica vez).

A arquitetura vem do ranking da etapa 3. O conjunto de validacao e usado so
para o early stopping. O teste so e tocado no fim deste script.

Uso:
    python3 etapa04_final.py          # experimento A: 4 classes
    python3 etapa04_final.py linha    # experimento B: so jogadores de linha
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import avaliacao as av
import graficos as gr
import modelo as md
from preparacao import preparar, CLASSES

LINHA = len(sys.argv) > 1 and sys.argv[1].startswith("linha")
CLASSES_EXP = ["DEFENDER", "MIDFIELDER", "FORWARD"] if LINHA else CLASSES
TAG = "linha" if LINHA else "4classes"
TITULO_EXP = ("Experimento B — só jogadores de linha (3 classes)" if LINHA
              else "Experimento A — 4 classes")

FIG = Path("figuras"); FIG.mkdir(exist_ok=True)
MOD = Path("modelos"); MOD.mkdir(exist_ok=True)

# ------------------------------------------------------------------ dados
d, pre = preparar(classes=CLASSES_EXP)
classes = list(d["classes"])
Xtr, Ytr, ytr = d["X_train"], d["y_train"], d["y_train_lab"]
Xva, Yva, yva = d["X_val"], d["y_val"], d["y_val_lab"]
Xte, Yte, yte = d["X_test"], d["y_test"], d["y_test_lab"]
n_ent, n_sai = Xtr.shape[1], len(classes)

print("=" * 76)
print(f"ETAPA 4 — MODELO FINAL   |   {TITULO_EXP}")
print("=" * 76)
print(f"treino {len(Xtr)} | validacao {len(Xva)} | teste {len(Xte)}   "
      f"({n_ent} features, {n_sai} classes)")

# ------------------------------------------------- arquitetura escolhida
rank = pd.read_csv("resultado_arquiteturas.csv")
melhor = rank.iloc[0]
ocultas = [] if melhor.arquitetura == "sem oculta" else [
    int(u) for u in str(melhor.arquitetura).split("+")]
l2 = 0.0 if melhor.regularizacao == "nenhuma" else 1e-3
drop = 0.2 if "drop" in melhor.regularizacao else 0.0
print(f"\narquitetura vinda da etapa 3: {melhor.arquitetura}  "
      f"({melhor.regularizacao}, {int(melhor.parametros)} parametros)")
print(f"F1-macro na validacao cruzada do treino: {melhor.f1_macro*100:.2f}%")

# ----------------------------------------- treino com e sem peso de classe
resultados, modelos, historicos = {}, {}, {}
for nome, usar_peso in [("sem class_weight", False), ("com class_weight", True)]:
    md.semear(md.SEMENTE)
    m = md.compilar(md.construir(ocultas, n_ent, n_sai, l2, drop))
    pesos = md.pesos_balanceados(ytr, classes) if usar_peso else None
    h = md.treinar(m, Xtr, Ytr, Xva, Yva, epocas=400, paciencia=40,
                   batch=32, pesos=pesos)
    pred_va = md.prever_rotulos(m, Xva, classes)
    resultados[nome] = av.metricas(yva, pred_va, classes)
    resultados[nome]["epocas"] = len(h.history["loss"]) / 100
    modelos[nome], historicos[nome] = m, h

print("\n" + "-" * 76)
print("Validacao (n = %d) — a escolha entre os dois e feita aqui" % len(yva))
print("-" * 76)
print(av.tabela(resultados).to_string())

escolhido = max(resultados, key=lambda k: resultados[k]["f1_macro"])
m, h = modelos[escolhido], historicos[escolhido]
print(f"\nescolhido: {escolhido}")

m.summary(print_fn=lambda s: print("   " + s))

# ------------------------------------------------------- avaliacao no teste
print("\n" + "=" * 76)
print("TESTE — primeira e unica avaliacao")
print("=" * 76)
pred_te = md.prever_rotulos(m, Xte, classes)
met_te = av.metricas(yte, pred_te, classes)
maj = pd.Series(yte).value_counts(normalize=True).iloc[0]
print(f"acuracia  {met_te['acuracia']*100:6.2f}%   "
      f"(classe majoritaria: {maj*100:.2f}%)")
print(f"F1-macro  {met_te['f1_macro']*100:6.2f}%\n")
print(av.por_classe(yte, pred_te, classes).to_string())

cm = av.matriz_confusao(yte, pred_te, classes)
print("\nmatriz de confusao (linhas somam 1, em fracao):")
print(cm.to_string())

# ---------------------------------------------------------------- figuras
gr.curvas(h, f"Curvas de aprendizado — {TITULO_EXP}",
          FIG / f"fig08_curvas_{TAG}.png")
gr.confusao(cm, f"Matriz de confusão no teste — {TITULO_EXP}",
            FIG / f"fig09_confusao_{TAG}.png")

# -------------------------------------------------------------- artefatos
m.save(MOD / f"modelo_{TAG}.keras")
resumo = {
    "experimento": TAG, "classes": classes,
    "arquitetura": melhor.arquitetura, "regularizacao": melhor.regularizacao,
    "parametros": int(melhor.parametros), "class_weight": escolhido,
    "epocas_treinadas": len(h.history["loss"]),
    "melhor_epoca": int(np.argmin(h.history["val_loss"])) + 1,
    "validacao": {k: float(v) for k, v in resultados[escolhido].items()},
    "teste": {k: float(v) for k, v in met_te.items()},
    "baseline_majoritaria_teste": float(maj),
    "n": {"treino": len(Xtr), "validacao": len(Xva), "teste": len(Xte)},
}
Path(f"resultado_{TAG}.json").write_text(json.dumps(resumo, indent=2,
                                                    ensure_ascii=False))
np.save(MOD / f"pred_teste_{TAG}.npy", pred_te)
print(f"\nsalvos: modelos/modelo_{TAG}.keras, resultado_{TAG}.json, "
      f"figuras/fig08_curvas_{TAG}.png, figuras/fig09_confusao_{TAG}.png")
