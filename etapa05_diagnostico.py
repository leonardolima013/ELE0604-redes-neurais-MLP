"""Etapa 5: diagnostico e interpretacao.

1. Demonstracao deliberada de overfitting: uma rede grande demais, sem
   regularizacao e sem early stopping, para mostrar as curvas divergindo.
2. Importancia por permutacao: quais metricas o modelo final realmente usa.
3. Jogadores classificados errado, com nome.
4. Confianca do softmax em acertos contra erros.

Uso: python3 etapa05_diagnostico.py [4classes|linha]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from sklearn.metrics import f1_score

import avaliacao as av
import graficos as gr
import modelo as md
from preparacao import preparar, CLASSES, FEATURES

TAG = sys.argv[1] if len(sys.argv) > 1 else "4classes"
LINHA = TAG == "linha"
CLASSES_EXP = ["DEFENDER", "MIDFIELDER", "FORWARD"] if LINHA else CLASSES
FIG = Path("figuras"); FIG.mkdir(exist_ok=True)

d, _ = preparar(classes=CLASSES_EXP)
classes = list(d["classes"])
Xtr, Ytr, ytr = d["X_train"], d["y_train"], d["y_train_lab"]
Xva, Yva = d["X_val"], d["y_val"]
Xte, yte, nomes_te = d["X_test"], d["y_test_lab"], d["nomes_test"]
n_ent, n_sai = Xtr.shape[1], len(classes)

print("=" * 76)
print(f"ETAPA 5 — DIAGNOSTICO E INTERPRETACAO  ({TAG})")
print("=" * 76)

# ------------------------------------------------------ 1. overfitting
print("\n1. DEMONSTRACAO DE OVERFITTING")
print("-" * 76)
GRANDE = [128, 64]
npar = md.n_parametros(GRANDE, n_ent, n_sai)
print(f"   rede {'+'.join(map(str, GRANDE))}: {npar} parametros para "
      f"{len(Xtr)} amostras ({len(Xtr)/npar:.3f} amostra por parametro)")
print("   sem regularizacao, sem early stopping, 300 epocas\n")

md.semear(md.SEMENTE)
grande = md.compilar(md.construir(GRANDE, n_ent, n_sai, l2=0.0, dropout=0.0))
h_over = grande.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=300,
                    batch_size=32, verbose=0, shuffle=True)
hl = h_over.history
melhor_ep = int(np.argmin(hl["val_loss"])) + 1
print(f"   perda de treino:    {hl['loss'][0]:.3f} -> {hl['loss'][-1]:.4f}")
print(f"   perda de validacao: {hl['val_loss'][0]:.3f} -> {hl['val_loss'][-1]:.4f}"
      f"   (minimo {min(hl['val_loss']):.4f} na epoca {melhor_ep})")
print(f"   acuracia de treino no fim: {hl['accuracy'][-1]*100:.1f}%  |  "
      f"validacao: {hl['val_accuracy'][-1]*100:.1f}%")
print(f"   a validacao parou de melhorar na epoca {melhor_ep} e piorou nas "
      f"{300 - melhor_ep} seguintes")
gr.curvas(h_over, f"Overfitting deliberado: rede {'+'.join(map(str, GRANDE))} "
                  f"sem regularização ({npar} parâmetros)",
          FIG / f"fig10_overfitting_{TAG}.png")

# ---------------------------------------------- 2. importancia por permutacao
print("\n2. IMPORTANCIA POR PERMUTACAO (no teste, 20 repeticoes)")
print("-" * 76)
m = keras.models.load_model(f"modelos/modelo_{TAG}.keras")
base_f1 = f1_score(yte, md.prever_rotulos(m, Xte, classes),
                   average="macro", zero_division=0)
rng = np.random.default_rng(md.SEMENTE)
quedas, desvios = [], []
for j in range(n_ent):
    vals = []
    for _ in range(20):
        Xp = Xte.copy()
        rng.shuffle(Xp[:, j])
        vals.append(base_f1 - f1_score(
            yte, md.prever_rotulos(m, Xp, classes), average="macro",
            zero_division=0))
    quedas.append(np.mean(vals)); desvios.append(np.std(vals))

imp = (pd.DataFrame({"feature": FEATURES, "queda_f1": quedas, "desvio": desvios})
       .sort_values("queda_f1", ascending=False).reset_index(drop=True))
print(f"   F1-macro de referencia: {base_f1*100:.2f}%\n")
print(imp.head(12).assign(
    queda_f1=lambda x: (x.queda_f1 * 100).round(2),
    desvio=lambda x: (x.desvio * 100).round(2)).to_string(index=False))
imp.to_csv(f"importancia_{TAG}.csv", index=False)

top = imp.head(14).iloc[::-1]
gr.barras_h((top.queda_f1 * 100).tolist(), top.feature.tolist(),
            "O que a rede realmente usa\n(queda no F1-macro ao embaralhar a variável)",
            "pontos percentuais de F1-macro perdidos",
            FIG / f"fig11_importancia_{TAG}.png",
            erro=(top.desvio * 100).tolist())

# ------------------------------------------------- 3. erros com nome
print("\n3. JOGADORES CLASSIFICADOS ERRADO")
print("-" * 76)
prob = md.prever_probabilidades(m, Xte)
pred = np.asarray(classes)[prob.argmax(axis=1)]
conf = prob.max(axis=1)
erros = pd.DataFrame({
    "jogador": nomes_te, "real": [av.ROTULO.get(c, c) for c in yte],
    "previsto": [av.ROTULO.get(c, c) for c in pred], "confianca": conf.round(3),
})[pred != yte].sort_values("confianca", ascending=False)
print(f"   {len(erros)} erros em {len(yte)} jogadores de teste\n")
print("   os 10 erros mais confiantes (onde a rede errou com conviccao):")
print(erros.head(10).to_string(index=False))
print("\n   confusoes mais comuns:")
print(erros.groupby(["real", "previsto"]).size()
      .sort_values(ascending=False).head(6).to_string())
erros.to_csv(f"erros_teste_{TAG}.csv", index=False)

# ------------------------------------------------- 4. confianca
print("\n4. CONFIANCA DO SOFTMAX")
print("-" * 76)
acertou = pred == yte
print(f"   acertos  (n={acertou.sum():3d}): confianca media "
      f"{conf[acertou].mean():.3f}  mediana {np.median(conf[acertou]):.3f}")
print(f"   erros    (n={(~acertou).sum():3d}): confianca media "
      f"{conf[~acertou].mean():.3f}  mediana {np.median(conf[~acertou]):.3f}")
faixa = pd.cut(conf, [0, .5, .7, .9, 1.0],
               labels=["<50%", "50-70%", "70-90%", ">90%"])
print("\n   acuracia por faixa de confianca:")
print(pd.DataFrame({"n": pd.Series(faixa).value_counts().sort_index(),
                    "acuracia": pd.Series(acertou).groupby(faixa,
                                                           observed=False).mean()
                    .round(3)}).to_string())
print(f"\nsalvos: figuras/fig10_overfitting_{TAG}.png, "
      f"figuras/fig11_importancia_{TAG}.png, importancia_{TAG}.csv, "
      f"erros_teste_{TAG}.csv")
