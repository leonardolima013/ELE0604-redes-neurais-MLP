"""Etapa 6: junta tudo em tabelas e figuras de fechamento.

Le os artefatos das etapas anteriores e produz:
- comparacao de todas as arquiteturas testadas, com barras de erro
- tabela final baselines x rede, nos dois experimentos
- figura de comparacao para a apresentacao
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import graficos as gr

FIG = Path("figuras"); FIG.mkdir(exist_ok=True)


def ler(nome):
    p = Path(nome)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


print("=" * 78)
print("ETAPA 6 — CONSOLIDACAO")
print("=" * 78)

# ------------------------------------------- 1. comparacao de arquiteturas
rank = pd.read_csv("resultado_arquiteturas.csv")
print("\n1. ARQUITETURAS TESTADAS (5-fold x 2 sementes no treino)")
print("-" * 78)
mostra = rank.copy()
for c in ["f1_macro", "desvio", "acuracia"]:
    mostra[c] = (mostra[c] * 100).round(2)
print(mostra.to_string(index=False))

melhor, pior = rank.iloc[0], rank.iloc[-1]
amplitude = (melhor.f1_macro - pior.f1_macro) * 100
desvio_tipico = rank.desvio.mean() * 100
print(f"\n   diferenca entre a melhor e a pior configuracao: {amplitude:.2f} p.p.")
print(f"   desvio tipico entre folds:                      {desvio_tipico:.2f} p.p.")
if amplitude < desvio_tipico:
    print("   => a diferenca entre arquiteturas e MENOR que o ruido entre folds.")
    print("      Nenhuma arquitetura se destaca de forma estatisticamente solida.")

ordenado = rank.sort_values("f1_macro")
rot = [f"{a}  ({r})" for a, r in zip(ordenado.arquitetura, ordenado.regularizacao)]
fig, ax = plt.subplots(figsize=(7.8, 6.2))
y = np.arange(len(ordenado))
cores = [gr.AZUL] * len(ordenado)
cores[-1] = gr.VERDE
ax.barh(y, ordenado.f1_macro * 100, 0.68, color=cores,
        xerr=ordenado.desvio * 100,
        error_kw=dict(ecolor=gr.MUDO, lw=1, capsize=2.5))
ax.set_yticks(y, rot, fontsize=8)
ax.set_xlim(60, 82)
ax.set_xlabel("F1-macro na validação cruzada (%)")
ax.set_title("Todas as arquiteturas caem dentro da mesma faixa\n"
             "barras de erro: desvio entre os folds", loc="left")
ax.xaxis.grid(True); ax.set_axisbelow(True)
fig.savefig(FIG / "fig12_arquiteturas.png"); plt.close(fig)

# --------------------------------------------------- 2. tabela final
print("\n2. RESULTADO FINAL NO TESTE")
print("-" * 78)
linhas = []
for tag, nome_exp in [("4classes", "A: 4 classes"), ("linha", "B: jogadores de linha")]:
    base = ler(f"resultado_baselines_{tag}.json")
    final = ler(f"resultado_{tag}.json")
    if not final:
        print(f"   ({tag} ainda nao executado)")
        continue
    if base:
        for nome, m in base["validacao"].items():
            linhas.append({"experimento": nome_exp, "modelo": nome,
                           "conjunto": "validacao",
                           "acuracia": m["acuracia"] * 100,
                           "f1_macro": m["f1_macro"] * 100})
    linhas.append({"experimento": nome_exp, "modelo": "MLP (final)",
                   "conjunto": "validacao",
                   "acuracia": final["validacao"]["acuracia"] * 100,
                   "f1_macro": final["validacao"]["f1_macro"] * 100})
    linhas.append({"experimento": nome_exp, "modelo": "MLP (final)",
                   "conjunto": "TESTE",
                   "acuracia": final["teste"]["acuracia"] * 100,
                   "f1_macro": final["teste"]["f1_macro"] * 100})
    linhas.append({"experimento": nome_exp, "modelo": "classe majoritaria",
                   "conjunto": "TESTE",
                   "acuracia": final["baseline_majoritaria_teste"] * 100,
                   "f1_macro": np.nan})

tab = pd.DataFrame(linhas)
if not tab.empty:
    print(tab.round(2).to_string(index=False))
    tab.to_csv("tabela_final.csv", index=False)

# ------------------------------------------ 3. figura de comparacao final
comp = tab[(tab.conjunto == "TESTE") & (tab.modelo != "classe majoritaria")] \
    if not tab.empty else pd.DataFrame()
if not comp.empty:
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    exps = comp.experimento.tolist()
    x = np.arange(len(exps)); w = 0.34
    ax.bar(x - w/2 - 0.01, comp.acuracia, w, color=gr.AZUL, label="acurácia")
    ax.bar(x + w/2 + 0.01, comp.f1_macro, w, color=gr.VERDE, label="F1-macro")
    for tag, nome_exp in [("4classes", "A: 4 classes"),
                          ("linha", "B: jogadores de linha")]:
        f = ler(f"resultado_{tag}.json")
        if f and nome_exp in exps:
            i = exps.index(nome_exp)
            ax.plot([i - 0.5, i + 0.5],
                    [f["baseline_majoritaria_teste"] * 100] * 2,
                    color=gr.VERMELHO, lw=1.6, ls="--",
                    label="classe majoritária" if i == 0 else None)
    for i, (a, f1) in enumerate(zip(comp.acuracia, comp.f1_macro)):
        ax.text(i - w/2 - 0.01, a + 1, f"{a:.1f}", ha="center", color=gr.SEC, fontsize=8.5)
        ax.text(i + w/2 + 0.01, f1 + 1, f"{f1:.1f}", ha="center", color=gr.SEC, fontsize=8.5)
    ax.set_xticks(x, exps); ax.set_ylim(0, 100); ax.set_ylabel("%")
    ax.set_title("Desempenho no conjunto de teste", loc="left")
    ax.legend(fontsize=8.5, ncol=3); ax.yaxis.grid(True); ax.set_axisbelow(True)
    fig.savefig(FIG / "fig13_comparacao.png"); plt.close(fig)

print("\nfiguras: fig12_arquiteturas.png, fig13_comparacao.png")
print("tabela:  tabela_final.csv")
