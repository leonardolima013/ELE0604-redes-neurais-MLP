"""Padrao visual das figuras, o mesmo usado no trabalho 1."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SUP, TINTA, SEC, MUDO = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRADE, EIXO = "#e1e0d9", "#c3c2b7"
CORES = {"GOALKEEPER": "#2a78d6", "DEFENDER": "#eb6834",
         "MIDFIELDER": "#1baf7a", "FORWARD": "#eda100"}
ROTULO = {"GOALKEEPER": "Goleiro", "DEFENDER": "Zagueiro",
          "MIDFIELDER": "Meia", "FORWARD": "Atacante"}
AZUL, LARANJA, VERDE, AMARELO, VERMELHO = ("#2a78d6", "#eb6834", "#1baf7a",
                                           "#eda100", "#a62726")
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#fcfcfb", "#c9ddf7", "#86b6ef", "#2a78d6", "#184f95"])

mpl.rcParams.update({
    "figure.facecolor": SUP, "axes.facecolor": SUP, "savefig.facecolor": SUP,
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 9.5, "axes.labelcolor": SEC,
    "text.color": TINTA, "xtick.color": MUDO, "ytick.color": MUDO,
    "axes.edgecolor": EIXO, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRADE, "grid.linewidth": 0.7, "axes.grid": False,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 8,
})


def curvas(hist, titulo, caminho, marcar_melhor=True):
    """Perda e acuracia por epoca, treino contra validacao."""
    h = hist.history
    ep = np.arange(1, len(h["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))

    axes[0].plot(ep, h["loss"], color=AZUL, label="treino")
    axes[0].plot(ep, h["val_loss"], color=LARANJA, label="validação")
    axes[0].set_ylabel("perda (entropia cruzada)")
    axes[1].plot(ep, h["accuracy"], color=AZUL, label="treino")
    axes[1].plot(ep, h["val_accuracy"], color=LARANJA, label="validação")
    axes[1].set_ylabel("acurácia")

    if marcar_melhor:
        melhor = int(np.argmin(h["val_loss"])) + 1
        for ax in axes:
            ax.axvline(melhor, color=MUDO, lw=1.2, ls="--", zorder=0)
        axes[0].annotate(f"melhor época: {melhor}", (melhor, max(h["val_loss"])),
                         xytext=(6, -4), textcoords="offset points",
                         color=SEC, fontsize=8.5)
    for ax in axes:
        ax.set_xlabel("época"); ax.legend(fontsize=8.5)
        ax.grid(True); ax.set_axisbelow(True)
    fig.suptitle(titulo, y=1.02, fontsize=11.5, fontweight="bold", x=0.009, ha="left")
    fig.tight_layout(); fig.savefig(caminho); plt.close(fig)
    return caminho


def confusao(cm, titulo, caminho):
    """Matriz de confusao normalizada por linha."""
    idx = list(cm.index)
    fig, ax = plt.subplots(figsize=(4.9, 4.3))
    im = ax.imshow(cm.values, cmap=CMAP_SEQ, vmin=0, vmax=1)
    for i in range(len(idx)):
        for j in range(len(idx)):
            v = cm.values[i, j]
            ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if v > 0.55 else TINTA,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(idx)), idx, fontsize=9)
    ax.set_yticks(range(len(idx)), idx, fontsize=9)
    ax.set_xlabel("previsto"); ax.set_ylabel("verdadeiro")
    ax.set_title(titulo, loc="left")
    cb = fig.colorbar(im, ax=ax, shrink=.78, ticks=[0, .5, 1])
    cb.outline.set_visible(False); cb.ax.tick_params(colors=MUDO)
    cb.ax.set_yticklabels(["0%", "50%", "100%"])
    fig.savefig(caminho); plt.close(fig)
    return caminho


def barras_h(valores, rotulos, titulo, xlabel, caminho, cor=AZUL,
             erro=None, destaque=None, figsize=(7.4, None)):
    n = len(valores)
    fig, ax = plt.subplots(figsize=(figsize[0], figsize[1] or max(2.4, 0.33 * n + 1.2)))
    cores = [VERMELHO if (destaque is not None and i in destaque) else cor
             for i in range(n)]
    ax.barh(np.arange(n), valores, 0.7, color=cores,
            xerr=erro, error_kw=dict(ecolor=MUDO, lw=1, capsize=2.5))
    for i, v in enumerate(valores):
        ax.text(v + (max(valores) * 0.012), i, f"{v:.2f}", va="center",
                color=SEC, fontsize=8.2)
    ax.set_yticks(np.arange(n), rotulos, fontsize=8.4)
    ax.set_xlabel(xlabel); ax.set_title(titulo, loc="left")
    ax.set_xlim(0, max(valores) * 1.14)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    fig.savefig(caminho); plt.close(fig)
    return caminho
