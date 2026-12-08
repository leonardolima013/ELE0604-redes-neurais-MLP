"""Preparacao do conjunto para o trabalho 2 (ELE0604).

Reconstroi as features a partir de players_summary.csv e divide em
treino / validacao / teste. Diferenca em relacao ao trabalho 1: imputacao,
winsorizacao e padronizacao sao ajustadas SOMENTE no conjunto de treino,
depois da divisao. Na EDA a imputacao tinha sido feita antes do split.

Uso:  python3 preparacao.py [diretorio_dos_csv]
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEMENTE = 42

# As 22 contagens que viram taxa por 90 minutos
CONTAGENS = [
    "assists", "distance_covered",
    "goals_scored_with_right", "goals_scored_with_left", "goals_scored_head",
    "attempts_on_target", "attempts_off_target", "attempts_blocked",
    "passes_attempted", "cross_attempted", "free_kick", "corners", "offsides",
    "recovered_ball", "tackles", "clearance_attempted",
    "saves", "goals_conceded", "clean_sheet",
    "fouls_committed", "fouls_suffered", "yellow_cards",
]
# As 3 que ja sao razao ou taxa e entram como estao
DIRETAS = ["passes_accuracy", "cross_accuracy", "top_speed"]

FEATURES = [f"{c}_p90" for c in CONTAGENS] + DIRETAS
CLASSES = ["GOALKEEPER", "DEFENDER", "MIDFIELDER", "FORWARD"]


def achar_dados(base=None):
    if base is not None:
        return Path(base)
    for cand in (Path("dados"), Path("."), Path("../dados")):
        if (cand / "players_summary.csv").exists():
            return cand
    raise FileNotFoundError("players_summary.csv nao encontrado")


def construir_tabela(base=None):
    """Le o CSV, filtra quem nao jogou e monta as 25 features (ainda com NaN)."""
    ps = pd.read_csv(achar_dados(base) / "players_summary.csv", encoding="utf-8-sig")
    df = ps[ps.minutes_played_official.notna()].copy()

    # As colunas de precisao da fonte nao sao reprodutiveis; recalculamos
    df["passes_accuracy"] = np.where(
        df.passes_attempted > 0, 100 * df.passes_completed / df.passes_attempted, 0.0)
    df["cross_accuracy"] = np.where(
        df.cross_attempted > 0, 100 * df.cross_completed / df.cross_attempted, 0.0)

    noventa = df.minutes_played_official / 90
    X = pd.DataFrame(index=df.index)
    for c in CONTAGENS:
        X[f"{c}_p90"] = df[c] / noventa
    for c in DIRETAS:
        X[c] = df[c]

    return X[FEATURES], df.position.copy(), df.player_name.copy(), df


class Preprocessador:
    """Imputacao -> winsorizacao p1-p99 -> padronizacao.

    Todos os parametros sao estimados no fit (chamado so com o treino).
    """

    def fit(self, X):
        self.mediana_ = X.median()
        Xi = X.fillna(self.mediana_)
        self.p1_ = Xi.quantile(0.01)
        self.p99_ = Xi.quantile(0.99)
        Xw = Xi.clip(self.p1_, self.p99_, axis=1)
        self.media_ = Xw.mean()
        self.desvio_ = Xw.std().replace(0, 1.0)
        return self

    def transform(self, X):
        Xi = X.fillna(self.mediana_)
        Xw = Xi.clip(self.p1_, self.p99_, axis=1)
        return ((Xw - self.media_) / self.desvio_).to_numpy(dtype=np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def dividir(X, y, nomes, semente=SEMENTE):
    """70 / 15 / 15 estratificado."""
    idx = np.arange(len(X))
    i_tr, i_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=semente)
    i_va, i_te = train_test_split(i_tmp, test_size=0.50, stratify=y.iloc[i_tmp],
                                  random_state=semente)
    corte = lambda i: (X.iloc[i], y.iloc[i], nomes.iloc[i])
    return corte(i_tr), corte(i_va), corte(i_te)


def one_hot(y, classes=CLASSES):
    cod = {c: i for i, c in enumerate(classes)}
    return np.eye(len(classes), dtype=np.float32)[y.map(cod).to_numpy()]


def preparar(base=None, classes=CLASSES, semente=SEMENTE):
    """Devolve um dicionario com tudo que as etapas seguintes precisam."""
    X, y, nomes, _ = construir_tabela(base)

    if set(classes) != set(CLASSES):          # experimento so com jogadores de linha
        manter = y.isin(classes)
        X, y, nomes = X[manter], y[manter], nomes[manter]

    (Xtr, ytr, ntr), (Xva, yva, nva), (Xte, yte, nte) = dividir(X, y, nomes, semente)

    pre = Preprocessador().fit(Xtr)           # ajustado SO no treino
    d = {
        "X_train": pre.transform(Xtr), "X_val": pre.transform(Xva),
        "X_test": pre.transform(Xte),
        "y_train": one_hot(ytr, classes), "y_val": one_hot(yva, classes),
        "y_test": one_hot(yte, classes),
        "y_train_lab": ytr.to_numpy(), "y_val_lab": yva.to_numpy(),
        "y_test_lab": yte.to_numpy(),
        "nomes_train": ntr.to_numpy(), "nomes_val": nva.to_numpy(),
        "nomes_test": nte.to_numpy(),
        "features": np.array(FEATURES), "classes": np.array(classes),
    }
    return d, pre


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else None
    d, pre = preparar(base)

    print("=" * 72)
    print("PREPARACAO  (imputacao, winsorizacao e padronizacao ajustadas so no treino)")
    print("=" * 72)
    print(f"features: {len(d['features'])}   classes: {list(d['classes'])}\n")

    tot = sum(len(d[f"y_{s}_lab"]) for s in ("train", "val", "test"))
    print(f"{'':<12}{'treino':>9}{'validacao':>11}{'teste':>8}")
    for c in d["classes"]:
        linha = [int((d[f"y_{s}_lab"] == c).sum()) for s in ("train", "val", "test")]
        print(f"{c:<12}{linha[0]:>9}{linha[1]:>11}{linha[2]:>8}")
    ns = [len(d[f"y_{s}_lab"]) for s in ("train", "val", "test")]
    print(f"{'total':<12}{ns[0]:>9}{ns[1]:>11}{ns[2]:>8}   (n = {tot})")

    maj = pd.Series(d["y_test_lab"]).value_counts(normalize=True).iloc[0]
    print(f"\nbaseline da classe majoritaria no teste: {maj*100:.2f}%")

    print(f"\napos padronizar, no treino: media={d['X_train'].mean():+.2e} "
          f"desvio={d['X_train'].std():.4f}")
    print(f"NaN remanescentes: {int(np.isnan(d['X_train']).sum())}")

    np.savez_compressed("dados_preparados.npz",
                        **{k: v for k, v in d.items()})
    print("\nsalvo: dados_preparados.npz")
