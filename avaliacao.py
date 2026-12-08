"""Metricas e tabelas compartilhadas pelas etapas do trabalho 2."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix)

ROTULO = {"GOALKEEPER": "Goleiro", "DEFENDER": "Zagueiro",
          "MIDFIELDER": "Meia", "FORWARD": "Atacante"}


def metricas(y_true, y_pred, classes):
    """Acuracia, F1-macro e F1 por classe."""
    m = {"acuracia": accuracy_score(y_true, y_pred),
         "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0)}
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(classes), zero_division=0)
    for i, c in enumerate(classes):
        m[f"f1_{c[:3]}"] = f[i]
    return m


def por_classe(y_true, y_pred, classes):
    """DataFrame com precisao, recall, F1 e suporte de cada classe."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(classes), zero_division=0)
    return pd.DataFrame({"precisao": p, "recall": r, "f1": f, "suporte": s},
                        index=[ROTULO.get(c, c) for c in classes]).round(3)


def matriz_confusao(y_true, y_pred, classes, normalizar=True):
    cm = confusion_matrix(y_true, y_pred, labels=list(classes))
    idx = [ROTULO.get(c, c) for c in classes]
    if normalizar:
        cm = cm / cm.sum(axis=1, keepdims=True)
        return pd.DataFrame(cm, index=idx, columns=idx).round(3)
    return pd.DataFrame(cm, index=idx, columns=idx)


def tabela(resultados, ordenar_por="f1_macro"):
    """Recebe {nome: dict_de_metricas} e devolve um DataFrame ordenado."""
    df = pd.DataFrame(resultados).T
    if ordenar_por in df.columns:
        df = df.sort_values(ordenar_por, ascending=False)
    return (df * 100).round(2)
