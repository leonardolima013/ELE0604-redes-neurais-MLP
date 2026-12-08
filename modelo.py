"""Construcao e treinamento das MLPs (Keras)."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import keras
from keras import layers, regularizers

SEMENTE = 42


def construir(ocultas, n_entrada, n_saida, l2=0.0, dropout=0.0, ativacao="relu"):
    """MLP densa. `ocultas` e uma lista com o tamanho de cada camada oculta.

    Lista vazia -> regressao logistica multinomial (softmax direto na entrada).
    """
    reg = regularizers.l2(l2) if l2 else None
    camadas = [layers.Input((n_entrada,))]
    for u in ocultas:
        camadas.append(layers.Dense(u, activation=ativacao, kernel_regularizer=reg))
        if dropout:
            camadas.append(layers.Dropout(dropout))
    camadas.append(layers.Dense(n_saida, activation="softmax", kernel_regularizer=reg))
    return keras.Sequential(camadas)


def compilar(modelo, lr=1e-3, perda="categorical_crossentropy"):
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                   loss=perda, metrics=["accuracy"])
    return modelo


def treinar(modelo, Xtr, ytr, Xva, yva, epocas=200, paciencia=20,
            batch=32, pesos=None, verbose=0):
    parada = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=paciencia, restore_best_weights=True)
    hist = modelo.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epocas,
                      batch_size=batch, callbacks=[parada], class_weight=pesos,
                      verbose=verbose, shuffle=True)
    return hist


def pesos_balanceados(y_lab, classes):
    """class_weight no formato que o Keras espera (indice da classe -> peso)."""
    n = len(y_lab)
    return {i: n / (len(classes) * max((y_lab == c).sum(), 1))
            for i, c in enumerate(classes)}


def semear(s):
    keras.utils.set_random_seed(int(s))


def prever_probabilidades(modelo, X):
    """Chamada direta do modelo: evita o retracing do grafo que predict() causa
    quando e chamado muitas vezes com formatos diferentes."""
    return np.asarray(modelo(X, training=False))


def prever_rotulos(modelo, X, classes):
    return np.asarray(classes)[prever_probabilidades(modelo, X).argmax(axis=1)]


def n_parametros(ocultas, n_entrada, n_saida):
    total, ant = 0, n_entrada
    for u in ocultas:
        total += ant * u + u
        ant = u
    return total + ant * n_saida + n_saida
