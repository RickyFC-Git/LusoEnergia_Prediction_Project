"""Estatísticas em fluxo: cada classe recebe um valor de cada vez e nunca vê o array completo."""
import math
from collections import deque

import pandas as pd


class Welford:
    """Média e variância globais, atualizadas valor a valor (algoritmo de Welford, estável numericamente)."""

    def __init__(self):
        self.n = 0
        self.media = 0.0
        self._m2 = 0.0

    def atualizar(self, x):
        self.n += 1
        delta = x - self.media
        self.media += delta / self.n
        self._m2 += delta * (x - self.media)

    @property
    def variancia(self):
        return self._m2 / (self.n - 1) if self.n > 1 else math.nan


class JanelaDeslizante:
    """Média e desvio-padrão dos últimos `tamanho` valores, em O(1) por valor (somas correntes)."""

    def __init__(self, tamanho):
        self.tamanho = tamanho
        self.valores = deque()
        self.soma = 0.0
        self.soma2 = 0.0

    def atualizar(self, x):
        self.valores.append(x)
        self.soma += x
        self.soma2 += x * x
        if len(self.valores) > self.tamanho:
            velho = self.valores.popleft()
            self.soma -= velho
            self.soma2 -= velho * velho

    @property
    def cheia(self):
        return len(self.valores) == self.tamanho

    @property
    def media(self):
        return self.soma / len(self.valores) if self.valores else math.nan

    @property
    def desvio(self):
        n = len(self.valores)
        if n < 2:
            return math.nan
        return math.sqrt(max(0.0, (self.soma2 - n * self.media ** 2) / (n - 1)))


class EWMA:
    """Média móvel exponencial: m = alfa·x + (1 − alfa)·m. Peso dos valores antigos decai geometricamente."""

    def __init__(self, alfa):
        self.alfa = alfa
        self.valor = math.nan

    def atualizar(self, x):
        self.valor = x if math.isnan(self.valor) else self.alfa * x + (1 - self.alfa) * self.valor


class AlarmeZ:
    """z-score de cada valor face à janela dos `janela` valores ANTERIORES; alarme se |z| > limiar."""

    def __init__(self, janela, limiar):
        self.limiar = limiar
        self.passado = JanelaDeslizante(janela)

    def atualizar(self, x):
        z = math.nan
        if self.passado.cheia and self.passado.desvio > 0:
            z = (x - self.passado.media) / self.passado.desvio
        self.passado.atualizar(x)
        return z, (not math.isnan(z)) and abs(z) > self.limiar


class SensorParado:
    """Conta leituras seguidas exatamente iguais; alarme quando chegam a `minimo` (ver 1.3d)."""

    def __init__(self, minimo=30):
        self.minimo = minimo
        self.anterior = None
        self.corrida = 0

    def atualizar(self, x):
        self.corrida = self.corrida + 1 if x == self.anterior else 1
        self.anterior = x
        return self.corrida == self.minimo


class PerfilSazonal:
    """Média corrente por posição na semana (dia da semana × quarto de hora), para tirar a sazonalidade
    em fluxo: devolve o resíduo x − média da posição ANTES de a atualizar."""

    def __init__(self):
        self.posicoes = {}

    def residuo(self, instante, x):
        chave = (instante.dayofweek, instante.hour, instante.minute // 15)
        w = self.posicoes.setdefault(chave, Welford())
        r = x - w.media if w.n >= 2 else math.nan
        w.atualizar(x)
        return r


def agregar_em_fluxo(leituras, minutos=15):
    """Recebe (instante, valor) minuto a minuto e emite (início do bloco, média do bloco) quando o bloco
    fecha. Ignora NaN; um bloco sem leituras não é emitido."""
    passo = minutos * 60 * 10**9                       # duração do bloco em nanossegundos
    bloco, soma, n = None, 0.0, 0
    for instante, x in leituras:
        inicio = instante.value // passo
        if bloco is not None and inicio != bloco:
            if n:
                yield pd.Timestamp(bloco * passo), soma / n
            soma, n = 0.0, 0
        bloco = inicio
        if not math.isnan(x):
            soma += x
            n += 1
    if bloco is not None and n:
        yield pd.Timestamp(bloco * passo), soma / n
