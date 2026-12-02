"""Pergunta livre: deteção de períodos de ausência a partir do consumo global."""
import numpy as np
import pandas as pd

from src.fluxo import EWMA
from src.sumario import eventos


def rotulo_ausencia(tratado, kwh, dias_min=2, max_cozinha=0, max_lavandaria=5):
    """Rótulo construído SÓ com as submedições (os detetores nunca as veem).

    Dia inativo: cozinha sempre a 0 e lavandaria no máximo ao nível do frigorífico (< 5 Wh/min).
    Ausência: `dias_min` ou mais dias inativos seguidos (um período, não um dia calmo).
    Devolve (ausencia, calmo, avaliavel): `calmo` são os dias inativos isolados (ambíguos, fora da avaliação).
    """
    sub1 = tratado['Sub_metering_1'].resample('D').max()
    sub2 = tratado['Sub_metering_2'].resample('D').max()
    valido = kwh.notna()
    inativo = (sub1 <= max_cozinha) & (sub2 < max_lavandaria) & valido
    bloco = (inativo != inativo.shift()).cumsum()
    tamanho = inativo.groupby(bloco).transform('size')
    ausencia = inativo & (tamanho >= dias_min)
    calmo = inativo & ~ausencia
    return ausencia, calmo, valido & ~calmo


def alarme_limiar(valores, limiar):
    """Alarme de um dia: valor abaixo do limiar. NaN nunca dispara."""
    return (valores < limiar).fillna(False)


def alarme_ewma(kwh, alfa, limiar):
    """Detetor em fluxo: EWMA do consumo diário, um dia de cada vez; alarme se a EWMA < limiar."""
    ewma, saida = EWMA(alfa), []
    for x in kwh:
        if not np.isnan(x):
            ewma.atualizar(x)
        saida.append(ewma.valor < limiar)
    return pd.Series(saida, index=kwh.index)


def avaliar(alarme, ausencia, avaliavel):
    """Precisão e recall por dia, só nos dias avaliáveis; n.º de eventos de falso alarme."""
    a = alarme & avaliavel
    tp, fp = int((a & ausencia).sum()), int((a & ~ausencia).sum())
    fn = int((~alarme & ausencia & avaliavel).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    falsos = len(eventos(a & ~ausencia, '1D')) if fp else 0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precisao': prec, 'recall': rec, 'f1': f1, 'eventos_falsos': falsos}


def atrasos(alarme, ausencia, janela):
    """Atraso por período de ausência dentro de `janela` (máscara de dias): dias entre o início
    do período e o primeiro alarme dentro dele. NaN = o período passou sem alarme."""
    periodos = eventos(ausencia & janela, '1D')
    linhas = []
    for _, p in periodos.iterrows():
        dentro = alarme[p.inicio:p.fim]
        primeiro = dentro.index[dentro.to_numpy()].min() if dentro.any() else pd.NaT
        linhas.append({'inicio': p.inicio, 'dias': int(p.n_true),
                       'atraso_dias': (primeiro - p.inicio).days if pd.notna(primeiro) else np.nan})
    return pd.DataFrame(linhas)
