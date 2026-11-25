import holidays
import numpy as np
import pandas as pd

LIMIAR_AUSENCIA = 10          # kWh: abaixo disto o dia conta como ausência (ver 1.3)
COBERTURA_MIN = 0.9           # mesma regra de consumo_diario()


def tabela_diaria(minutos):
    """Agregados de cada dia a partir dos minutos tratados (dias com cobertura < 90 % ficam NaN).

    kWh: consumo do dia; cozinha, lavandaria, termoacumulador: energia de cada circuito (kWh);
    pico_kW: potência máxima de um minuto; hora_pico: hora com maior média;
    madrugada: energia das 0 h às 6 h (kWh); base: menor média horária (kW).
    """
    pot = minutos['Global_active_power'].astype('float64')
    sub = minutos[['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']].astype('float64')
    horaria = pot.resample('h').mean()
    perfis = horaria.groupby([horaria.index.normalize(), horaria.index.hour]).first().unstack()

    dia = pd.DataFrame({
        'kWh': pot.resample('D').mean() * 24,
        'cozinha': sub['Sub_metering_1'].resample('D').mean() * 1440 / 1000,
        'lavandaria': sub['Sub_metering_2'].resample('D').mean() * 1440 / 1000,
        'termoacumulador': sub['Sub_metering_3'].resample('D').mean() * 1440 / 1000,
        'pico_kW': pot.resample('D').max(),
        'hora_pico': perfis.fillna(-1).idxmax(axis=1).astype('float64'),
        'madrugada': perfis.loc[:, 0:5].sum(axis=1, min_count=6),
        'base': perfis.min(axis=1),
    })
    dia.index.name = 'dia'
    cobertura = pot.notna().resample('D').mean()
    dia.loc[cobertura < COBERTURA_MIN] = np.nan
    return dia


def construir_variaveis(minutos):
    """Variáveis candidatas X (uma linha por dia D) e alvo y (consumo de D, em kWh).

    Regra contra a fuga: tudo o que vem do consumo usa shift(1), ou seja, só dados até ao fim de D-1.
    O calendário de D (dia da semana, mês, feriado) é conhecido de antemão e pode usar-se.
    """
    dia = tabela_diaria(minutos)
    y = dia['kWh']
    ontem = dia.shift(1)
    idx = dia.index
    feriados = holidays.France(years=sorted(set(idx.year)))

    X = pd.DataFrame(index=idx)
    X['lag1'] = y.shift(1)
    X['lag2'] = y.shift(2)
    X['lag7'] = y.shift(7)
    X['media7'] = y.shift(1).rolling(7, min_periods=5).mean()
    X['media14'] = y.shift(1).rolling(14, min_periods=10).mean()
    X['dia_sem_sin'] = np.sin(2 * np.pi * idx.dayofweek / 7)
    X['dia_sem_cos'] = np.cos(2 * np.pi * idx.dayofweek / 7)
    X['fim_de_semana'] = (idx.dayofweek >= 5).astype(float)
    X['mes_sin'] = np.sin(2 * np.pi * (idx.month - 1) / 12)
    X['mes_cos'] = np.cos(2 * np.pi * (idx.month - 1) / 12)
    X['feriado'] = idx.isin(pd.to_datetime(list(feriados))).astype(float)
    for c in ['cozinha', 'lavandaria', 'termoacumulador', 'pico_kW', 'hora_pico', 'madrugada', 'base']:
        X[f'{c}_ontem'] = ontem[c]
    X['ausencia_ontem'] = (y.shift(1) < LIMIAR_AUSENCIA).astype(float).where(y.shift(1).notna())
    return X, y


def verificar_sem_fuga(minutos, dia):
    """Assert anti-leakage: alterar os minutos do dia D não pode mudar nenhuma variável de D (nem antes),
    mas tem de mudar as de D+1 (prova de que o teste consegue falhar)."""
    dia = pd.Timestamp(dia)
    X0, _ = construir_variaveis(minutos)
    alterado = minutos.copy()
    alterado.loc[dia:dia + pd.Timedelta('1D') - pd.Timedelta('1min')] *= 3
    X1, y1 = construir_variaveis(alterado)
    assert X0.loc[:dia].equals(X1.loc[:dia]), 'fuga: uma variável de D usa dados do próprio dia D'
    assert not X0.loc[dia + pd.Timedelta('1D')].equals(X1.loc[dia + pd.Timedelta('1D')]), 'o teste não deteta nada'
    return True
