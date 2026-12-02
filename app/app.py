"""Dashboard LusoEnergia. Correr a partir da raiz do projeto:  streamlit run app/app.py"""
import math
import sys
import warnings
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # para importar `src` a partir de app/
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.dados import VARIAVEIS, carregar_dados, consumo_diario, janela_do_grupo, recortar, tratar_lacunas
from src.fluxo import EWMA, AlarmeZ, JanelaDeslizante, PerfilSazonal, Welford, agregar_em_fluxo
from src.perfis import estacao_do_ano, matriz_perfis, tipo_de_dia
from src.previsao import LIMIAR_AUSENCIA, construir_variaveis
from src.sumario import corridas_constantes, dados_tratados

SEED = 53912 + 53732
DIAS = ['segunda', 'terça', 'quarta', 'quinta', 'sexta', 'sábado', 'domingo']
UNIDADES = {'Global_active_power': 'kW', 'Global_reactive_power': 'kVAr', 'Voltage': 'V', 'Global_intensity': 'A',
            'Sub_metering_1': 'Wh/min', 'Sub_metering_2': 'Wh/min', 'Sub_metering_3': 'Wh/min'}

st.set_page_config(page_title='LusoEnergia', layout='wide')


# ---------------------------------------------------------------- dados (calculados uma vez)
@st.cache_resource(show_spinner='A carregar os dados…')
def dados():
    bruto = recortar(carregar_dados(), janela_do_grupo(SEED))
    tratado = dados_tratados(bruto)
    kwh = consumo_diario(tratado).iloc[:, 0]
    fluxo = tratar_lacunas(bruto, 10)['Global_active_power'].astype('float64')   # o que o contador envia (Parte IV)
    return bruto, tratado, kwh, fluxo


@st.cache_resource(show_spinner='A calcular a PCA…')
def pca_perfis(_tratado):
    perfis = matriz_perfis(_tratado['Global_active_power'])
    esc = StandardScaler().fit_transform(perfis)
    pca = PCA(n_components=3).fit(esc)
    pcs = pd.DataFrame(pca.transform(esc), index=perfis.index, columns=['PC1', 'PC2', 'PC3'])
    return pcs, pca.explained_variance_ratio_


@st.cache_resource(show_spinner='A treinar os modelos (validação temporal)…')
def previsoes(_tratado):
    X, y = construir_variaveis(_tratado)
    dd = X.join(y.rename('y')).dropna()
    Xd, yd = dd.drop(columns='y'), dd['y']
    modelos = {
        'regressão com todas as variáveis': Pipeline([('esc', StandardScaler()), ('lr', LinearRegression())]),
        'Lasso (seleção embutida)': Pipeline([('esc', StandardScaler()),
                                              ('sel', SelectFromModel(LassoCV(cv=TimeSeriesSplit(3), max_iter=10000))),
                                              ('lr', LinearRegression())]),
    }
    partes = []
    for i_tr, i_te in TimeSeriesSplit(5).split(Xd):
        p = pd.DataFrame({'real': yd.iloc[i_te], 'persistência (ontem)': Xd.iloc[i_te]['lag1'],
                          'semana anterior': Xd.iloc[i_te]['lag7']})
        for nome, m in modelos.items():
            p[nome] = m.fit(Xd.iloc[i_tr], yd.iloc[i_tr]).predict(Xd.iloc[i_te])
        partes.append(p)
    final = modelos['Lasso (seleção embutida)'].fit(Xd, yd)                    # só para ver que variáveis escolhe
    escolhidas = pd.Series(final.named_steps['lr'].coef_, index=Xd.columns[final.named_steps['sel'].get_support()])
    return pd.concat(partes), escolhidas


@st.cache_resource(show_spinner=False)
def agregados(_fluxo):
    return list(agregar_em_fluxo(_fluxo.items(), 15))


@st.cache_data(show_spinner='A correr o alarme sobre o fluxo…')
def correr_alarme(janela, limiar, sem_sazonalidade):
    _, _, _, fluxo = dados()
    valores = agregados(fluxo)
    if sem_sazonalidade:
        perfil = PerfilSazonal()
        valores = [(i, perfil.residuo(i, v)) for i, v in valores]
    alarme, saida = AlarmeZ(janela, limiar), []
    for instante, v in valores:
        if math.isnan(v):
            continue
        z, dispara = alarme.atualizar(v)
        if dispara:
            saida.append((instante, v, z))
    return pd.DataFrame(saida, columns=['instante', 'valor', 'z']).set_index('instante')


bruto, tratado, kwh, fluxo = dados()
dias_validos = kwh.dropna()

st.title('LusoEnergia · consumo de uma casa, fev 2008 a jul 2009')
st.caption(f'Janela do grupo (seed {SEED}): {kwh.index[0]:%d/%m/%Y} a {kwh.index[-1]:%d/%m/%Y}.')
t1, t2, t3, t4 = st.tabs(['Visão geral', 'Padrões', 'Previsão', 'Monitorização'])

# ---------------------------------------------------------------- 1. visão geral
with t1:
    falta = bruto['Global_active_power'].isna().mean()
    c = st.columns(4)
    c[0].metric('Consumo diário médio', f'{dias_validos.mean():.1f} kWh')
    c[1].metric('Leituras em falta (original)', f'{falta:.2%}')
    c[2].metric('Dias sem leituras suficientes', f'{int(kwh.isna().sum())}', help='Menos de 90 % dos minutos com leitura.')
    c[3].metric(f'Dias de ausência (< {LIMIAR_AUSENCIA} kWh)', f'{int((dias_validos < LIMIAR_AUSENCIA).sum())}')

    fig = go.Figure()
    fig.add_scatter(x=kwh.index, y=kwh, mode='lines', line=dict(width=1), name='kWh por dia')
    aus = kwh[kwh < LIMIAR_AUSENCIA]
    fig.add_scatter(x=aus.index, y=aus, mode='markers', marker=dict(color='crimson', size=6), name=f'< {LIMIAR_AUSENCIA} kWh (ausência)')
    fig.update_layout(title='Consumo diário: o verão e os períodos de ausência são os mais baixos',
                      yaxis_title='kWh por dia', height=380, margin=dict(t=50))
    st.plotly_chart(fig, width='stretch')

    mensal = (bruto['Global_active_power'].isna().groupby(bruto.index.to_period('M')).mean() * 100)
    mensal.index = mensal.index.astype(str)
    fig = px.bar(mensal, labels={'value': '% de minutos sem leitura', 'index': 'mês'}, title='Leituras em falta por mês')
    fig.update_layout(showlegend=False, height=300, margin=dict(t=50))
    st.plotly_chart(fig, width='stretch')

# ---------------------------------------------------------------- 2. padrões
with t2:
    c1, c2, c3 = st.columns([2, 1, 2])
    var = c1.selectbox('Variável', VARIAVEIS, format_func=lambda v: f'{v} ({UNIDADES[v]})')
    gran = c2.selectbox('Granularidade', ['hora', 'dia', 'semana', 'mês'], index=1)
    d0, d1 = c3.slider('Período', kwh.index[0].date(), kwh.index[-1].date(), (kwh.index[0].date(), kwh.index[-1].date()))
    regra = {'hora': 'h', 'dia': 'D', 'semana': 'W', 'mês': 'MS'}[gran]
    parte = tratado[var][str(d0):str(d1)].astype('float64')
    serie = parte.resample(regra).mean()
    fig = px.line(serie, labels={'value': f'{var} ({UNIDADES[var]}), média por {gran}', 'instante': ''},
                  title=f'{var}: média por {gran}')
    fig.update_layout(showlegend=False, height=340, margin=dict(t=50))
    st.plotly_chart(fig, width='stretch')

    left, right = st.columns(2)
    horaria = parte.groupby([parte.index.dayofweek.map(lambda d: DIAS[d]), parte.index.hour]).mean().unstack(0)[DIAS]
    fig = px.imshow(horaria, aspect='auto', color_continuous_scale='Viridis', origin='lower',
                    labels=dict(x='dia da semana', y='hora', color=UNIDADES[var]),
                    title='Perfil semanal (média por hora × dia da semana)')
    fig.update_layout(height=420, margin=dict(t=50))
    left.plotly_chart(fig, width='stretch')

    pcs, var_exp = pca_perfis(tratado)
    cor_por = right.radio('Cor da PCA', ['estação', 'tipo de dia', 'ausência (< 10 kWh)'], horizontal=True)
    pp = pcs.copy()
    pp['data'] = pp.index.strftime('%d/%m/%Y') + ' (' + pd.Series(pp.index.dayofweek, index=pp.index).map(lambda d: DIAS[d]) + ')'
    pp['estação'] = estacao_do_ano(pp.index)
    pp['tipo de dia'] = tipo_de_dia(pp.index)
    pp['kWh'] = kwh.reindex(pp.index).round(1)
    pp['ausência (< 10 kWh)'] = np.where(pp['kWh'] < LIMIAR_AUSENCIA, 'ausência', 'dia normal')
    pp = pp[(pp.index >= pd.Timestamp(d0)) & (pp.index <= pd.Timestamp(d1))]
    fig = px.scatter(pp, x='PC1', y='PC2', color=cor_por, hover_name='data', hover_data={'kWh': True, 'PC1': ':.1f', 'PC2': ':.1f'},
                     title=f'PCA dos perfis diários (PC1 {var_exp[0]:.0%}, PC2 {var_exp[1]:.0%})')
    fig.update_layout(height=420, margin=dict(t=50))
    right.plotly_chart(fig, width='stretch')
    st.caption('A PC1 é o nível geral de consumo (verão à esquerda, inverno à direita); a PC2 contrasta a madrugada com o resto do dia. '
               'As ausências são o único grupo claramente separado.')

# ---------------------------------------------------------------- 3. previsão
with t3:
    prev, escolhidas = previsoes(tratado)
    st.markdown('**Previsão do consumo de amanhã (kWh)** com validação temporal em 5 folds: o modelo nunca vê o futuro. '
                'Só se mostram os dias de teste (a partir do primeiro fold).')
    c1, c2 = st.columns([3, 2])
    modelos_sel = c1.multiselect('Modelos', [c for c in prev.columns if c != 'real'],
                                 default=['Lasso (seleção embutida)', 'persistência (ontem)'])
    d0, d1 = c2.slider('Período de teste', prev.index[0].date(), prev.index[-1].date(),
                       (prev.index[0].date(), prev.index[-1].date()), key='per_prev')
    p = prev[str(d0):str(d1)]
    fig = go.Figure()
    fig.add_scatter(x=p.index, y=p['real'], mode='lines', name='real', line=dict(color='black', width=1.5))
    for m in modelos_sel:
        fig.add_scatter(x=p.index, y=p[m], mode='lines', name=m, line=dict(width=1.2))
    fig.update_layout(title='Previsto contra real (fora da amostra)', yaxis_title='kWh por dia', height=380, margin=dict(t=50))
    st.plotly_chart(fig, width='stretch')

    left, right = st.columns(2)
    todas = [c for c in prev.columns if c != 'real']
    erro = pd.DataFrame({m: (p[m] - p['real']).abs() for m in todas})
    mae = erro.mean().sort_values().rename('MAE (kWh/dia)').to_frame()
    mae['MAE sem ausências'] = [erro.loc[p['real'] >= LIMIAR_AUSENCIA, m].mean() for m in mae.index]
    left.markdown('**Erro absoluto médio no período**')
    left.dataframe(mae.round(2))
    por_mes = erro.groupby(erro.index.to_period('M').astype(str)).mean()[modelos_sel or todas[:1]]
    fig = px.bar(por_mes, barmode='group', labels={'value': 'MAE (kWh/dia)', 'index': 'mês', 'variable': ''}, title='Erro por mês')
    fig.update_layout(height=320, margin=dict(t=50))
    right.plotly_chart(fig, width='stretch')

    st.markdown('**Variáveis escolhidas pelo Lasso** (ajustado com todos os dias; coeficientes sobre variáveis padronizadas)')
    esc = escolhidas.sort_values()
    fig = px.bar(esc, orientation='h', labels={'value': 'coeficiente', 'index': ''})
    fig.update_layout(showlegend=False, height=max(220, 28 * len(esc)), margin=dict(t=10))
    st.plotly_chart(fig, width='stretch')
    st.caption('Só lag1 e media7 são escolhidas de forma consistente em todos os folds (ver notebook 03).')

# ---------------------------------------------------------------- 4. monitorização
with t4:
    st.markdown('**Alarme por z-score em fluxo** sobre agregados de 15 min: cada bloco compara-se com os `janela` blocos anteriores '
                '(o próprio bloco não entra na referência).')
    c1, c2, c3 = st.columns(3)
    rotulo = c1.select_slider('Janela', ['1 h', '4 h', '24 h', '7 dias'], value='7 dias')
    janela = {'1 h': 4, '4 h': 16, '24 h': 96, '7 dias': 672}[rotulo]
    limiar = c2.slider('Limiar |z|', 2.0, 8.0, 5.0, 0.5)
    sem_saz = c3.checkbox('Tirar a sazonalidade (resíduo)', value=True)
    al = correr_alarme(janela, limiar, sem_saz)
    n_dias = len(fluxo) / 1440
    k = st.columns(3)
    k[0].metric('Alarmes', f'{len(al)}')
    k[1].metric('Alarmes por dia', f'{len(al) / n_dias:.2f}')
    k[2].metric('Dias com pelo menos um alarme', f'{al.index.normalize().nunique()} de {int(n_dias)}')

    por_dia = al.groupby(al.index.normalize()).size().reindex(pd.date_range(kwh.index[0], kwh.index[-1]), fill_value=0)
    fig = px.bar(por_dia, labels={'value': 'alarmes', 'index': ''}, title='Alarmes por dia')
    fig.update_layout(showlegend=False, height=260, margin=dict(t=50))
    st.plotly_chart(fig, width='stretch')

    st.markdown('**Reprodução de um dia** (minuto a minuto, com as estatísticas em fluxo)')
    c1, c2 = st.columns([1, 2])
    padrao = al.index[0].date() if len(al) else kwh.index[0].date()
    dia = c1.date_input('Dia', padrao, min_value=kwh.index[0].date(), max_value=kwh.index[-1].date())
    alfa = c2.slider('α da EWMA', 0.01, 0.5, 2 / 61, 0.01)
    ini, fim = pd.Timestamp(dia), pd.Timestamp(dia) + pd.Timedelta('1D')
    ewma, janela60, welford = EWMA(alfa), JanelaDeslizante(60), Welford()
    linhas = []
    for t, x in fluxo[ini - pd.Timedelta('1D'):fim].items():                   # 1 dia de aquecimento antes
        if not math.isnan(x):
            ewma.atualizar(x); janela60.atualizar(x); welford.atualizar(x)
        linhas.append((t, x, janela60.media, ewma.valor, welford.media))
    rep = pd.DataFrame(linhas, columns=['t', 'leitura', 'janela 60 min', 'EWMA', 'média (Welford)']).set_index('t')[ini:fim]
    fig = go.Figure()
    fig.add_scatter(x=rep.index, y=rep['leitura'], mode='lines', name='leitura ao minuto', line=dict(color='lightgrey', width=1))
    for col, cor in [('janela 60 min', 'royalblue'), ('EWMA', 'crimson')]:
        fig.add_scatter(x=rep.index, y=rep[col], mode='lines', name=col, line=dict(color=cor, width=2))
    dd = al[ini:fim]
    if len(dd):
        fig.add_scatter(x=dd.index, y=fluxo.resample('15min').mean().reindex(dd.index), mode='markers',
                        marker=dict(color='black', size=10, symbol='x'), name='alarme z (início do bloco)')
    fig.update_layout(title=f'{DIAS[ini.dayofweek]} {ini:%d/%m/%Y}', yaxis_title='kW', height=360, margin=dict(t=50))
    st.plotly_chart(fig, width='stretch')

    parados = corridas_constantes(fluxo.to_frame().join(bruto.drop(columns='Global_active_power')))
    st.markdown('**Alarme de sensor parado** (30 minutos ou mais com as 7 variáveis exatamente iguais)')
    if len(parados):
        st.dataframe(parados.assign(inicio=parados.inicio.dt.strftime('%d/%m/%Y %H:%M'), fim=parados.fim.dt.strftime('%d/%m/%Y %H:%M')),
                     hide_index=True)
    else:
        st.write('Nenhuma corrida encontrada.')
    st.caption('Recomendação (notebook 04): o alarme de sensor parado fica sempre ligado; o z-score é só informativo, porque os alarmes '
               'sorteados eram consumo normal; o ADWIN diário serve para mudanças de regime.')
