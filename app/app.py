"""Dashboard LusoEnergia (Dash + Plotly). Correr a partir da raiz do projeto:  python app/app.py
e abrir http://127.0.0.1:8050. O arranque calcula tudo uma vez (cerca de um minuto)."""
import math
import sys
import warnings
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # para importar `src` a partir de app/
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from dash import Dash, Input, Output, dcc, html
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.dados import carregar_dados, consumo_diario, janela_do_grupo, recortar, tratar_lacunas
from src.fluxo import EWMA, AlarmeZ, JanelaDeslizante, PerfilSazonal, Welford, agregar_em_fluxo
from src.perfis import estacao_do_ano, matriz_perfis, tipo_de_dia
from src.previsao import LIMIAR_AUSENCIA, construir_variaveis
from src.sumario import corridas_constantes, dados_tratados

SEED = 53912 + 53732
DIAS = ['segunda', 'terça', 'quarta', 'quinta', 'sexta', 'sábado', 'domingo']
NOMES = {'Global_active_power': ('Potência ativa', 'kW'), 'Global_reactive_power': ('Potência reativa', 'kVAr'),
         'Voltage': ('Tensão', 'V'), 'Global_intensity': ('Intensidade', 'A'),
         'Sub_metering_1': ('Cozinha', 'Wh/min'), 'Sub_metering_2': ('Lavandaria', 'Wh/min'),
         'Sub_metering_3': ('Termoacumulador e ar condicionado', 'Wh/min')}
JANELAS = {'1 h': 4, '4 h': 16, '24 h': 96, '7 dias': 672}

# ---------------------------------------------------------------- aspeto dos gráficos (o mesmo da apresentação)
TINTA, AZUL, AMBAR, VERDE, VERMELHO, CINZA = '#1B2432', '#1F3A5F', '#D98E04', '#2A7F62', '#B23A48', '#8A93A0'
COR_ESTACAO = {'inverno': '#1F3A5F', 'primavera': '#2A7F62', 'verão': '#D98E04', 'outono': '#8C5A3C'}
pio.templates['claro'] = go.layout.Template(layout=dict(
    font=dict(family='Public Sans, Arial, sans-serif', size=13, color=TINTA), separators=', ',
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', colorway=[AZUL, AMBAR, VERDE, VERMELHO, CINZA],
    xaxis=dict(gridcolor='#E6E9EE', linecolor='#C7CED8', zeroline=False, ticks='outside', tickcolor='#C7CED8'),
    yaxis=dict(gridcolor='#E6E9EE', zeroline=False, rangemode='tozero'),
    title=dict(font=dict(size=15), x=0, xanchor='left'), margin=dict(l=56, r=20, t=56, b=44),
    legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='right', x=1, bgcolor='rgba(0,0,0,0)'),
    hoverlabel=dict(font=dict(family='Public Sans, Arial'))))
pio.templates['escuro'] = go.layout.Template(pio.templates['claro'])
pio.templates['escuro'].layout.update(font=dict(color='#DCE3EC'), xaxis=dict(gridcolor='#24344C', linecolor='#3A4D69', tickcolor='#3A4D69'),
                                      yaxis=dict(gridcolor='#24344C'))
pio.templates.default = 'claro'


def pt(x, casas=1):
    """Número com vírgula decimal e espaço nos milhares."""
    return f'{x:,.{casas}f}'.replace(',', ' ').replace('.', ',')


# ---------------------------------------------------------------- dados (calculados uma vez, no arranque)
print('A carregar os dados e a treinar os modelos (cerca de um minuto)...')
BRUTO = recortar(carregar_dados(), janela_do_grupo(SEED))
TRATADO = dados_tratados(BRUTO)
KWH = consumo_diario(TRATADO)['kWh']
FLUXO = tratar_lacunas(BRUTO, 10)['Global_active_power'].astype('float64')     # o que o contador envia (Parte IV)
AGREGADOS = list(agregar_em_fluxo(FLUXO.items(), 15))
BLOCOS = dict(AGREGADOS)
_perfil = PerfilSazonal()
RESIDUOS = [(i, _perfil.residuo(i, v)) for i, v in AGREGADOS]
N_DIAS = len(FLUXO) / 1440
PARADOS = corridas_constantes(FLUXO.to_frame().join(BRUTO.drop(columns='Global_active_power')))


def _pca():
    perfis = matriz_perfis(TRATADO['Global_active_power'])
    z = StandardScaler().fit_transform(perfis)
    pca = PCA(n_components=2).fit(z)
    pcs = pd.DataFrame(pca.transform(z), index=perfis.index, columns=['PC1', 'PC2'])
    pcs['estação'] = estacao_do_ano(pcs.index)
    pcs['tipo de dia'] = tipo_de_dia(pcs.index)
    pcs['kWh'] = KWH.reindex(pcs.index)
    pcs['regime'] = np.where(pcs['kWh'] < LIMIAR_AUSENCIA, 'ausência (< 10 kWh)', 'dia normal')
    return pcs, pca.explained_variance_ratio_


def _previsoes():
    X, y = construir_variaveis(TRATADO)
    d = X.join(y.rename('y')).dropna()
    Xd, yd = d.drop(columns='y'), d['y']
    modelos = {'Lasso': Pipeline([('esc', StandardScaler()),
                                  ('sel', SelectFromModel(LassoCV(cv=TimeSeriesSplit(3), max_iter=10000))),
                                  ('lr', LinearRegression())]),
               'Todas as variáveis': Pipeline([('esc', StandardScaler()), ('lr', LinearRegression())])}
    partes = []
    for i_tr, i_te in TimeSeriesSplit(5).split(Xd):
        p = pd.DataFrame({'Real': yd.iloc[i_te], 'Persistência': Xd.iloc[i_te]['lag1'],
                          'Semana anterior': Xd.iloc[i_te]['lag7']})
        for nome, m in modelos.items():
            p[nome] = m.fit(Xd.iloc[i_tr], yd.iloc[i_tr]).predict(Xd.iloc[i_te])
        partes.append(p)
    final = modelos['Lasso'].fit(Xd, yd)                     # só para mostrar que variáveis escolhe com todos os dias
    coef = pd.Series(final.named_steps['lr'].coef_, index=Xd.columns[final.named_steps['sel'].get_support()])
    return pd.concat(partes), coef.sort_values()


PCS, VAR_EXP = _pca()
PREV, COEF = _previsoes()
MODELOS = ['Lasso', 'Todas as variáveis', 'Persistência', 'Semana anterior']
COR_MODELO = {'Lasso': '#2F6DB5', 'Todas as variáveis': VERDE, 'Persistência': AMBAR, 'Semana anterior': CINZA}
print('Pronto: http://127.0.0.1:8050')


@lru_cache(maxsize=64)
def alarmes(janela, limiar, residuo):
    """Alarme z em fluxo sobre os agregados de 15 min (Parte IV). Em cache por configuração."""
    alarme, saida = AlarmeZ(janela, limiar), []
    for instante, v in (RESIDUOS if residuo else AGREGADOS):
        if math.isnan(v):
            continue
        z, dispara = alarme.atualizar(v)
        if dispara:
            saida.append((instante, v, z))
    return pd.DataFrame(saida, columns=['instante', 'valor', 'z']).set_index('instante')


# ---------------------------------------------------------------- peças de interface
def cabecalho(numero, titulo, texto):
    return html.Header(className='cabecalho', children=[
        html.P(numero, className='cabecalho-num'), html.H1(titulo), html.P(texto, className='cabecalho-texto')])


def kpi(rotulo, valor, unidade, nota=None):
    return html.Div(className='kpi', children=[
        html.P(rotulo, className='kpi-rotulo'),
        html.P([html.Span(valor, className='kpi-valor'), html.Span(unidade, className='kpi-unidade')]),
        html.P(nota or '', className='kpi-nota')])


def cartao(titulo, filho, nota=None, classe=''):
    return html.Section(className=f'cartao {classe}', children=[
        html.H2(titulo, className='cartao-titulo'), filho] + ([html.P(nota, className='cartao-nota')] if nota else []))


def grafico(id_=None, figura=None, altura=360):
    props = dict(config={'displaylogo': False, 'modeBarButtonsToRemove': ['lasso2d', 'select2d']},
                 style={'height': f'{altura}px'})
    return dcc.Graph(id=id_, figure=figura, **props) if id_ else dcc.Graph(figure=figura, **props)


def tabela(df, alinhar_direita=()):
    cab = html.Tr([html.Th(c, className='num' if c in alinhar_direita else '') for c in df.columns])
    linhas = [html.Tr([html.Td(v, className='num' if c in alinhar_direita else '') for c, v in r.items()]) for _, r in df.iterrows()]
    return html.Table(className='tabela', children=[html.Thead(cab), html.Tbody(linhas)])


def periodo(id_, inicio, fim):
    return dcc.DatePickerRange(id=id_, min_date_allowed=inicio, max_date_allowed=fim, start_date=inicio, end_date=fim,
                               display_format='DD/MM/YYYY', first_day_of_week=1, className='datas')


# ---------------------------------------------------------------- 01 visão geral
def fig_consumo():
    nivel = KWH.rolling(28, center=True, min_periods=14).median()
    aus = KWH[KWH < LIMIAR_AUSENCIA]
    f = go.Figure()
    f.add_scatter(x=KWH.index, y=KWH, mode='lines', line=dict(color='#A9B4C2', width=1), name='consumo diário',
                  hovertemplate='%{y:.1f} kWh<extra>consumo</extra>')
    f.add_scatter(x=nivel.index, y=nivel, mode='lines', line=dict(color=AZUL, width=3), name='nível (mediana de 4 semanas)',
                  hovertemplate='%{y:.1f} kWh<extra>nível</extra>')
    f.add_scatter(x=aus.index, y=aus, mode='markers', marker=dict(color=VERMELHO, size=6), name='ausência (< 10 kWh)',
                  hovertemplate='%{y:.1f} kWh<extra>ausência</extra>')
    f.update_layout(yaxis_title='kWh por dia', hovermode='x unified')
    f.update_xaxes(tickformat='%m/%Y', hoverformat='%d/%m/%Y')
    return f


def fig_calendario():
    d = KWH.to_frame('kWh')
    d['semana'] = d.index - pd.to_timedelta(d.index.dayofweek, unit='D')
    d['dia'] = d.index.dayofweek
    z = d.pivot(index='dia', columns='semana', values='kWh')
    texto = [[f'{(c + pd.Timedelta(days=r)):%d/%m/%Y}' for c in z.columns] for r in z.index]
    f = go.Figure(go.Heatmap(z=z.values, x=z.columns, y=[DIAS[i] for i in z.index], text=texto, xgap=2, ygap=2,
                             colorscale=[[0, '#E9B48F'], [0.2, '#F3F0EA'], [0.55, '#9DB2CC'], [1, AZUL]], zmin=0, zmax=50,
                             colorbar=dict(title='kWh', thickness=10, len=0.9),
                             hovertemplate='%{text} (%{y}): %{z:.1f} kWh<extra></extra>'))
    f.update_yaxes(autorange='reversed', rangemode='normal', showgrid=False)
    f.update_xaxes(tickformat='%m/%Y', showgrid=False, ticks='')
    f.update_layout(margin=dict(l=72, r=20, t=16, b=36))
    return f


def fig_faltas():
    m = BRUTO['Global_active_power'].isna().groupby(BRUTO.index.to_period('M')).mean() * 100
    x = m.index.to_timestamp()
    f = go.Figure(go.Bar(x=x, y=m.values, marker_color=[VERMELHO if v > 1 else '#B9C3D0' for v in m.values],
                         hovertemplate='%{x|%m/%Y}: %{y:.2f} % sem leitura<extra></extra>'))
    f.update_xaxes(tickformat='%m/%Y', dtick='M3', tickangle=0)
    f.update_layout(yaxis_title='% de minutos sem leitura', margin=dict(l=56, r=20, t=16, b=44))
    f.add_annotation(x=x[m.values.argmax()], y=m.max(), text='falha de 2,3 dias<br>(13 a 15/06/2009)', showarrow=True,
                     ax=-90, ay=10, font=dict(size=12))
    return f


def pagina_geral():
    falta = 100 * BRUTO['Global_active_power'].isna().mean()
    return [
        cabecalho('01 · Visão geral', 'A estação define o nível; as ausências definem o mínimo',
                  'Uma habitação, 787 680 leituras ao minuto. Inverno perto de 31 kWh por dia, verão perto de 19, '
                  'e 25 dias de férias em agosto de 2008 com a casa vazia.'),
        html.Div(className='kpis', children=[
            kpi('Consumo médio diário', pt(KWH.mean()), 'kWh', f'{int(KWH.notna().sum())} dias válidos de {len(KWH)}'),
            kpi('Leituras em falta', pt(falta, 2), '%', 'sempre a linha inteira'),
            kpi('Dias sem leituras suficientes', str(int(KWH.isna().sum())), 'dias', 'menos de 90 % dos minutos'),
            kpi('Dias de ausência', str(int((KWH < LIMIAR_AUSENCIA).sum())), 'dias', 'abaixo de 10 kWh, em 9 períodos')]),
        cartao('Consumo diário', grafico(figura=fig_consumo(), altura=380)),
        html.Div(className='grelha-2', children=[
            cartao('Calendário do consumo: cada quadrado é um dia', grafico(figura=fig_calendario(), altura=300),
                   'Os tons claros de agosto de 2008 são as férias; os escuros, os fins de semana de inverno.'),
            cartao('Leituras em falta por mês', grafico(figura=fig_faltas(), altura=300),
                   'Uma única falha longa vale 94 % de tudo o que falta.')])]


# ---------------------------------------------------------------- 02 padrões
def pagina_padroes():
    inicio, fim = KWH.index[0].date(), KWH.index[-1].date()
    return [
        cabecalho('02 · Padrões', 'A forma do dia repete-se; o que muda é o nível',
                  'Escolha a variável, a granularidade e o período. A PCA resume cada dia (24 horas) em dois números.'),
        html.Div(className='controlos', children=[
            html.Div([html.Label('Variável'), dcc.Dropdown(id='p-var', value='Global_active_power', clearable=False,
                      options=[{'label': f'{n} ({u})', 'value': v} for v, (n, u) in NOMES.items()])], className='ctl ctl-larga'),
            html.Div([html.Label('Granularidade'), dcc.RadioItems(id='p-gran', value='dia', inline=True, className='segmentos',
                      options=['hora', 'dia', 'semana', 'mês'])], className='ctl'),
            html.Div([html.Label('Período'), periodo('p-per', inicio, fim)], className='ctl')]),
        cartao('Evolução no período', grafico('p-serie', altura=330)),
        html.Div(className='grelha-2', children=[
            cartao('Perfil semanal: média por hora e dia da semana', grafico('p-pivot', altura=460)),
            cartao('Perfis diários no plano das duas primeiras componentes', html.Div([
                dcc.RadioItems(id='p-cor', value='estação', inline=True, className='segmentos',
                               options=['estação', 'tipo de dia', 'regime']),
                grafico('p-pca', altura=420)]),
                f'PC1 ({VAR_EXP[0]:.0%}) é o nível geral de consumo; PC2 ({VAR_EXP[1]:.0%}) contrasta a madrugada com o resto do dia. '
                'Passe o rato para ver a data de cada dia.')])]


def registar_padroes(app):
    @app.callback(Output('p-serie', 'figure'), Output('p-pivot', 'figure'),
                  Input('p-var', 'value'), Input('p-gran', 'value'), Input('p-per', 'start_date'), Input('p-per', 'end_date'))
    def serie(var, gran, ini, fim):
        nome, un = NOMES[var]
        parte = TRATADO[var][ini:pd.Timestamp(fim) + pd.Timedelta('1D')].astype('float64')
        s = parte.resample({'hora': 'h', 'dia': 'D', 'semana': 'W', 'mês': 'MS'}[gran]).mean()
        f1 = go.Figure(go.Scatter(x=s.index, y=s.values, mode='lines', line=dict(color=AZUL, width=1.4),
                                  hovertemplate='%{x|%d/%m/%Y %H:%M}: %{y:.2f} ' + un + '<extra></extra>'))
        f1.update_layout(yaxis_title=f'{nome} ({un}), média por {gran}')
        if var == 'Voltage':
            f1.update_yaxes(rangemode='normal')
        f1.update_xaxes(tickformat='%m/%Y')
        piv = parte.groupby([parte.index.hour, parte.index.dayofweek]).mean().unstack()
        f2 = go.Figure(go.Heatmap(z=piv.values, x=[DIAS[i] for i in piv.columns], y=[f'{h} h' for h in piv.index],
                                  colorscale='Blues', texttemplate='%{z:.2f}', textfont=dict(size=10),
                                  colorbar=dict(title=un, thickness=10),
                                  hovertemplate='%{x}, %{y}: %{z:.2f} ' + un + '<extra></extra>'))
        f2.update_yaxes(autorange='reversed', rangemode='normal', showgrid=False)
        f2.update_xaxes(showgrid=False, side='top', ticks='')
        f2.update_layout(margin=dict(l=56, r=20, t=40, b=16))
        return f1, f2

    @app.callback(Output('p-pca', 'figure'), Input('p-cor', 'value'), Input('p-per', 'start_date'), Input('p-per', 'end_date'))
    def pca(cor, ini, fim):
        p = PCS[(PCS.index >= pd.Timestamp(ini)) & (PCS.index <= pd.Timestamp(fim))]
        cores = {'estação': COR_ESTACAO, 'tipo de dia': {'dia útil': AZUL, 'fim de semana': AMBAR},
                 'regime': {'dia normal': '#A9B4C2', 'ausência (< 10 kWh)': VERMELHO}}[cor]
        f = go.Figure()
        for grupo, c in cores.items():
            g = p[p[cor] == grupo]
            f.add_scatter(x=g['PC1'], y=g['PC2'], mode='markers', name=grupo, marker=dict(color=c, size=7, opacity=0.75),
                          customdata=np.stack([g.index.strftime('%d/%m/%Y'), [DIAS[d] for d in g.index.dayofweek],
                                               g['kWh'].round(1).astype(str)], axis=1),
                          hovertemplate='%{customdata[0]} (%{customdata[1]})<br>%{customdata[2]} kWh<extra></extra>')
        f.update_xaxes(title=f'PC1 ({VAR_EXP[0]:.0%}): nível geral', zeroline=True, zerolinecolor='#C7CED8')
        f.update_yaxes(title=f'PC2 ({VAR_EXP[1]:.0%}): madrugada', rangemode='normal', zeroline=True, zerolinecolor='#C7CED8')
        f.update_layout(margin=dict(l=56, r=20, t=36, b=44))
        return f


# ---------------------------------------------------------------- 03 previsão
def fig_coef():
    f = go.Figure(go.Bar(x=COEF.values, y=COEF.index, orientation='h',
                         marker_color=[AZUL if v > 0 else AMBAR for v in COEF.values],
                         hovertemplate='%{y}: %{x:.2f}<extra></extra>'))
    f.update_layout(margin=dict(l=170, r=20, t=16, b=44), xaxis_title='coeficiente (kWh por desvio-padrão)')
    f.update_yaxes(rangemode='normal', showgrid=False, tickmode='array', tickvals=list(COEF.index), tickfont=dict(size=11))
    return f


def pagina_previsao():
    inicio, fim = PREV.index[0].date(), PREV.index[-1].date()
    return [
        cabecalho('03 · Previsão', 'Prever amanhã é sobretudo olhar para hoje',
                  'Consumo do dia seguinte, previsto só com informação até à véspera e validado no tempo (5 folds): '
                  'só se mostram dias que o modelo nunca viu.'),
        html.Div(className='controlos', children=[
            html.Div([html.Label('Modelos'), dcc.Checklist(id='v-mod', value=['Lasso', 'Persistência'], inline=True,
                      className='segmentos', options=MODELOS)], className='ctl ctl-larga'),
            html.Div([html.Label('Período de teste'), periodo('v-per', inicio, fim)], className='ctl')]),
        html.Div(id='v-kpis', className='kpis'),
        cartao('Previsto contra real (fora da amostra)', grafico('v-serie', altura=380)),
        html.Div(className='grelha-2', children=[
            cartao('Erro absoluto médio por mês', grafico('v-mes', altura=340)),
            cartao('Variáveis escolhidas pelo Lasso', grafico(figura=fig_coef(), altura=340),
                   'Coeficientes sobre variáveis padronizadas, com todos os dias. Só lag1 e media7 são escolhidas '
                   'de forma consistente entre folds (notebook 03).')])]


def registar_previsao(app):
    @app.callback(Output('v-kpis', 'children'), Output('v-serie', 'figure'), Output('v-mes', 'figure'),
                  Input('v-mod', 'value'), Input('v-per', 'start_date'), Input('v-per', 'end_date'))
    def previsao(mods, ini, fim):
        mods = [m for m in MODELOS if m in (mods or [])] or ['Lasso']
        p = PREV[ini:fim]
        erro = pd.DataFrame({m: (p[m] - p['Real']).abs() for m in MODELOS})
        normal = p['Real'] >= LIMIAR_AUSENCIA
        ganho = 1 - erro['Lasso'].mean() / erro['Persistência'].mean()
        kpis = [kpi('Erro médio do Lasso', pt(erro['Lasso'].mean(), 2), 'kWh/dia', f'{len(p)} dias de teste no período'),
                kpi('Erro da persistência', pt(erro['Persistência'].mean(), 2), 'kWh/dia', 'repetir o dia anterior'),
                kpi('Ganho do Lasso', pt(100 * ganho, 0), '%', 'face à persistência'),
                kpi('Erro sem ausências', pt(erro.loc[normal, 'Lasso'].mean(), 2), 'kWh/dia',
                    f'{int((~normal).sum())} dias de ausência excluídos')]
        f1 = go.Figure()
        f1.add_scatter(x=p.index, y=p['Real'], mode='lines', name='real', line=dict(color='#9AA4B2', width=1.2),
                       hovertemplate='%{y:.1f} kWh<extra>real</extra>')
        for m in mods:
            f1.add_scatter(x=p.index, y=p[m], mode='lines', name=m.lower(), line=dict(color=COR_MODELO[m], width=1.3),
                           hovertemplate='%{y:.1f} kWh<extra>' + m.lower() + '</extra>')
        f1.update_layout(yaxis_title='kWh por dia', hovermode='x unified')
        f1.update_xaxes(tickformat='%m/%Y', hoverformat='%d/%m/%Y')
        mes = erro.groupby(erro.index.to_period('M')).mean()
        mes.index = mes.index.to_timestamp()
        f2 = go.Figure()
        for m in mods:
            f2.add_bar(x=mes.index, y=mes[m], name=m.lower(), marker_color=COR_MODELO[m],
                       hovertemplate='%{x|%m/%Y}: %{y:.2f} kWh/dia<extra>' + m.lower() + '</extra>')
        f2.update_layout(barmode='group', yaxis_title='erro absoluto médio (kWh/dia)', bargap=0.25)
        f2.update_xaxes(tickformat='%m/%Y', dtick='M2', tickangle=0)
        return kpis, f1, f2


# ---------------------------------------------------------------- 04 monitorização (sala de controlo)
def pagina_monitor():
    inicio, fim = KWH.index[0].date(), KWH.index[-1].date()
    parados = PARADOS.assign(inicio=PARADOS.inicio.dt.strftime('%d/%m/%Y %H:%M'), fim=PARADOS.fim.dt.strftime('%d/%m/%Y %H:%M'))
    return [
        cabecalho('04 · Monitorização', 'Sala de controlo: quantos alarmes aguenta um operador?',
                  'Alarme z em fluxo sobre agregados de 15 minutos: cada bloco compara-se com os anteriores, '
                  'sem ver o futuro. Mude a janela e o limiar e veja o efeito no número de alarmes.'),
        html.Div(className='controlos', children=[
            html.Div([html.Label('Janela de referência'), dcc.RadioItems(id='m-jan', value='7 dias', inline=True,
                      className='segmentos', options=list(JANELAS))], className='ctl'),
            html.Div([html.Label('Limiar |z|'), dcc.Slider(id='m-lim', min=2, max=8, step=0.5, value=5,
                      marks={v: str(v) for v in range(2, 9)}, tooltip={'placement': 'bottom'})], className='ctl ctl-larga'),
            html.Div([html.Label('Sazonalidade'), dcc.Checklist(id='m-res', value=['res'], className='segmentos',
                      options=[{'label': 'retirar (resíduo)', 'value': 'res'}])], className='ctl')]),
        html.Div(id='m-kpis', className='kpis'),
        cartao('Alarmes por dia', grafico('m-dia', altura=260)),
        html.Div(className='controlos', children=[
            html.Div([html.Label('Dia a reproduzir'), dcc.DatePickerSingle(id='m-data', date='2008-08-05', min_date_allowed=inicio,
                      max_date_allowed=fim, display_format='DD/MM/YYYY', first_day_of_week=1, className='datas')], className='ctl'),
            html.Div([html.Label('Peso da EWMA (alfa)'), dcc.Slider(id='m-alfa', min=0.01, max=0.3, step=0.01, value=0.03,
                      marks={0.01: '0,01', 0.1: '0,10', 0.2: '0,20', 0.3: '0,30'}, tooltip={'placement': 'bottom'})],
                     className='ctl ctl-larga')]),
        cartao('Reprodução minuto a minuto, com as estatísticas em fluxo', grafico('m-replay', altura=360),
               'Por omissão, 05/08/2008: a família sai para férias às 12 h. As cruzes marcam os alarmes z da configuração escolhida.'),
        cartao('Alarme de sensor parado (30 minutos ou mais com as 7 variáveis iguais)',
               tabela(parados.rename(columns={'inicio': 'início'}), alinhar_direita=('minutos',)),
               'O único defeito real da janela; recomendamos este alarme sempre ligado.')]


def registar_monitor(app):
    @app.callback(Output('m-kpis', 'children'), Output('m-dia', 'figure'),
                  Input('m-jan', 'value'), Input('m-lim', 'value'), Input('m-res', 'value'))
    def resumo(jan, lim, res):
        al = alarmes(JANELAS[jan], float(lim), bool(res))
        kpis = [kpi('Alarmes', pt(len(al), 0), 'em 18 meses'),
                kpi('Por dia', pt(len(al) / N_DIAS, 2), 'alarmes', 'o que a sala de controlo sente'),
                kpi('Dias com alarme', pt(al.index.normalize().nunique(), 0), f'de {int(N_DIAS)}'),
                kpi('Sensor parado', str(len(PARADOS)), 'alarme', 'o único defeito confirmado')]
        por_dia = al.groupby(al.index.normalize()).size().reindex(pd.date_range(KWH.index[0], KWH.index[-1]), fill_value=0)
        f = go.Figure(go.Bar(x=por_dia.index, y=por_dia.values, marker_color=AMBAR,
                             hovertemplate='%{x|%d/%m/%Y}: %{y} alarmes<extra></extra>'))
        f.update_layout(template='escuro', yaxis_title='alarmes', margin=dict(l=56, r=20, t=16, b=36))
        f.update_xaxes(tickformat='%m/%Y')
        return kpis, f

    @app.callback(Output('m-replay', 'figure'), Input('m-data', 'date'), Input('m-alfa', 'value'),
                  Input('m-jan', 'value'), Input('m-lim', 'value'), Input('m-res', 'value'))
    def replay(data, alfa, jan, lim, res):
        ini = pd.Timestamp(data)
        fim = ini + pd.Timedelta('1D')
        ewma, janela60, welford, linhas = EWMA(alfa), JanelaDeslizante(60), Welford(), []
        for t, x in FLUXO[ini - pd.Timedelta('1D'):fim].items():            # um dia de aquecimento antes
            if not math.isnan(x):
                ewma.atualizar(x)
                janela60.atualizar(x)
                welford.atualizar(x)
            linhas.append((t, x, janela60.media, ewma.valor))
        r = pd.DataFrame(linhas, columns=['t', 'leitura', 'janela', 'ewma']).set_index('t')[ini:fim]
        f = go.Figure()
        f.add_scatter(x=r.index, y=r['leitura'], mode='lines', name='leitura ao minuto', line=dict(color='#5B6B82', width=1),
                      hovertemplate='%{y:.2f} kW<extra>leitura</extra>')
        f.add_scatter(x=r.index, y=r['janela'], mode='lines', name='janela de 60 min', line=dict(color='#7FB3E6', width=2.4),
                      hovertemplate='%{y:.2f} kW<extra>janela</extra>')
        f.add_scatter(x=r.index, y=r['ewma'], mode='lines', name=f'EWMA (α = {pt(alfa, 2)})', line=dict(color=AMBAR, width=2.4),
                      hovertemplate='%{y:.2f} kW<extra>EWMA</extra>')
        al = alarmes(JANELAS[jan], float(lim), bool(res))[ini:fim]
        if len(al):
            f.add_scatter(x=al.index, y=[BLOCOS.get(i, np.nan) for i in al.index], mode='markers', name='alarme z',
                          marker=dict(symbol='x', size=12, color='#FF6B6B', line=dict(width=2)),
                          hovertemplate='alarme no bloco das %{x|%H:%M}<extra></extra>')
        f.update_layout(template='escuro', yaxis_title='kW', title=f'{DIAS[ini.dayofweek]}, {ini:%d/%m/%Y}', hovermode='x unified')
        f.update_xaxes(tickformat='%H:%M')
        return f


# ---------------------------------------------------------------- aplicação
PAGINAS = {'/': ('01', 'Visão geral', pagina_geral), '/padroes': ('02', 'Padrões', pagina_padroes),
           '/previsao': ('03', 'Previsão', pagina_previsao), '/monitorizacao': ('04', 'Monitorização', pagina_monitor)}

app = Dash(__name__, title='LusoEnergia', suppress_callback_exceptions=True,
           external_stylesheets=['https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;600;700'
                                 '&family=IBM+Plex+Mono:wght@500&display=swap'])
app.layout = html.Div(className='app', children=[
    dcc.Location(id='url'),
    html.Aside(className='lateral', children=[
        html.P('LusoEnergia', className='marca'),
        html.P('Consumo de uma habitação · UCI', className='marca-sub'),
        html.Nav(className='nav', children=[
            dcc.Link([html.Span(n, className='nav-num'), html.Span(t)], href=h, id=f'nav{n}', className='nav-item')
            for h, (n, t, _) in PAGINAS.items()]),
        html.Div(className='lateral-rodape', children=[
            html.P('Janela de 01/02/2008 a 31/07/2009'), html.P(f'Seed {SEED} · 547 dias'), html.P('Análise de Dados · UBI')])]),
    html.Main(id='conteudo', className='conteudo')])


@app.callback(Output('conteudo', 'children'), Output('conteudo', 'className'),
              *[Output(f'nav{n}', 'className') for n, _, _ in PAGINAS.values()], Input('url', 'pathname'))
def navegar(caminho):
    caminho = caminho if caminho in PAGINAS else '/'
    classes = ['nav-item nav-ativo' if h == caminho else 'nav-item' for h in PAGINAS]
    tema = 'conteudo conteudo-escuro' if caminho == '/monitorizacao' else 'conteudo'
    return PAGINAS[caminho][2](), tema, *classes


registar_padroes(app)
registar_previsao(app)
registar_monitor(app)

if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=8050)
