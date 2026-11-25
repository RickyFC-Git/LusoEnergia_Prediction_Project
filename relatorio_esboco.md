# Esboço da narrativa (Checkpoint 3)

Ensaio da narrativa do relatório executivo e da apresentação de 10 minutos. Todos os números vêm dos notebooks 01 a 04 (janela de 01/02/2008 a 31/07/2009, seed 107644). O que ainda falta fazer está marcado como **pendente**.

## Mensagem central (uma frase)

O consumo desta casa é dominado por três regimes (a rotina semanal, a estação do ano e as ausências), e um sistema da LusoEnergia ganha mais em reconhecer o regime em que a casa está do que em afinar modelos.

## Relatório executivo (estrutura obrigatória)

### O que os dados mostram

- **Qualidade.** O ficheiro é utilizável depois de três decisões: interpolar só as lacunas até 10 minutos, deixar as longas por preencher e anular uma corrida de 400 minutos com as 7 variáveis coladas (06/10/2008), que passaria por consumo real. Ficam 543 dias válidos de 547.
- **Rotina.** Dois picos nos dias úteis (7 h e 20-21 h); ao fim de semana a tarde consome 1,7 vezes mais e o consumo diário mediano é 15 % maior (28,4 contra 24,6 kWh).
- **Estação.** A forma do dia repete-se todo o ano; o que muda é o nível (perfil médio de 1,32 kW no inverno contra 0,83 kW no verão).
- **Ausências.** 41 dias abaixo de 10 kWh em 9 períodos, o maior com 25 dias seguidos em agosto de 2008 (4,8 kWh/dia). A PCA isola-os de todos os outros dias, e os dias normais formam um contínuo, sem "tipos de dia" discretos.
- **Previsão.** Com um ano de histórico, uma regressão linear prevê o consumo de amanhã com erro médio de 5,3 kWh, contra 6,1 de repetir o dia de hoje (−13 %, até −33 % nos últimos folds).
- **Monitorização.** As estatísticas em fluxo conferem com o cálculo em lote; o alarme de sensor parado apanha o único defeito confirmado; um z-score ingénuo dá 0,66 alarmes por dia e os 5 avaliados eram consumo doméstico normal.

### O que sugerem (hipóteses, não conclusões)

- A terça é um dia "de casa ocupada" e a quinta um dia de casa vazia: o excesso da terça (3,4 kWh) concentra-se entre as 11 h e as 17 h e vem do termoacumulador e da lavandaria.
- O verão de 2009 consome cerca de 4 kWh/dia menos do que o de 2008, o que pode ser uma mudança estrutural na casa.
- As falhas curtas do registador acontecem mais vezes logo a seguir a picos de carga (7 de 41 fora da janela, p = 0,014).

### O que os dados NÃO permitem concluir

- **Causas.** Não há temperatura nem dados de presença: "ondas de frio" e "alguém em casa à terça" são hipóteses coerentes, não demonstradas.
- **Tendências anuais.** Só fevereiro a julho aparecem duas vezes; agosto a janeiro só uma. Sazonalidade e tendência confundem-se.
- **Generalização a clientes.** É **uma** casa. Os padrões descrevem esta família; para a carteira da LusoEnergia são um método, não um resultado.
- **Previsão ≠ certeza.** O modelo não antecipa o primeiro dia de uma ausência e falha em meses que o treino não cobriu.

### Recomendações à LusoEnergia (uma por parte)

1. **Fundação.** Validar os dados na entrada com asserts (unidades, grelha de 1 minuto, falta "tudo ou nada") e tratar leituras repetidas como falha de equipamento, não como consumo.
2. **Compreender.** Segmentar clientes pelo nível de consumo (PC1) e pelo regime (ausência ou ocupação), não por "tipos de dia", que os dados não suportam.
3. **Antecipar.** Prever com o histórico diário total (`lag1`, `media7`), o calendário e duas medidas horárias baratas do mesmo contador; não instalar submedições para prever; exigir um ano de histórico antes de confiar no modelo.
4. **Monitorizar.** Três alarmes com papéis separados: sensor parado (sempre ligado), consumo anómalo sobre o resíduo sazonal com janela de 7 dias e |z| > 5, e ADWIN diário para mudanças de regime em relatório.

## Figura-síntese (proposta)

Uma só linha temporal do consumo diário nos 547 dias, com:

- a faixa da ausência de agosto e os outros 8 períodos de ausência sombreados;
- as 6 deteções do ADWIN diário (linhas verticais);
- o dia do sensor parado (06/10/2008) assinalado;
- a previsão do modelo sobreposta nos últimos meses.

Conta a história completa: rotina, estação, ausências, previsão e monitorização num só eixo. **Pendente:** construí-la (a figura merece uma tarde, como diz o enunciado).

## Apresentação de 10 minutos (problema → 3 descobertas → recomendações)

| Tempo | Diapositivo | Quem |
|---|---|---|
| 0:00-1:00 | Problema: a LusoEnergia quer compreender, antecipar e monitorizar; os nossos dados são uma casa, 18 meses ao minuto | a combinar |
| 1:00-2:30 | Dados hostis: o que corrigimos e porquê (sentinelas, lacunas, corrida colada de 400 min) | a combinar |
| 2:30-4:30 | **Descoberta 1:** três regimes (rotina, estação, ausência); a PCA isola as ausências | a combinar |
| 4:30-6:30 | **Descoberta 2:** prever amanhã é sobretudo "hoje + nível recente"; o modelo bate a persistência só com um ano de histórico | a combinar |
| 6:30-8:30 | **Descoberta 3:** um z-score ingénuo alarma consumo normal; separar sensor parado, anomalia e regime | a combinar |
| 8:30-9:30 | Pergunta livre: deteção automática de ausências (**pendente**) | a combinar |
| 9:30-10:00 | Recomendações e figura-síntese | a combinar |

## Pendentes até à entrega final

- [ ] **Pergunta livre**: implementar e avaliar os três detetores de ausência (rótulo pelas submedições, detetores pela potência global).
- [ ] **Parte IV**: avaliar 5 alarmes da configuração recomendada (7 dias, |z| > 5, resíduo).
- [ ] **Parte III (opcional)**: temperatura exterior como variável (bónus) e *winsorizing* das variáveis.
- [ ] **Dashboard** (plotly ou streamlit): visão geral, padrões com PCA, previsão, monitorização com controlos de janela e limiar.
- [ ] **Figura-síntese** e relatório executivo final (célula Markdown ou PDF de 3-4 páginas).
- [ ] **Declaração de uso de IA** completa (onde e para quê, em todas as partes).
- [ ] Restart & Run All de todos os notebooks num ambiente limpo.
