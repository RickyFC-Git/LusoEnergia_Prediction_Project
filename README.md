# LusoEnergia · Projeto Final de Análise de Dados

Grupo: Salvador Franco Sequeira (53912) e Ricardo Costa (53732).
Seed = 53912 + 53732 = 107644, janela de análise de 01/02/2008 a 31/07/2009 (18 meses, fim exclusivo em 01/08/2009).

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `dados/` | dados brutos do UCI («Individual Household Electric Power Consumption»), nunca alterados |
| `src/dados.py` | carregamento, validação (asserts), janela do grupo, lacunas e consumo diário |
| `src/sumario.py` | sumário estatístico, outliers (IQR e z robusto), corridas coladas e versão tratada dos dados |
| `src/perfis.py` | estação do ano, tipo de dia e matriz de perfis diários (24 h) |
| `src/previsao.py` | agregados diários e variáveis candidatas da Parte III, com o teste anti-fuga |
| `src/ausencias.py` | pergunta livre: rótulo de ausência (submedições), alarmes por limiar e EWMA, precisão, recall e atraso |
| `src/fluxo.py` | estatísticas em fluxo da Parte IV: Welford, janela deslizante, EWMA, alarmes e agregação |
| `01_fundacao.ipynb` | Parte I: carregamento e tipagem (1.1), auditoria de qualidade (1.2) e sumário estatístico (1.3) |
| `02_compreender.ipynb` | Parte II: sazonalidade e padrão intrigante (2.1), PCA, t-SNE e UMAP (2.2), pergunta livre e plano das Partes III e IV |
| `03_antecipar.ipynb` | Parte III: variáveis sem fuga (3.1), seleção comparada com validação temporal (3.2) |
| `04_monitorizar.ipynb` | Parte IV: replay do fluxo (4.1), ADWIN, alarmes e recomendação operacional (4.2) |
| `05_ausencias.ipynb` | pergunta livre: deteção automática de ausências só com o consumo global |
| `app/` | dashboard interativo (Dash + Plotly): `app.py` e o estilo em `assets/estilo.css` |
| `06_relatorio.ipynb` | figura-síntese e relatório executivo (Parte V) |
| `relatorio/` | relatório executivo em PDF (e a versão HTML de onde é gerado) e figura-síntese |

## Dados

O ficheiro de dados não está no repositório (127 MB, acima do limite do GitHub). Descarregar o dataset «Individual Household Electric Power Consumption» do UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) e colocá-lo em:

```
dados/individual+household+electric+power+consumption/household_power_consumption.csv
```

## Como correr

Python 3.12 ou 3.13, num ambiente virtual próprio do projeto (a partir da raiz do repositório):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; em macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name lusoenergia
```

Abrir os notebooks a partir da raiz do repositório (para o `import src` funcionar), por ordem, e fazer Restart & Run All. No VS Code, escolher o kernel `.venv` (no Jupyter, `lusoenergia`).

## Dashboard

A partir da raiz do repositório, com o ambiente ativo:

```bash
python app/app.py
```

Abrir http://127.0.0.1:8050 no navegador. O arranque demora cerca de um minuto (leitura dos dados e treino dos modelos, uma única vez); depois a navegação é imediata. Quatro páginas: visão geral (indicadores, consumo diário, calendário do consumo e faltas por mês), padrões (variável, granularidade e período, perfil semanal e PCA com a data de cada dia ao passar o rato), previsão (previsto contra real, erro por mês e variáveis do Lasso) e monitorização, em modo de sala de controlo (janela e limiar do alarme z com o efeito no número de alarmes, reprodução de um dia com EWMA, janela e Welford, e alarme de sensor parado).

## Declaração de uso de IA

Claude (Anthropic) foi usado como assistente em todo o projeto: estrutura dos notebooks e de `src/`, código das Partes I a IV, da pergunta livre e do dashboard, e rascunhos dos textos de interpretação. O grupo correu todos os notebooks de ponta a ponta, verificou os números e as figuras e reviu as interpretações. (Rever esta declaração antes da entrega, para refletir o que cada elemento fez de facto.)
