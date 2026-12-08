# ⛏️ DM Studio: ciência de dados e data mining

Aplicação web em Python (Streamlit) na linha do PM Studio: carregar dados, escolher a pergunta, comparar modelos, ler gráficos já interpretados e exportar relatórios. Interface em português e inglês, com agente IA (Claude) opcional.

## O que inclui

| Secção | Páginas |
|---|---|
| Projeto | Início e dados (CSV, Excel, JSON, Parquet, introdução manual, 16 bases de demonstração, templates), assistente «Que análise devo usar?», Agente IA |
| 1 · Compreender e preparar | Exploração e qualidade, construtor de gráficos, 16 operações de preparação com receita repetível, seleção de variáveis |
| 2 · Prever | Classificação (18 modelos + referência), Regressão (23 modelos + referência), Explicar e prever (Shapley, simulação, auditoria por grupo, novos dados), Séries temporais (13 métodos), Sobrevivência |
| 3 · Descobrir padrões | Clusters (15), Redução de dimensão (12), Associação e sequências, Anomalias (10), Texto, Recomendação, RFM/coortes/ABC, Redes |
| 4 · Testar e decidir | Testes de hipóteses e A/B, Regressão explicativa, Inferência causal, Semissupervisionada, Bandits |
| 5 · Comunicar | Relatório em Word, PDF, HTML e Excel; histórico com comparação no tempo |
| 6 · Aprender | Biblioteca com 124 fichas (o que é, quando usar, cuidados, fórmula, referência) e glossário |

Cada análise traz indicadores com legenda, conclusões, avisos, próximos passos e, em cada gráfico, **O que mostra** e **Como se lê**. Esta interpretação é calculada a partir dos resultados e funciona sem IA.

## Correr no computador (VS Code)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # opcional: preencher ANTHROPIC_API_KEY
python -m streamlit run app.py
```

## Publicar no GitHub e no Render

1. Crie no GitHub um repositório vazio chamado `dm-studio` e, nesta pasta:

```bash
git init
git add .
git commit -m "DM Studio"
git branch -M main
git remote add origin https://github.com/JorgeSilva1970/dm-studio.git
git push -u origin main
```

2. No Render: **New → Blueprint** → escolha o repositório. O ficheiro `render.yaml` cria o serviço web e a base PostgreSQL. Se o seu plano não permitir mais uma base gratuita, crie antes um **Web Service** com os mesmos comandos e indique em `DATABASE_URL` uma base que já tenha. As tabelas chamam-se `conjuntos` e `analises`.
3. Preencha as variáveis:

| Variável | Para quê |
|---|---|
| `ANTHROPIC_API_KEY` | Ativa o agente IA (opcional) |
| `ANTHROPIC_MODEL`, `ANTHROPIC_EFFORT` | Modelo e esforço de raciocínio |
| `APP_PASSWORD` | Palavra-passe de acesso. Recomendada: sem ela, quem tiver o endereço vê os conjuntos guardados e usa a sua chave da API |
| `DATABASE_URL` | Preenchida pelo Blueprint. Sem ela, usa SQLite local, que no Render se perde a cada reinício |

**Memória.** Medido localmente com um utilizador: cerca de 275 MB depois de treinar modelos e 395 MB depois de gerar Word e PDF. O plano gratuito tem 512 MB e pouco processador, por isso mantenha até 3000 linhas por modelo e evite os modelos marcados como lentos. Para uso em grupo, escolha um plano com mais memória. `xgboost` e `lightgbm` são opcionais: se os instalar, aparecem na lista.

## Rigor metodológico

- Imputação, normalização e codificação dentro da pipeline, estimadas só no treino de cada partição.
- Modelo escolhido por validação cruzada; conjunto de teste usado uma única vez; referência simples sempre presente.
- Separação aleatória, temporal ou por grupos, e detetor de fuga de informação.
- Limiar de decisão escolhido por custos, em previsões fora da amostra do treino.
- Regra de um erro-padrão para sugerir o modelo mais simples.
- Estabilidade dos clusters por reamostragem, regras de associação com correção de Holm, previsões validadas com origem móvel.

## Privacidade

Os dados carregados ficam na memória da sessão; só vão para a base de dados se carregar em **Guardar conjunto** ou **Guardar no histórico**. O agente IA recebe o esquema, estatísticas agregadas e resultados das análises; algumas tabelas de resultados (anomalias, exemplos de texto) contêm valores de casos individuais.

## Estrutura

```
app.py              navegação, idioma, palavra-passe
core/               dados, gráficos, resultados, relatórios, base de dados, agente, catálogo teórico
engines/            motores de análise, independentes da interface
views/              páginas
tests/              testes dos motores e da interface (pytest -q)
```

Para acrescentar um modelo: crie-o no motor da família, junte a ficha em `core/catalog.py`, e a página, os relatórios e o histórico passam a incluí-lo.

## Limites

Não inclui redes profundas para imagem, áudio ou linguagem (CNN, RNN, transformers), modelos de fundação para tabelas nem aprendizagem por reforço completa: exigem GPU ou bibliotecas demasiado pesadas para este servidor. O sentimento por léxico é indicativo. As bases marcadas «Dados sintéticos» servem para aprender e não representam empresas reais.
