"""Início: carregar dados, conhecer a base aberta e escolher o caminho de análise."""
import pandas as pd
import streamlit as st

from core import agent as AG
from core import data as DT
from core import db, demos, ui
from core import report as RP
from core.i18n import tr
from core.result import DataError, num, pct


def render():
    ui.header("⛏️", "DM Studio: ciência de dados e data mining", "DM Studio: data science & data mining",
              "Dos dados à decisão: carregue uma base, escolha a pergunta e receba modelos comparados, gráficos interpretados e relatórios. O percurso segue o CRISP-DM: compreender, preparar, modelar, avaliar e comunicar.",
              "From data to decision: load a dataset, choose the question and get compared models, interpreted charts and reports. The path follows CRISP-DM: understand, prepare, model, evaluate and communicate.")
    t = st.tabs([tr("📂 Carregar ficheiro", "📂 Upload file"), tr("🧪 Bases de demonstração", "🧪 Demo datasets"), tr("✍️ Introduzir à mão", "✍️ Type in"), tr("🗄️ Conjuntos guardados", "🗄️ Saved datasets"), "📋 Templates"])
    with t[0]:
        _upload()
    with t[1]:
        _demos()
    with t[2]:
        _manual()
    with t[3]:
        _saved()
    with t[4]:
        _templates()
    st.divider()
    _open()
    st.divider()
    _wizard()


def _templates():
    from core import templates as TP
    st.markdown(tr(f"{len(TP.T)} ficheiros Excel, um por tipo de análise, para preencher fora da aplicação. Cada um tem três folhas: **Instruções** (passos, regras e dicionário de colunas), **Dados** (em branco, cabeçalhos a vermelho = obrigatórios) e **Exemplo** (preenchido).",
                   f"{len(TP.T)} Excel files, one per analysis type, to fill in outside the app. Each has three sheets: **Instructions**, **Dados** (blank; red headers = required) and **Exemplo** (filled)."))
    st.download_button(tr("⬇️ Todos os templates (ZIP)", "⬇️ All templates (ZIP)"), TP.zip_all, "DM_Studio_templates.zip", type="primary", on_click="ignore")
    st.caption(tr("Ou descarregue um de cada vez:", "Or download one at a time:"))
    ks = list(TP.T)
    for i in range(0, len(ks), 3):
        for c, k in zip(st.columns(3), ks[i:i + 3]):
            v = TP.T[k]
            with c.container(border=True, height="stretch"):
                st.markdown(f"**{tr(*v[1])}**  \n{tr(*v[2])}")
                st.download_button("⬇️ Excel", lambda k=k: TP.build(k), TP.filename(k), key=f"tpl_{k}", width="stretch", on_click="ignore")


def _upload():
    f = st.file_uploader(tr("CSV, Excel, JSON ou Parquet (até 50 MB)", "CSV, Excel, JSON or Parquet (up to 50 MB)"), type=["csv", "txt", "tsv", "xlsx", "xlsm", "json", "parquet"])
    if not f:
        st.caption(tr("O separador, os decimais com vírgula, as datas e a codificação são detetados automaticamente. Os dados ficam só nesta sessão, salvo se os guardar.", "Separator, decimal commas, dates and encoding are detected automatically. Data stays in this session unless you save it."))
        return
    raw, sheet = f.getvalue(), 0
    try:
        if f.name.lower().endswith(("xlsx", "xlsm")):
            sh = DT.excel_sheets(raw)
            sheet = st.selectbox(tr("Folha", "Sheet"), sh, index=sh.index("Dados") if "Dados" in sh else 0) if len(sh) > 1 else sh[0]
        if st.button(tr("Abrir este ficheiro", "Open this file"), type="primary"):
            with st.spinner(tr("A ler…", "Reading…")):
                df = DT.read_file(raw, f.name, sheet)
            ui.set_data(df, {"name": f.name.rsplit(".", 1)[0], "desc": "", "legends": {}, "source": f.name})
            st.rerun()
    except DataError as e:
        st.warning(str(e))
    except Exception as e:
        st.error(tr(f"Não foi possível abrir o ficheiro: {e}", f"Could not open the file: {e}"))


def _demos():
    fam = {"classificacao": tr("Classificação", "Classification"), "regressao": tr("Regressão", "Regression"), "clusters": "Clusters", "associacao": tr("Associação", "Association"), "series": tr("Séries", "Series"), "anomalias": tr("Anomalias", "Anomalies"), "texto": tr("Texto", "Text"), "recomendacao": tr("Recomendação", "Recommendation"), "sobrevivencia": tr("Sobrevivência", "Survival"), "redes": tr("Redes", "Networks"), "causal": "Causal", "rfm": "RFM", "dimensao": tr("Dimensão", "Dimension"), "testes": tr("Testes", "Tests"), "selecao": tr("Seleção", "Selection"), "explicar": tr("Explicação", "Explanation"), "regressao_inf": tr("Regressão logística", "Logistic regression"), "linear": tr("Regressão linear", "Linear regression"), "influencia": tr("Influências", "Influences")}
    ks = list(demos.DEMOS)
    for i in range(0, len(ks), 3):
        for c, k in zip(st.columns(3), ks[i:i + 3]):
            d = demos.DEMOS[k]
            with c.container(border=True, height="stretch"):
                st.markdown(f"**{tr(d[1], d[2])}**  \n{tr(d[7], d[8])}")
                st.caption(f"{tr(d[3], d[4])} · {tr(*d[5])} · " + ", ".join(fam.get(x, x) for x in d[6]))
                if st.button(tr("Abrir", "Open"), key=f"d_{k}", width="stretch"):
                    ui.load_demo(k)
                    st.rerun()


def _manual():
    st.markdown(tr("Escreva os nomes das colunas, separados por vírgulas, e preencha a tabela. Também pode colar células do Excel.", "Type column names separated by commas and fill the table. You can also paste cells from Excel."))
    cols = [c.strip() for c in st.text_input(tr("Colunas", "Columns"), "grupo, valor, idade").split(",") if c.strip()]
    cols = list(dict.fromkeys(cols))
    if not cols:
        return
    e = st.data_editor(pd.DataFrame({c: pd.Series([""] * 6, dtype=object) for c in cols}), num_rows="dynamic", width="stretch", key="man_" + "|".join(cols), column_config={c: st.column_config.TextColumn(c) for c in cols})
    if st.button(tr("Usar estes dados", "Use this data"), type="primary"):
        d = DT.tidy(e.replace("", None), comma=True)
        if len(d) < 2:
            st.warning(tr("Preencha pelo menos duas linhas.", "Fill at least two rows."))
        else:
            ui.set_data(d, {"name": tr("Dados introduzidos", "Typed data"), "desc": "", "legends": {}, "source": tr("Introdução manual", "Manual entry")})
            st.rerun()


def _saved():
    try:
        L = db.list_datasets()
    except Exception as e:
        st.error(tr(f"Base de dados indisponível: {e}", f"Database unavailable: {e}"))
        return
    st.caption(tr("Quem tiver acesso à aplicação vê os conjuntos guardados. Não guarde dados pessoais sem proteger a aplicação com palavra-passe (APP_PASSWORD).", "Anyone with access to the app can see saved datasets. Do not save personal data without a password (APP_PASSWORD)."))
    if not L:
        st.info(tr("Ainda não há conjuntos guardados. Use «Guardar conjunto» na barra lateral.", "No saved datasets yet. Use “Save dataset” in the sidebar."))
    for r in L:
        a, b, c = st.columns([6, 1, 1])
        a.markdown(f"**{r['nome']}** · {num(r['linhas'])} × {r['colunas']} · {r['criado']:%Y-%m-%d %H:%M}")
        if b.button(tr("Abrir", "Open"), key=f"o{r['id']}", width="stretch"):
            df, m = db.load_dataset(r["id"])
            ui.set_data(df, m)
            st.rerun()
        if c.button(tr("Apagar", "Delete"), key=f"x{r['id']}", width="stretch"):
            db.delete_dataset(r["id"])
            st.rerun()


def _open():
    ss, df = st.session_state, ui.D()
    st.subheader(tr("Dados abertos", "Open data") + f": {ui.name()}")
    if ss.meta.get("desc"):
        st.markdown(ss.meta["desc"])
    q = DT.quality(df)
    c = st.columns(4)
    c[0].metric(tr("Linhas", "Rows"), num(len(df)))
    c[1].metric(tr("Colunas", "Columns"), num(df.shape[1]))
    c[2].metric(tr("Em falta", "Missing"), pct(q["missing"]))
    c[3].metric(tr("Qualidade", "Quality"), f"{q['score']:.0f}/100", help=tr("Heurística: produto de completude, unicidade, informação útil e consistência.", "Heuristic: product of completeness, uniqueness, useful information and consistency."))
    st.dataframe(df.head(200), width="stretch", height=260)
    with st.expander(tr("🏷️ Nome, descrição e legendas das colunas", "🏷️ Name, description and column legends")):
        st.caption(tr("As legendas aparecem no dicionário de dados, nos relatórios e no contexto do agente IA.", "Legends appear in the data dictionary, reports and the AI agent's context."))
        n = st.text_input(tr("Nome", "Name"), ui.name(), key=f"nm{ss.dv}")
        ds = st.text_area(tr("Descrição e pergunta de negócio", "Description and business question"), ss.meta.get("desc", ""), key=f"ds{ss.dv}")
        L = ss.meta.get("legends", {})
        a, b = tr("Coluna", "Column"), tr("Legenda", "Legend")
        e = st.data_editor(pd.DataFrame({a: list(df.columns), b: [L.get(x, "") for x in df.columns]}), hide_index=True, disabled=[a], width="stretch", key=f"lg{ss.dv}")
        if st.button(tr("Guardar legendas", "Save legends")):
            ss.meta = {**ss.meta, "name": n or ui.name(), "desc": ds, "legends": {r[a]: r[b] or "" for _, r in e.iterrows()}}
            st.rerun()


def _wizard():
    from engines.registry import suggest
    st.subheader(tr("🧭 Que análise devo usar?", "🧭 Which analysis should I use?"))
    g = {"prever": tr("Prever um resultado", "Predict an outcome"), "explicar": tr("Explicar causas e efeitos", "Explain causes and effects"), "grupos": tr("Descobrir grupos", "Discover groups"), "padroes": tr("Encontrar padrões e associações", "Find patterns and associations"), "atipicos": tr("Detetar casos atípicos", "Detect atypical cases"), "tempo": tr("Analisar a evolução no tempo", "Analyse evolution over time")}
    k = st.pills(tr("O que quer fazer com os dados abertos?", "What do you want to do with the open data?"), list(g), format_func=g.get, default="prever")
    pages = st.session_state["_pages"]
    if k:
        for p, why in suggest(ui.D(), k):
            a, b = st.columns([2, 6], vertical_alignment="center")
            a.page_link(pages[p], width="stretch")
            b.markdown(why)
    if AG.available():
        st.markdown(tr("**Ou descreva o problema e o agente propõe um plano:**", "**Or describe the problem and the agent proposes a plan:**"))
        q = st.text_area(tr("Problema de negócio", "Business problem"), key="wz", placeholder=tr("Ex.: queremos reduzir cancelamentos com um orçamento para contactar 200 clientes.", "E.g. we want to cut churn with a budget to contact 200 customers."))
        if st.button(tr("Propor plano de análise", "Propose an analysis plan"), disabled=not q):
            try:
                with st.spinner(tr("O agente está a pensar…", "The agent is thinking…")):
                    st.session_state["_plan"] = AG.recommend(q, ui.D(), st.session_state.meta)
            except Exception as e:
                st.error(ui.ai_error(e))
        if st.session_state.get("_plan"):
            with st.container(border=True):
                st.markdown(st.session_state["_plan"])
