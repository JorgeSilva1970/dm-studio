"""DM Studio — ciência de dados e data mining, com modelos comparados, gráficos interpretados, relatórios e agente IA.

Executar localmente:   streamlit run app.py
"""
import os

# servidores pequenos: um só fio por biblioteca numérica evita picos de memória e de CPU
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import streamlit as st  # noqa: E402

try:  # desenvolvimento local: lê o ficheiro .env
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

st.set_page_config(page_title="DM Studio — Data Science & Data Mining", page_icon="⛏️", layout="wide", initial_sidebar_state="expanded")

from core import agent as AG  # noqa: E402
from core import db, ui  # noqa: E402
from core.i18n import tr  # noqa: E402
from core.result import num  # noqa: E402
from views import comunicar, decidir, descobrir, inicio, preparar, prever  # noqa: E402

ui.init_state()
st.markdown("""<style>
div[data-testid="stMetricValue"] {font-size: 1.4rem;}
div[data-testid="stMetricValue"] * {white-space: normal !important; overflow: visible !important; text-overflow: clip !important; overflow-wrap: anywhere; line-height: 1.2;}
.block-container {padding-top: 2.4rem; max-width: 1500px;}
h1 {font-size: 2rem !important;}
</style>""", unsafe_allow_html=True)

# palavra-passe opcional: protege os dados guardados e o consumo da chave da API
_pw = os.environ.get("APP_PASSWORD", "").strip()
if _pw and not st.session_state.get("_auth"):
    import hmac
    st.title("⛏️ DM Studio")
    p = st.text_input(tr("Palavra-passe", "Password"), type="password")
    if p and hmac.compare_digest(p.encode(), _pw.encode()):
        st.session_state["_auth"] = True
        st.rerun()
    elif p:
        st.error(tr("Palavra-passe incorreta.", "Wrong password."))
    st.stop()

with st.sidebar:
    st.markdown("### ⛏️ DM Studio")
    lang = st.segmented_control("Idioma / Language", ["pt", "en"], default=st.session_state.lang, format_func=lambda x: "🇵🇹 Português" if x == "pt" else "🇬🇧 English", key="lang_sel")
    if lang and lang != st.session_state.lang:
        st.session_state.lang = lang
        st.query_params["lang"] = lang
        st.rerun()


def page(fn, pt, en, icon, path, default=False):
    return st.Page(fn, title=tr(pt, en), icon=icon, url_path=path, default=default)


P = {
    "inicio": page(inicio.render, "Início e dados", "Home & data", "🏠", "inicio", True),
    "explorar": page(preparar.explorar, "Explorar os dados", "Explore the data", "🔎", "explorar"),
    "graficos": page(preparar.graficos, "Construtor de gráficos", "Chart builder", "📊", "graficos"),
    "preparacao": page(preparar.preparacao, "Preparação", "Preparation", "🧹", "preparacao"),
    "selecao": page(preparar.selecao, "Seleção de variáveis", "Feature selection", "🎯", "selecao"),
    "classificacao": page(prever.classificacao, "Classificação", "Classification", "🏷️", "classificacao"),
    "regressao": page(prever.regressao, "Regressão", "Regression", "📈", "regressao"),
    "explicar": page(prever.explicar, "Explicar e prever", "Explain & predict", "🔬", "explicar"),
    "series": page(prever.series, "Séries temporais", "Time series", "📅", "series"),
    "sobrevivencia": page(prever.sobrevivencia, "Sobrevivência", "Survival", "⏳", "sobrevivencia"),
    "clusters": page(descobrir.clusters, "Segmentação (clusters)", "Clustering", "🧩", "clusters"),
    "dimensao": page(descobrir.dimensao, "Redução de dimensão", "Dimensionality reduction", "🗺️", "dimensao"),
    "associacao": page(descobrir.associacao, "Associação e sequências", "Association & sequences", "🛒", "associacao"),
    "anomalias": page(descobrir.anomalias, "Anomalias", "Anomalies", "🚨", "anomalias"),
    "texto": page(descobrir.texto, "Mineração de texto", "Text mining", "💬", "texto"),
    "recomendacao": page(descobrir.recomendacao, "Recomendação", "Recommendation", "⭐", "recomendacao"),
    "rfm": page(descobrir.rfm, "Valor do cliente (RFM)", "Customer value (RFM)", "💎", "rfm"),
    "redes": page(descobrir.redes, "Redes", "Networks", "🕸️", "redes"),
    "testes": page(decidir.testes, "Testes de hipóteses e A/B", "Hypothesis & A/B tests", "🧪", "testes"),
    "regressao-explicativa": page(decidir.regressao_explicativa, "Regressão logística e contagens", "Logistic & count regression", "🔍", "regressao-explicativa"),
    "regressao-linear": page(prever.regressao_linear, "Regressão linear", "Linear regression", "📐", "regressao-linear"),
    "influencias": page(descobrir.influencias, "Mapa de influências", "Influence map", "🧭", "influencias"),
    "causal": page(decidir.causal, "Inferência causal", "Causal inference", "⚖️", "causal"),
    "semi": page(decidir.semi, "Semissupervisionada", "Semi-supervised", "🌗", "semi"),
    "bandits": page(decidir.bandits, "Decisão sequencial", "Sequential decisions", "🎰", "bandits"),
    "relatorio": page(comunicar.relatorio, "Relatório", "Report", "📑", "relatorio"),
    "historico": page(comunicar.historico, "Histórico", "History", "🗂️", "historico"),
    "agente": page(comunicar.agente, "Agente IA", "AI agent", "🤖", "agente"),
    "biblioteca": page(comunicar.biblioteca, "Biblioteca de modelos", "Model library", "📚", "biblioteca"),
    "glossario": page(comunicar.glossario, "Glossário", "Glossary", "🔤", "glossario"),
}
st.session_state["_pages"] = P
g = lambda *k: [P[i] for i in k]
nav = st.navigation({
    tr("Projeto", "Project"): g("inicio", "agente"),
    tr("1 · Compreender e preparar", "1 · Understand & prepare"): g("explorar", "graficos", "preparacao", "selecao"),
    tr("2 · Prever", "2 · Predict"): g("regressao-linear", "classificacao", "regressao", "explicar", "series", "sobrevivencia"),
    tr("3 · Descobrir padrões", "3 · Discover patterns"): g("influencias", "clusters", "dimensao", "associacao", "anomalias", "texto", "recomendacao", "rfm", "redes"),
    tr("4 · Testar e decidir", "4 · Test & decide"): g("testes", "regressao-explicativa", "causal", "semi", "bandits"),
    tr("5 · Comunicar", "5 · Communicate"): g("relatorio", "historico"),
    tr("6 · Aprender", "6 · Learn"): g("biblioteca", "glossario"),
}, expanded=True)

with st.sidebar:
    st.divider()
    d = st.session_state.df
    st.markdown(f"**📁 {ui.name()}**")
    st.caption(f"{num(len(d))} × {d.shape[1]} · {st.session_state.meta.get('source', '')}" + (f" · {len(st.session_state.ops)} {tr('operações', 'operations')}" if st.session_state.ops else ""))
    if st.button(tr("💾 Guardar conjunto", "💾 Save dataset"), width="stretch"):
        try:
            db.save_dataset(d, st.session_state.meta)
            st.toast(tr("Conjunto guardado ✅", "Dataset saved ✅"))
        except Exception as e:
            st.error(str(e))
    st.caption(f"📑 {len(st.session_state.basket)} {tr('análises no relatório', 'analyses in report')}  \n🗄️ {db.backend_name()} · " + (tr("🤖 IA ativa", "🤖 AI on") if AG.available() else tr("⚪ IA inativa", "⚪ AI off")))

nav.run()
