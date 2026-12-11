"""Testes da interface: todas as páginas abrem e executam nas bases adequadas, sem exceções nem mensagens de erro."""
import os
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAGES = ["regressao-linear", "influencias", "inicio", "explorar", "graficos", "preparacao", "selecao", "classificacao", "regressao", "explicar", "series", "sobrevivencia", "clusters", "dimensao", "associacao", "anomalias", "texto", "recomendacao", "rfm", "redes",
         "testes", "regressao-explicativa", "causal", "semi", "bandits", "relatorio", "historico", "agente", "biblioteca", "glossario"]
RUN = {"regressao-linear": ("linear", "casas"), "influencias": ("influencias", "vinho"), "explorar": ("explorar", "churn"), "graficos": ("grafico", "churn"), "selecao": ("selecao", "diabetes"), "classificacao": ("classificacao", "churn"), "regressao": ("regressao", "casas"), "series": ("series", "vendas"), "sobrevivencia": ("sobrevivencia", "colaboradores"),
       "clusters": ("clusters", "segmentos"), "dimensao": ("dimensao", "vinho"), "associacao": ("associacao", "cesto"), "anomalias": ("anomalias", "fraude"), "texto": ("texto", "comentarios"), "recomendacao": ("recomendacao", "avaliacoes"), "rfm": ("rfm", "cesto"), "redes": ("redes", "rede"),
       "testes": ("teste", "churn"), "regressao-explicativa": ("regressao_inf", "casas"), "causal": ("causal", "campanha"), "semi": ("semi", "vinho"), "bandits": ("bandits", "churn")}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/t.db")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    from core import db
    db.reset_engine()
    yield
    db.reset_engine()


def script(page, demo, lang):
    """Corre uma página isolada com a navegação real já construída."""
    import runpy
    import streamlit as st
    if "df" not in st.session_state:
        from core import ui
        st.session_state.lang = lang
        st.session_state.basket, st.session_state.store, st.session_state.chat, st.session_state.dv = [], {}, [], 0
        ui.load_demo(demo)
        st.session_state.lang_sel = lang
    real = st.navigation

    class Nav:
        def run(self):
            from views import comunicar, decidir, descobrir, inicio, preparar, prever
            fn = page.replace("-", "_")
            for m in (inicio, preparar, prever, descobrir, decidir, comunicar):
                if page == "inicio":
                    return inicio.render()
                if hasattr(m, fn):
                    return getattr(m, fn)()
            raise KeyError(page)
    st.navigation = lambda *a, **k: Nav()
    link = st.page_link
    st.page_link = lambda *a, **k: None
    import streamlit.delta_generator as dg
    ol = dg.DeltaGenerator.page_link
    dg.DeltaGenerator.page_link = lambda *a, **k: None
    try:
        runpy.run_path("app.py")
    finally:
        st.navigation, st.page_link, dg.DeltaGenerator.page_link = real, link, ol


def start(page, demo="churn", lang="pt"):
    os.chdir(ROOT)
    from core import i18n
    i18n._FALLBACK["lang"] = lang          # o simulador formata os rótulos fora do contexto da aplicação
    at = AppTest.from_function(script, args=(page, demo, lang), default_timeout=180).run()
    ok(at)
    return at


def ok(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("lang", ["pt", "en"])
def test_page_opens(page, lang):
    start(page, lang=lang)


@pytest.mark.parametrize("demo", ["rede", "comentarios", "vendas", "avaliacoes"])
@pytest.mark.parametrize("page", PAGES)
def test_page_opens_with_unsuitable_data(page, demo):
    start(page, demo)


@pytest.mark.parametrize("page", RUN)
@pytest.mark.parametrize("lang", ["pt", "en"])
def test_page_runs(page, lang):
    key, demo = RUN[page]
    at = start(page, demo, lang)
    at.button(key=f"run_{key}").click().run()
    ok(at)
    assert not at.warning, [w.value for w in at.warning]
    a = at.session_state.results[key]
    assert a.findings and a.blocks
    assert all(b.say for b in a.blocks if b.kind == "fig"), [b.title for b in a.blocks if b.kind == "fig" and not b.say]
    at.button(key=f"add_{key}").click().run()
    at.button(key=f"save_{key}").click().run()
    ok(at)
    assert len(at.session_state.basket) == 1


@pytest.mark.parametrize("lang", ["pt", "en"])
@pytest.mark.parametrize("task,demo,target", [("classificacao", "churn", "cancelou"), ("regressao", "casas", "preco_eur"), ("classificacao", "vinho", "produtor")])
def test_explain_page_with_trained_model(task, demo, target, lang):
    from core import demos
    from engines import supervised
    at = start("explicar", demo, lang)
    at.session_state.results[task] = supervised.run(demos.load(demo), target, models=["rf_c" if task == "classificacao" else "rf_r"], dataset=demo)
    at.run()
    ok(at)
    at.button(key="run_explicar_caso").click().run()
    at.button(key="run_auditoria").click().run()
    ok(at)
    assert at.session_state.results["explicar_caso"].findings


def test_report_page(monkeypatch):
    from core import demos
    from engines import statistics_
    at = start("relatorio")
    at.session_state.basket.append(statistics_.explore(demos.load("churn"), "cancelou"))
    at.run()
    ok(at)


def test_preparation_ops_and_undo():
    at = start("preparacao")
    at.selectbox(key="op").set_value("dedupe").run()
    next(b for b in at.button if b.label == "Aplicar").click().run()
    ok(at)
    assert len(at.session_state.ops) == 1
    next(b for b in at.button if "Anular" in b.label).click().run()
    assert not at.session_state.ops


@pytest.mark.parametrize("op", ["drop_cols", "impute", "clip", "log", "scale", "bin", "type", "date_parts", "filter", "formula", "unify", "rare", "group", "sample"])
def test_preparation_forms(op):
    at = start("preparacao")
    at.selectbox(key="op").set_value(op).run()
    ok(at)


def test_password(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "segredo")
    at = start("inicio")
    assert len(at.text_input) == 1 and not at.metric
    at.text_input[0].set_value("errada").run()
    assert at.error and not at.metric
    at.text_input[0].set_value("segredo").run()
    assert at.metric
