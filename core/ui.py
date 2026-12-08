"""Componentes de interface partilhados: estado, controlos persistentes, apresentação de análises e exportação."""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from . import agent as AG
from . import catalog as K
from . import db
from . import report as RP
from .data import kinds
from .i18n import tr
from .result import Analysis, DataError


# ------------------------------------------------------------------ estado
def init_state():
    ss = st.session_state
    if "df" not in ss:
        q = st.query_params.get("lang")
        ss.lang = q if q in ("pt", "en") else "pt"
        ss.basket, ss.store, ss.chat, ss.dv = [], {}, [], 0
        load_demo("churn")


def load_demo(key: str):
    from .demos import DEMOS, load
    d = DEMOS[key]
    set_data(load(key), {"name": tr(d[1], d[2]), "desc": tr(d[7], d[8]), "legends": dict(d[9]), "source": tr(*d[5]), "demo": key})


def set_data(df: pd.DataFrame, meta: dict):
    ss = st.session_state
    ss.df = ss.raw = df
    ss.meta, ss.ops = meta, []
    touch(clear_params=True)


def touch(clear_params=False):
    """Os dados mudaram: os resultados anteriores deixam de se aplicar."""
    ss = st.session_state
    ss.dv = ss.get("dv", 0) + 1
    ss.results = {}
    ss.pop("_exports", None)
    if clear_params:
        ss.store = {}
        ss.chat = []


def D() -> pd.DataFrame:
    return st.session_state.df


def name() -> str:
    return st.session_state.meta.get("name", "")


def slug(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:60] or "dm_studio"


# ------------------------------------------------------------------ controlos que se lembram do valor ao mudar de página
class Ctl:
    def __init__(self, page: str):
        self.p = page

    def _k(self, k):
        return f"{self.p}.{k}", f"w_{st.session_state.dv}_{st.session_state.lang}_{self.p}_{k}"

    def _run(self, k, fn, default):
        s, w = self._k(k)
        v = fn(st.session_state.store.get(s, default), w)
        st.session_state.store[s] = v
        return v

    def select(self, k, label, options, default=None, fmt=str, help=None, none=False, where=st):
        opts = ([None] if none else []) + list(options)
        if not opts:
            return None
        f = lambda o: (none if isinstance(none, str) else tr("(nenhuma)", "(none)")) if o is None else fmt(o)
        return self._run(k, lambda v, w: where.selectbox(label, opts, index=opts.index(v) if v in opts else 0, format_func=f, key=w, help=help), default)

    def multi(self, k, label, options, default=None, fmt=str, help=None, where=st):
        options = list(options)
        return self._run(k, lambda v, w: where.multiselect(label, options, default=[i for i in (v if v is not None else options) if i in options], format_func=fmt, key=w, help=help), default)

    def slider(self, k, label, lo, hi, default, step=None, help=None, where=st, format=None):
        return self._run(k, lambda v, w: where.slider(label, lo, hi, min(max(v, lo), hi), step, key=w, help=help, format=format), default)

    def number(self, k, label, default, lo=None, hi=None, step=None, help=None, where=st, format=None):
        return self._run(k, lambda v, w: where.number_input(label, value=v, min_value=lo, max_value=hi, step=step, key=w, help=help, format=format), default)

    def toggle(self, k, label, default=False, help=None, where=st):
        return self._run(k, lambda v, w: where.toggle(label, value=v, key=w, help=help), default)

    def text(self, k, label, default="", help=None, where=st, area=False, placeholder=None):
        f = where.text_area if area else where.text_input
        return self._run(k, lambda v, w: f(label, value=v, key=w, help=help, placeholder=placeholder), default)


# ------------------------------------------------------------------ cabeçalho e teoria
def header(icon, pt, en, what_pt, what_en):
    st.title(f"{icon} {tr(pt, en)}")
    st.markdown(tr(what_pt, what_en))


def theory_panel(family: str, keys=None, title=None):
    with st.expander(title or tr("ℹ️ Legenda e teoria dos modelos desta página", "ℹ️ Legend and theory of this page's models")):
        items = [K.get(k, family) for k in keys] if keys else [K.get(k) for k, r in K.C.items() if r[0] == family]
        items = [i for i in items if i]
        st.dataframe(pd.DataFrame({tr("Modelo", "Model"): [i["name"] for i in items], tr("O que é", "What it is"): [i["what"] for i in items], tr("Quando usar", "When to use"): [i["when"] for i in items], tr("Cuidados", "Cautions"): [i["care"] for i in items], tr("Referência", "Reference"): [i["ref"] for i in items]}), hide_index=True, width="stretch")
        st.caption(tr("As fórmulas de cada modelo estão na página Biblioteca de modelos.", "Each model's formula is in the Model library page."))


def demo_bar(family: str):
    """Sugere uma base de demonstração adequada a esta página."""
    from .demos import DEMOS
    fit = [k for k, d in DEMOS.items() if family in d[6]]
    cur = st.session_state.meta.get("demo")
    others = [k for k in fit if k != cur]
    if not others:
        return
    if cur in fit:
        box = st.expander(tr("🧪 Experimentar com outra base de demonstração", "🧪 Try another demo dataset"))
    else:
        box = st.container(border=True)
        box.markdown(tr("🧪 **Bases de demonstração para esta página** (substituem os dados abertos)", "🧪 **Demo datasets for this page** (they replace the open data)"))
    for c, k in zip(box.columns(max(3, len(others[:4]))), others[:4]):
        if c.button(tr(DEMOS[k][1], DEMOS[k][2]), key=f"demo_{family}_{k}", width="stretch"):
            load_demo(k)
            st.rerun()


# ------------------------------------------------------------------ execução
def run(page: str, fn, label=None, progress=False, disabled=False):
    """Botão de execução com tratamento de erros; guarda o resultado até os dados mudarem."""
    if st.button(label or tr("▶️ Executar análise", "▶️ Run analysis"), type="primary", key=f"run_{page}", disabled=disabled):
        try:
            if progress:
                bar = st.progress(0.0, tr("A preparar…", "Preparing…"))
                a = fn(lambda v, t="": bar.progress(min(max(float(v), 0.0), 1.0), t))
                bar.empty()
            else:
                with st.spinner(tr("A calcular…", "Computing…")):
                    a = fn()
            st.session_state.results[page] = a
        except DataError as e:
            st.session_state.results.pop(page, None)
            st.warning(str(e))
        except Exception as e:
            st.session_state.results.pop(page, None)
            st.error(tr(f"Não foi possível concluir esta análise com os dados e parâmetros escolhidos ({type(e).__name__}: {e}). Experimente outras colunas ou trate os dados na página Preparação.", f"The analysis could not be completed with these data and parameters ({type(e).__name__}: {e}). Try other columns or prepare the data first."))
    a = st.session_state.results.get(page)
    if a is not None:
        show(a, page)
    return a


# ------------------------------------------------------------------ apresentação
def plot(fig, key, title="grafico"):
    st.plotly_chart(fig, width="stretch", key=key, theme=None, config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3, "filename": slug(title)}})


def bullets(L):
    st.markdown("\n".join(f"- {x}" for x in L))


def show(a: Analysis, page: str, actions=True):
    st.divider()
    st.subheader(a.title)
    w = 6 if len(a.kpis) == 6 else 5 if len(a.kpis) > 3 else 3
    for i in range(0, len(a.kpis), w):
        for c, (l, v, h) in zip(st.columns(w), a.kpis[i:i + w]):
            c.metric(l, v, help=h or None)
    if a.findings:
        with st.container(border=True):
            st.markdown(f"**🧭 {tr('Interpretação automática', 'Automatic interpretation')}**")
            bullets(a.findings)
    c = st.columns(2) if a.cautions and a.actions else [st, st]
    if a.cautions:
        with c[0].expander(tr(f"⚠️ Limitações e avisos ({len(a.cautions)})", f"⚠️ Limitations and warnings ({len(a.cautions)})"), expanded=True):
            bullets(a.cautions)
    if a.actions:
        with c[1].expander(tr("➡️ Próximos passos", "➡️ Next steps"), expanded=True):
            bullets(a.actions)
    if actions:
        toolbar(a, page)
    if a.ai_text:
        with st.container(border=True):
            st.markdown(f"**🤖 {tr('Análise do agente IA', 'AI agent analysis')}**")
            st.markdown(a.ai_text)
    for i, b in enumerate(a.blocks):
        st.markdown(f"#### {b.title}")
        if b.kind == "fig":
            l, r = st.columns([7, 3], gap="large")
            with l:
                plot(b.fig, f"fig_{page}_{a.created}_{i}", b.title)
            with r:
                if b.say:
                    st.markdown(f"**{tr('O que mostra', 'What it shows')}**  \n{b.say}")
                if b.read:
                    st.caption(f"**{tr('Como se lê', 'How to read it')}.** {b.read}")
        else:
            st.dataframe(b.df, hide_index=True, width="stretch", key=f"tab_{page}_{a.created}_{i}")
            if b.note:
                st.caption(b.note)
    th = RP.theory(a)
    if th:
        with st.expander(tr("📚 Métodos usados nesta análise", "📚 Methods used in this analysis")):
            for g in th:
                st.markdown(f"**{g['name']}.** {g['what']} *{tr('Cuidados', 'Cautions')}:* {g['care']}  \n{tr('Referência', 'Reference')}: {g['ref']}")
                st.latex(g["formula"])


def in_basket(a) -> bool:
    return any(x is a for x in st.session_state.basket)


def toolbar(a: Analysis, page: str):
    c = st.columns(4)
    if c[0].button(tr("✅ No relatório", "✅ In report") if in_basket(a) else tr("➕ Juntar ao relatório", "➕ Add to report"), key=f"add_{page}", width="stretch", disabled=in_basket(a)):
        st.session_state.basket.append(a)
        st.session_state.pop("_exports", None)
        st.rerun()
    if c[1].button(tr("💾 Guardar no histórico", "💾 Save to history"), key=f"save_{page}", width="stretch"):
        try:
            db.save_analysis(a)
            st.toast(tr("Análise guardada ✅", "Analysis saved ✅"))
        except Exception as e:
            st.error(tr(f"Erro ao guardar: {e}", f"Error saving: {e}"))
    with c[2].popover(tr("🤖 Agente IA", "🤖 AI agent"), width="stretch"):
        if AG.available():
            q = st.text_area(tr("Pergunta (opcional)", "Question (optional)"), key=f"q_{page}", placeholder=tr("Ex.: que clientes devo contactar primeiro?", "E.g. which customers should I contact first?"))
            if st.button(tr("Interpretar esta análise", "Interpret this analysis"), key=f"ai_{page}", type="primary"):
                try:
                    with st.spinner(tr("O agente está a analisar…", "The agent is analysing…")):
                        a.ai_text = AG.explain(a, q)
                    st.session_state.pop("_exports", None)
                    st.rerun()
                except Exception as e:
                    st.error(ai_error(e))
        else:
            no_ai()
    with c[3].popover(tr("⬇️ Descarregar", "⬇️ Download"), width="stretch"):
        downloads([a], a.title, f"one_{page}")
        t = a.extra.get("table") if a.extra else None
        if isinstance(t, pd.DataFrame) and len(t):
            st.download_button(tr("Tabela completa com resultados (Excel)", "Full table with results (Excel)"), lambda: RP.xlsx({tr("Resultados", "Results"): t.head(100000)}), f"{slug(a.title)}_dados.xlsx", key=f"dt_{page}", width="stretch", on_click="ignore")


def downloads(items, title, key, context="", author="", ai=""):
    """Os ficheiros são gerados apenas quando se carrega no botão."""
    n = slug(title)
    kw = dict(title=title, context=context, author=author, ai=ai)
    st.download_button("📘 Word (.docx)", lambda: RP.to_docx(items, **kw), n + ".docx", key=key + "d", width="stretch", on_click="ignore")
    st.download_button("📕 PDF", lambda: RP.to_pdf(items, **kw), n + ".pdf", mime="application/pdf", key=key + "p", width="stretch", on_click="ignore")
    st.download_button(tr("🌐 HTML interativo", "🌐 Interactive HTML"), lambda: RP.to_html(items, **kw), n + ".html", mime="text/html", key=key + "h", width="stretch", on_click="ignore")
    st.download_button(tr("📗 Tabelas (Excel)", "📗 Tables (Excel)"), lambda: RP.tables_xlsx(items), n + "_tabelas.xlsx", key=key + "x", width="stretch", on_click="ignore")


def ai_error(e) -> str:
    return tr(f"O agente não respondeu ({type(e).__name__}: {e}). Verifique a chave, o modelo e o saldo na consola da Anthropic.", f"The agent did not respond ({type(e).__name__}: {e}). Check the key, model and credit in the Anthropic console.")


def no_ai():
    st.info(tr("O agente IA está inativo. Defina a variável **ANTHROPIC_API_KEY** no Render (Environment) ou no ficheiro .env. Tudo o resto funciona sem ela, incluindo a interpretação automática.", "The AI agent is off. Set **ANTHROPIC_API_KEY** on Render (Environment) or in .env. Everything else works without it, including automatic interpretation."))


def guess(df, *words, kinds_=None, among=None):
    """Primeira coluna cujo nome contém uma das palavras (respeitando o tipo pedido)."""
    k = kinds(df)
    cs = [c for c in (among or df.columns) if not kinds_ or k[c] in kinds_]
    for w in words:
        for c in cs:
            if w in str(c).lower():
                return c
    return cs[0] if cs else None
