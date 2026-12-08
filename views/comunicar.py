"""Comunicar e aprender: relatório, histórico, agente IA, biblioteca e glossário."""
import pandas as pd
import streamlit as st

from core import agent as AG
from core import catalog as K
from core import db, ui
from core.i18n import tr


def relatorio():
    ss = st.session_state
    ui.header("📑", "Relatório", "Report", "Junte análises, ordene-as, acrescente contexto e descarregue em Word, PDF, HTML interativo ou Excel. Cada gráfico leva a interpretação e a forma de o ler.", "Collect analyses, order them, add context and download as Word, PDF, interactive HTML or Excel. Every chart carries its interpretation and how to read it.")
    if not ss.basket:
        st.info(tr("O relatório está vazio. Em cada análise, use **➕ Juntar ao relatório**.", "The report is empty. In each analysis use **➕ Add to report**."))
        rs = [a for a in ss.results.values()]
        if rs and st.button(tr(f"Juntar as {len(rs)} análises desta sessão", f"Add this session's {len(rs)} analyses"), type="primary"):
            ss.basket = rs
            st.rerun()
        return
    w = ui.Ctl("rel")
    c = st.columns([3, 2])
    title = c[0].text_input(tr("Título", "Title"), ss.get("rep_title") or tr("Relatório de análise: ", "Analysis report: ") + (ss.basket[0].dataset or ""))
    author = c[1].text_input(tr("Autor", "Author"), ss.get("rep_author", ""))
    ctx = st.text_area(tr("Contexto e pergunta de negócio", "Context and business question"), ss.get("rep_ctx", ""), help=tr("Aceita Markdown simples.", "Simple Markdown accepted."))
    ss.rep_title, ss.rep_author, ss.rep_ctx = title, author, ctx
    st.subheader(tr("Conteúdo", "Contents"))
    for i, a in enumerate(ss.basket):
        c = st.columns([8, 1, 1, 1], vertical_alignment="center")
        c[0].markdown(f"{i + 1}. **{a.title}** · {a.dataset} · {len(a.blocks)} {tr('gráficos e tabelas', 'charts and tables')}")
        if c[1].button("⬆️", key=f"u{i}", disabled=i == 0, help=tr("Subir", "Move up")):
            ss.basket[i - 1], ss.basket[i] = ss.basket[i], ss.basket[i - 1]
            st.rerun()
        if c[2].button("⬇️", key=f"dn{i}", disabled=i == len(ss.basket) - 1, help=tr("Descer", "Move down")):
            ss.basket[i + 1], ss.basket[i] = ss.basket[i], ss.basket[i + 1]
            st.rerun()
        if c[3].button("🗑️", key=f"rm{i}", help=tr("Retirar", "Remove")):
            ss.basket.pop(i)
            st.rerun()
    st.subheader(tr("Síntese do agente IA", "AI agent synthesis"))
    if AG.available():
        if st.button(tr("🤖 Escrever síntese executiva", "🤖 Write executive synthesis")):
            try:
                with st.spinner(tr("O agente está a escrever…", "The agent is writing…")):
                    ss.rep_ai = AG.report(ss.basket, ctx)
            except Exception as e:
                st.error(ui.ai_error(e))
        if ss.get("rep_ai"):
            ss.rep_ai = st.text_area(tr("Síntese (pode editar)", "Synthesis (editable)"), ss.rep_ai, height=260)
            with st.container(border=True):
                st.markdown(ss.rep_ai)
            if st.button(tr("Retirar a síntese", "Remove synthesis")):
                ss.rep_ai = ""
                st.rerun()
    else:
        ui.no_ai()
    st.subheader(tr("Descarregar", "Download"))
    st.caption(tr("O Word e o PDF podem demorar alguns segundos, porque os gráficos são redesenhados em alta resolução.", "Word and PDF may take a few seconds because charts are redrawn in high resolution."))
    ui.downloads(list(ss.basket), title or "Relatorio", "rep", ctx, author, ss.get("rep_ai", ""))


def historico():
    ui.header("🗂️", "Histórico de análises", "Analysis history", "Reabra análises guardadas e compare indicadores ao longo do tempo.", "Reopen saved analyses and compare indicators over time.")
    try:
        L = db.list_analyses()
    except Exception as e:
        st.error(tr(f"Base de dados indisponível: {e}", f"Database unavailable: {e}"))
        return
    if not L:
        st.info(tr("Ainda não há análises guardadas. Use **💾 Guardar no histórico** em qualquer análise.", "No saved analyses yet. Use **💾 Save to history** in any analysis."))
        return
    lab = {r["id"]: f"#{r['id']} · {r['titulo']} · {r['conjunto']} · {r['criado']:%Y-%m-%d %H:%M}" for r in L}
    sel = st.multiselect(tr("Comparar (escolha duas ou mais)", "Compare (choose two or more)"), list(lab), format_func=lab.get)
    if len(sel) > 1:
        R = {r["id"]: r for r in L}
        names = list(dict.fromkeys(k[0] for i in sel for k in R[i]["kpis"]))
        T = pd.DataFrame({lab[i]: {n: next((str(k[1]) for k in R[i]["kpis"] if k[0] == n), "—") for n in names} for i in sorted(sel)})
        st.dataframe(T, width="stretch")
        if len({R[i]["chave"] for i in sel}) > 1:
            st.caption(tr("Está a comparar tipos de análise diferentes: só os indicadores com o mesmo nome são comparáveis.", "You are comparing different analysis types: only same-name indicators are comparable."))
    st.divider()
    i = st.selectbox(tr("Abrir análise", "Open analysis"), list(lab), format_func=lab.get)
    c = st.columns(4)
    if c[0].button(tr("Abrir", "Open"), type="primary", width="stretch"):
        st.session_state["_hist"] = db.load_analysis(i)
    if c[1].button(tr("🗑️ Apagar", "🗑️ Delete"), width="stretch"):
        db.delete_analysis(i)
        st.session_state.pop("_hist", None)
        st.rerun()
    if st.session_state.get("_hist") is not None:
        ui.show(st.session_state["_hist"], "hist")


def agente():
    ss = st.session_state
    ui.header("🤖", "Agente IA", "AI agent", "Converse sobre os dados abertos. O agente consulta agregados e corre as próprias análises da aplicação antes de responder, por isso os números vêm dos motores e não da sua imaginação.", "Chat about the open data. The agent queries aggregates and runs the app's own analyses before answering, so figures come from the engines.")
    if not AG.available():
        ui.no_ai()
        return
    st.caption(tr("São enviados à API da Anthropic o esquema das colunas, estatísticas agregadas e os resultados das análises; algumas tabelas de resultados incluem valores de casos individuais.", "Column schema, aggregated statistics and analysis results are sent to the Anthropic API; some result tables include individual case values."))
    c = st.columns([2, 1, 3])
    model = c[0].selectbox(tr("Modelo", "Model"), list(dict.fromkeys([AG.DEFAULT_MODEL] + AG.MODELS)))
    if c[1].button(tr("🧹 Limpar conversa", "🧹 Clear chat")):
        ss.chat = []
        st.rerun()
    if not ss.chat:
        st.markdown(tr("**Exemplos:** «Que fatores mais pesam no cancelamento e o que recomendas?» · «Há segmentos de clientes distintos?» · «Compara a média por grupo e diz se a diferença é significativa.»", "**Examples:** “What drives churn and what do you recommend?” · “Are there distinct customer segments?” · “Compare the mean by group and tell me if the difference is significant.”"))
    for i, m in enumerate(ss.chat):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            for j, a in enumerate(m.get("analyses", [])):
                with st.expander(f"📊 {a.title}"):
                    ui.show(a, f"chat{i}_{j}")
    q = st.chat_input(tr("Pergunte sobre os dados…", "Ask about the data…"))
    if q:
        ss.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        try:
            with st.status(tr("O agente está a trabalhar…", "The agent is working…")) as s:
                t, made = AG.chat([{"role": m["role"], "content": m["content"]} for m in ss.chat], ui.D(), ss.meta, list(ss.results.values()), model, lambda n, p: s.write(f"🔧 {n.removeprefix('run_')} · {', '.join(f'{k}={v}' for k, v in (p or {}).items())[:200]}"))
            ss.chat.append({"role": "assistant", "content": t, "analyses": made})
            st.rerun()
        except Exception as e:
            ss.chat.pop()
            st.error(ui.ai_error(e))


def biblioteca():
    n = len(K.C)
    ui.header("📚", "Biblioteca de modelos", "Model library", f"{n} técnicas implementadas, com o que são, quando usar, cuidados, fórmula e referência.", f"{n} implemented techniques: what they are, when to use them, cautions, formula and reference.")
    c = st.columns([2, 3])
    f = c[0].selectbox(tr("Família", "Family"), [None] + list(K.FAMILIES), format_func=lambda x: tr("Todas", "All") if x is None else tr(*K.FAMILIES[x]))
    q = c[1].text_input(tr("Procurar", "Search"), placeholder="boosting, texto, Breiman…").strip().lower()
    hit = 0
    for fam, nm in K.FAMILIES.items():
        if f and f != fam:
            continue
        it = [K.get(k) for k, r in K.C.items() if r[0] == fam]
        it = [g for g in it if not q or q in " ".join(str(v) for v in g.values()).lower()]
        if not it:
            continue
        hit += len(it)
        st.subheader(f"{tr(*nm)} ({len(it)})")
        for g in it:
            with st.expander(g["name"], expanded=bool(q) and len(it) < 4):
                a, b = st.columns([3, 2])
                a.markdown(f"**{tr('O que é', 'What it is')}.** {g['what']}\n\n**{tr('Quando usar', 'When to use')}.** {g['when']}\n\n**{tr('Cuidados', 'Cautions')}.** {g['care']}\n\n**{tr('Referência', 'Reference')}.** {g['ref']}")
                b.latex(g["formula"])
    if not hit:
        st.info(tr("Nenhum modelo corresponde à procura.", "No model matches the search."))
    st.subheader(tr("Fora do âmbito desta versão", "Out of scope in this version"))
    st.markdown(tr("Redes profundas para imagem, áudio e linguagem (CNN, RNN, transformers), modelos de fundação para tabelas e aprendizagem por reforço completa não estão incluídos: exigem GPU ou bibliotecas demasiado pesadas para este tipo de servidor. A rede neuronal disponível é o MLP.", "Deep networks for images, audio and language (CNN, RNN, transformers), tabular foundation models and full reinforcement learning are not included: they need a GPU or libraries too heavy for this kind of server. The available neural network is the MLP."))
    st.subheader(tr("Fontes que orientaram a ferramenta", "Sources behind the tool"))
    for t, u, pt, en in K.SOURCES:
        st.markdown(f"- [{t}]({u}): {tr(pt, en)}")


def glossario():
    ui.header("🔤", "Glossário", "Glossary", "Os termos que aparecem nas análises, em linguagem simples.", "Terms used in the analyses, in plain language.")
    q = st.text_input(tr("Procurar termo", "Search term")).lower()
    L = sorted((tr(a, b), tr(c, d)) for a, b, c, d in K.GLOSSARY)
    st.dataframe(pd.DataFrame([x for x in L if q in " ".join(x).lower()], columns=[tr("Termo", "Term"), tr("Significado", "Meaning")]), hide_index=True, width="stretch", height=780)
