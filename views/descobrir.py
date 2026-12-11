"""Descobrir: clusters, dimensão, associação, anomalias, texto, recomendação, valor do cliente e redes."""
import pandas as pd
import streamlit as st

from core import data as DT
from core import ui
from core.i18n import tr


def _need(ok, pt, en):
    if not ok:
        st.info(tr(pt, en))
    return ok


def clusters():
    from engines import unsupervised as U
    ui.header("🧩", "Segmentação (clusters)", "Clustering", "Descobre grupos de casos parecidos sem precisar de rótulos, descreve cada um e testa se são estáveis.", "Finds groups of similar cases without labels, profiles each and tests their stability.")
    ui.demo_bar("clusters")
    w, df = ui.Ctl("clusters"), ui.D()
    fs = [c for c in DT.default_features(df) if DT.kind(df[c]) != "date"]
    if not _need(fs, "Não há colunas adequadas.", "No suitable columns."):
        return
    cur = st.session_state.meta.get("demo")
    f = w.multi("f", tr("Variáveis que definem a semelhança", "Variables that define similarity"), fs, [c for c in fs if c not in {"segmentos": ["regiao"], "iris": ["especie"], "vinho": ["produtor"], "churn": ["cancelou"]}.get(cur, [])], help=tr("Use só variáveis relevantes para a decisão. São padronizadas automaticamente.", "Use only decision-relevant variables. They are standardised automatically."))
    c = st.columns(3)
    a = w.select("a", tr("Algoritmo", "Algorithm"), U.CLU, "kmeans", lambda x: tr(*U.CLU[x]), where=c[0])
    k = eps = None
    ms = 5
    if a in U.NEEDS_K:
        if w.toggle("auto", tr("Escolher o número de segmentos automaticamente", "Choose the number of clusters automatically"), True, where=c[1]) is False:
            k = int(w.number("k", tr("Número de segmentos", "Number of clusters"), 4, 2, 15, 1, where=c[2]))
    else:
        if a in ("dbscan", "hdbscan", "optics"):
            ms = int(w.number("ms", tr("Mínimo de vizinhos", "Minimum neighbours"), 5, 2, 100, 1, where=c[1]))
        if a == "dbscan":
            eps = w.number("eps", tr("ε (0 = automático)", "ε (0 = automatic)"), 0.0, 0.0, where=c[2]) or None
    cp = w.multi("cp", tr("Comparar também com", "Also compare with"), [x for x in U.CLU], ["kmeans", "hier", "gmm", "hdbscan"], lambda x: tr(*U.CLU[x]))
    ui.theory_panel("clusters")
    r = ui.run("clusters", lambda: U.clusters(df, f, a, k, eps=eps, min_samples=ms, compare=cp, dataset=ui.name()), disabled=not f)
    if r is not None and "table" in r.extra and len(r.extra["table"]) == len(df):
        col = r.extra["table"].columns[-1]
        if st.button(tr("➕ Acrescentar o segmento aos dados abertos", "➕ Add the cluster to the open data")):
            st.session_state.df = st.session_state.raw = r.extra["table"].reset_index(drop=True)
            st.session_state.ops = []
            st.session_state.meta["legends"] = {**st.session_state.meta.get("legends", {}), col: r.title}
            ui.touch()
            st.rerun()


def dimensao():
    from engines import unsupervised as U
    ui.header("🗺️", "Redução de dimensão", "Dimensionality reduction", "Resume muitas variáveis em poucas, para as visualizar num mapa e perceber o que as une.", "Summarises many variables into a few, to map them and see what binds them.")
    ui.demo_bar("dimensao")
    w, df = ui.Ctl("dimensao"), ui.D()
    k = DT.kinds(df)
    c = st.columns(3)
    m = w.select("m", tr("Método", "Method"), U.DIM, "pca", lambda x: tr(*U.DIM[x]), where=c[0])
    cc = [x for x in df if k[x] in ("cat", "bin", "num")]
    col = w.select("c", tr("Colorir por (não entra no cálculo)", "Colour by (not used in the computation)"), cc, ui.guess(df, "produtor", "especie", "diagnostico", "regiao", "cancelou"), none=True, where=c[1])
    n = int(w.number("n", tr("Componentes (0 = automático)", "Components (0 = automatic)"), 0, 0, 20, 1, where=c[2])) if m in U.FACTORIAL and m != "mca" else 0
    px = w.slider("px", tr("Perplexidade", "Perplexity"), 5, 60, 30, where=c[2], help=tr("Número aproximado de vizinhos considerados.", "Approximate number of neighbours.")) if m == "tsne" else 30
    fs = [x for x in DT.default_features(df) if k[x] != "date" and x != col and (m != "mca" or not pd.api.types.is_numeric_dtype(df[x]))]
    f = w.multi("f" + str(m == "mca"), tr("Variáveis", "Variables"), fs)
    ui.theory_panel("dimensao")
    ui.run("dimensao", lambda: U.dimension(df, f, m, n or None, col, px, ui.name()), disabled=not f)


def associacao():
    from engines import patterns as P
    ui.header("🛒", "Associação e sequências", "Association & sequences", "Que itens aparecem juntos (regras «quem compra A também compra B») e por que ordem acontecem.", "Which items occur together (“those who buy A also buy B”) and in what order.")
    ui.demo_bar("associacao")
    w, df = ui.Ctl("associacao"), ui.D()
    k = DT.kinds(df)
    ca = [c for c in df if k[c] not in ("const", "date", "text")]
    o = {"rules": tr("Regras de associação", "Association rules"), "seq": tr("Padrões sequenciais", "Sequential patterns")}
    t = st.segmented_control(tr("Análise", "Analysis"), list(o), format_func=o.get, default="rules", key="assoc_t") or "rules"
    it = ui.guess(df, "produto", "item", "artigo", "product", among=ca)
    if t == "rules":
        fm = {"long": tr("Uma linha por item", "One row per item"), "list": tr("Uma linha por transação, itens separados", "One row per transaction, delimited items")}
        c = st.columns(3)
        z = w.select("fm", tr("Formato dos dados", "Data format"), fm, "long", fm.get, where=c[0])
        kw = {}
        if z == "long":
            kw["tid"] = w.select("tid", tr("Transação", "Transaction"), ca, ui.guess(df, "fatura", "transac", "pedido", "invoice", "order", among=ca), where=c[1])
            kw["item"] = w.select("it", "Item", ca, it, where=c[2])
        else:
            kw["basket"] = w.select("bk", tr("Coluna com a lista de itens", "Column with the item list"), [x for x in df if not pd.api.types.is_numeric_dtype(df[x])], where=c[1])
            kw["sep"] = w.text("sep", tr("Separador", "Separator"), ",", where=c[2]) or ","
        c = st.columns(5)
        ag = {"fpgrowth": "FP-Growth", "apriori": "Apriori"}
        kw["algo"] = w.select("al", tr("Algoritmo", "Algorithm"), ag, "fpgrowth", ag.get, where=c[0])
        kw["minsup"] = w.slider("s", tr("Suporte mínimo (%)", "Minimum support (%)"), .1, 30.0, 2.0, .1, where=c[1], help=tr("Em que percentagem das transações tem de aparecer a combinação.", "Share of transactions in which the combination must occur.")) / 100
        kw["minconf"] = w.slider("c", tr("Confiança mínima (%)", "Minimum confidence (%)"), 5, 95, 30, where=c[2]) / 100
        kw["minlift"] = w.slider("l", tr("Lift mínimo", "Minimum lift"), 1.0, 5.0, 1.1, .1, where=c[3])
        kw["maxlen"] = w.slider("ml", tr("Máximo de itens", "Maximum items"), 2, 5, 3, where=c[4])
        ui.theory_panel("associacao")
        ui.run("associacao", lambda: P.association(df, dataset=ui.name(), **kw))
    else:
        tm = [c for c in df if k[c] in ("date", "num")]
        if not _need(tm, "É precisa uma coluna de data ou ordem.", "A date or order column is needed."):
            return
        c = st.columns(5)
        cu = w.select("cu", tr("Cliente / caso", "Customer / case"), ca, ui.guess(df, "cliente", "utilizador", "customer", among=ca), where=c[0])
        ti = w.select("ti", tr("Data ou ordem", "Date or order"), tm, ui.guess(df, "data", "date", among=tm), where=c[1])
        i = w.select("i2", "Item", ca, it, where=c[2])
        s = w.slider("s2", tr("Suporte mínimo (%)", "Minimum support (%)"), 1, 90, 30, where=c[3]) / 100
        ml = w.slider("ml2", tr("Máximo de passos", "Maximum steps"), 2, 5, 3, where=c[4])
        ui.theory_panel("associacao")
        ui.run("sequencias", lambda: P.sequences(df, cu, ti, i, s, ml, ui.name()))


def anomalias():
    from engines import unsupervised as U
    ui.header("🚨", "Deteção de anomalias", "Anomaly detection", "Encontra casos atípicos (fraude, erros, avarias) combinando métodos com definições diferentes e explica porque é que cada um se destaca.", "Finds atypical cases (fraud, errors, failures) by combining methods with different definitions, and explains why each stands out.")
    ui.demo_bar("anomalias")
    w, df = ui.Ctl("anomalias"), ui.D()
    k = DT.kinds(df)
    c = st.columns(3)
    lb = w.select("l", tr("Rótulo para validar (opcional)", "Label for validation (optional)"), [x for x in df if k[x] == "bin"], ui.guess(df, "fraude") if "fraude" in df else None, none=True, where=c[0], help=tr("Não é usado na deteção, só na verificação.", "Not used for detection, only to check."))
    ids = w.select("i", tr("Identificador do caso", "Case identifier"), list(df), next((x for x in df if k[x] == "id"), None), none=True, where=c[1])
    ct = w.slider("c", tr("Percentagem esperada de anomalias", "Expected share of anomalies"), .5, 20.0, 3.0, .5, where=c[2]) / 100
    fs = [x for x in DT.default_features(df, lb) if k[x] != "date"]
    f = w.multi(f"f{lb}", tr("Variáveis", "Variables"), fs)
    ms = w.multi("m", tr("Métodos", "Methods"), U.ANO, ["mad", "maha", "iforest", "lof", "knn_a"], lambda x: tr(*U.ANO[x]))
    ui.theory_panel("anomalias")
    ui.run("anomalias", lambda: U.anomalies(df, f, list(ms), ct, lb, ids, ui.name()), disabled=not (f and ms))


def texto():
    from engines import text as X
    ui.header("💬", "Mineração de texto", "Text mining", "Extrai temas e sentimento de comentários, reclamações ou respostas abertas e treina um classificador se houver rótulos.", "Extracts topics and sentiment from comments, complaints or open answers, and trains a classifier if labels exist.")
    ui.demo_bar("texto")
    w, df = ui.Ctl("texto"), ui.D()
    k = DT.kinds(df)
    tx = [c for c in df if not pd.api.types.is_numeric_dtype(df[c]) and k[c] in ("text", "id", "cat")]
    tx = sorted(tx, key=lambda c: -df[c].dropna().astype(str).str.len().mean())
    if not _need(tx, "Não há colunas de texto.", "No text columns."):
        return
    c = st.columns(4)
    co = w.select("c", tr("Coluna de texto", "Text column"), tx, tx[0], where=c[0])
    o = {"nmf": tr("NMF (textos curtos)", "NMF (short texts)"), "lda": tr("LDA (textos longos)", "LDA (long texts)")}
    tm = w.select("m", tr("Modelo de temas", "Topic model"), o, "nmf", o.get, where=c[1])
    n = int(w.number("n", tr("Número de temas (0 = automático)", "Number of topics (0 = automatic)"), 0, 0, 20, 1, where=c[2]))
    la = {"pt": "Português", "en": "English"}
    lg = w.select("l", tr("Idioma dos textos", "Language of texts"), la, None, la.get, none=tr("(automático)", "(automatic)"), where=c[3], help=tr("Vazio = detetado automaticamente.", "Empty = detected automatically."))
    c = st.columns(3)
    cl = [x for x in df if k[x] in ("cat", "bin", "num") and 2 <= df[x].nunique() <= 15 and x != co]
    tg = w.select("t", tr("Classe a prever a partir do texto (opcional)", "Class to predict from text (optional)"), cl, ui.guess(df, "tema", "categoria", among=cl) if cl else None, none=True, where=c[0])
    gr = w.select("g", tr("Comparar sentimento por (opcional)", "Compare sentiment by (optional)"), cl, None, none=True, where=c[1])
    es = w.text("es", tr("Palavras a ignorar, separadas por vírgulas", "Words to ignore, comma-separated"), "", where=c[2])
    ui.theory_panel("texto")
    ui.run("texto", lambda: X.text_mining(df, co, n or None, tm, tg, gr, lg, es, ui.name()))


def recomendacao():
    from engines import patterns as P
    ui.header("⭐", "Sistemas de recomendação", "Recommender systems", "Sugere a cada utilizador os itens de que deverá gostar, a partir das avaliações de todos.", "Suggests items each user is likely to enjoy, from everyone's ratings.")
    ui.demo_bar("recomendacao")
    w, df = ui.Ctl("recomendacao"), ui.D()
    k = DT.kinds(df)
    ca, nu = [c for c in df if k[c] in ("cat", "id", "num")], DT.numeric_cols(df)
    if not _need(len(ca) >= 2 and nu, "São precisas colunas de utilizador, item e avaliação.", "User, item and rating columns are needed."):
        return
    c = st.columns(5)
    u = w.select("u", tr("Utilizador", "User"), ca, ui.guess(df, "utilizador", "cliente", "user", among=ca), where=c[0])
    i = w.select("i", "Item", ca, ui.guess(df, "produto", "item", "filme", among=ca), where=c[1])
    r = w.select("r", tr("Avaliação", "Rating"), nu, ui.guess(df, "avalia", "rating", "nota", "quantidade", among=nu), where=c[2])
    a = w.select("a", tr("Método", "Method"), P.REC, None, lambda x: tr(*P.REC[x]), none=tr("(automático)", "(automatic)"), where=c[3], help=tr("Vazio = o de menor erro na validação.", "Empty = lowest validation error."))
    us = sorted(df[u].dropna().astype(str).unique())[:3000]
    tu = w.select(f"tu{u}", tr("Recomendar a", "Recommend to"), us, where=c[4])
    ui.theory_panel("recomendacao")
    ui.run("recomendacao", lambda: P.recommend(df, u, i, r, a, tu, dataset=ui.name()))


def rfm():
    from engines import patterns as P
    ui.header("💎", "Valor do cliente: RFM, coortes e ABC", "Customer value: RFM, cohorts & ABC", "Segmenta clientes pelo que compraram, quando e quanto, e mede quantos voltam.", "Segments customers by what they bought, when and how much, and measures how many return.")
    ui.demo_bar("rfm")
    w, df = ui.Ctl("rfm"), ui.D()
    k = DT.kinds(df)
    ca, da, nu = [c for c in df if k[c] in ("cat", "id", "num")], [c for c in df if k[c] == "date"], DT.numeric_cols(df)
    if not _need(da and nu and ca, "São precisas colunas de cliente, data e valor (transações).", "Customer, date and value columns are needed (transactions)."):
        return
    c = st.columns(4)
    cu = w.select("c", tr("Cliente", "Customer"), ca, ui.guess(df, "cliente", "customer", among=ca), where=c[0])
    d = w.select("d", tr("Data", "Date"), da, where=c[1])
    v = w.select("v", tr("Valor", "Value"), nu, "valor" if "valor" in nu else ui.guess(df, "valor", "total", "amount", among=nu), where=c[2])
    o = w.select("o", tr("Fatura (opcional)", "Invoice (optional)"), ca, ui.guess(df, "fatura", "invoice", among=ca), none=True, where=c[3])
    ui.theory_panel("rfm")
    ui.run("rfm", lambda: P.rfm(df, cu, d, v, o, ui.name()))


def redes():
    from engines import patterns as P
    ui.header("🕸️", "Análise de redes", "Network analysis", "Quem influencia, quem liga grupos e que comunidades existem, a partir de ligações entre pessoas, empresas ou produtos.", "Who influences, who bridges groups and which communities exist, from links between people, firms or products.")
    ui.demo_bar("redes")
    w, df = ui.Ctl("redes"), ui.D()
    k = DT.kinds(df)
    ca, nu = [c for c in df if k[c] in ("cat", "id", "bin") or (k[c] == "num" and df[c].nunique() > 10)], DT.numeric_cols(df)
    if not _need(len(ca) >= 2, "São precisas duas colunas: origem e destino.", "Two columns are needed: source and target."):
        return
    c = st.columns(4)
    s = w.select("s", tr("Origem", "Source"), ca, ui.guess(df, "origem", "source", "de", among=ca), where=c[0])
    t = w.select("t", tr("Destino", "Target"), ca, ui.guess(df, "destino", "target", among=[x for x in ca if x != s]), where=c[1])
    g = w.select("g", tr("Peso (opcional)", "Weight (optional)"), nu, ui.guess(df, "mensagens", "peso", "weight", among=nu) if nu else None, none=True, where=c[2])
    dr = w.toggle("d", tr("Ligações com direção", "Directed links"), where=c[3])
    ui.theory_panel("redes")
    ui.run("redes", lambda: P.network(df, s, t, g, dr, ui.name()), disabled=s == t)


def influencias():
    from engines import linear as LN
    ui.header("🧭", "Mapa de influências", "Influence map", "Que variável influencia mais as restantes? Liga apenas as variáveis que continuam relacionadas depois de descontar todas as outras (correlação parcial), e distingue ligações diretas de indiretas.",
              "Which variable most influences the others? Links only variables still related after removing all the others (partial correlation), separating direct from indirect links.")
    ui.demo_bar("influencia")
    w, df = ui.Ctl("influencias"), ui.D()
    k = DT.kinds(df)
    cs = [c for c in df if k[c] in ("num", "bin")]
    if not _need(len(cs) >= 3, "São precisas pelo menos três variáveis numéricas ou sim/não.", "At least three numeric or yes/no variables are needed."):
        return
    c = st.columns([5, 2])
    f = w.multi("f", tr("Variáveis", "Variables"), cs, where=c[0])
    o = {"spearman": tr("Spearman (ordens; robusto)", "Spearman (ranks; robust)"), "pearson": tr("Pearson (linear)", "Pearson (linear)")}
    m = w.select("m", tr("Correlação", "Correlation"), o, "spearman", o.get, where=c[1])
    ui.theory_panel("linear", ["partialcorr", "dominance"])
    ui.run("influencias", lambda: LN.influence(df, f, m, dataset=ui.name()), disabled=len(f) < 3)
