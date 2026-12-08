"""Compreender e preparar: exploração, gráficos livres, preparação e seleção de variáveis."""
import json

import numpy as np
import pandas as pd
import streamlit as st

from core import charts as C
from core import data as DT
from core import ui
from core.i18n import tr
from core.result import Analysis, DataError, num, pct


def explorar():
    from engines import statistics_ as ST
    ui.header("🔎", "Explorar os dados", "Explore the data", "Qualidade, distribuições e relações entre variáveis de qualquer tipo, com leitura automática.", "Quality, distributions and relationships between variables of any type, automatically read.")
    w, df = ui.Ctl("explorar"), ui.D()
    cand = [c for c in df if DT.kind(df[c]) in ("bin", "num", "cat")]
    dem = {"churn": "cancelou", "casas": "preco_eur", "fraude": "fraude"}.get(st.session_state.meta.get("demo"))
    t = w.select("t", tr("Variável de interesse (opcional)", "Variable of interest (optional)"), cand, dem, none=True, help=tr("Acrescenta a relação de cada variável com esta.", "Adds each variable's relationship with this one."))
    ui.run("explorar", lambda: ST.explore(df, t, ui.name(), st.session_state.meta.get("legends")))


def graficos():
    ui.header("📊", "Construtor de gráficos", "Chart builder", "Crie um gráfico à medida. Cada um traz uma leitura automática e pode entrar no relatório.", "Build a custom chart. Each comes with an automatic reading and can join the report.")
    w, df = ui.Ctl("graficos"), ui.D()
    k = DT.kinds(df)
    nu, ca, da = DT.numeric_cols(df), [c for c in df if k[c] in ("cat", "bin") and df[c].nunique() <= 60], [c for c in df if k[c] == "date"]
    T = {"bar": tr("Barras: comparar categorias", "Bars: compare categories"), "hist": tr("Histograma: distribuição", "Histogram: distribution"), "box": tr("Caixas: distribuição por grupo", "Boxes: distribution by group"), "scatter": tr("Dispersão: relação entre duas variáveis", "Scatter: relation between two variables"), "line": tr("Linha: evolução no tempo", "Line: evolution over time"), "heat": tr("Mapa de calor: cruzar duas categorias", "Heatmap: cross two categories")}
    c = st.columns(4)
    t = w.select("t", tr("Tipo de gráfico", "Chart type"), T, "bar", T.get, where=c[0])
    ag = {"mean": tr("média", "mean"), "sum": tr("soma", "sum"), "median": tr("mediana", "median"), "count": tr("contagem", "count")}

    def build():
        if t == "bar":
            if not x:
                raise DataError(tr("É precisa uma categoria.", "A category is needed."))
            s = df[x].value_counts() if a == "count" or not y else df.groupby(df[x].astype(str))[y].agg(a).sort_values(ascending=False)
            f, ti = C.bars(s.index[:25], s[:25], x=(f"{ag[a]} · {y}" if y and a != "count" else ag["count"]), text=[num(v, 2) for v in s[:25]]), f"{y if y and a != 'count' else tr('Casos', 'Cases')} {tr('por', 'by')} {x}"
            say = tr(f"O valor mais alto é em **{s.index[0]}** ({num(s.iloc[0], 2)}) e o mais baixo em **{s.index[-1]}** ({num(s.iloc[-1], 2)}).", f"Highest in **{s.index[0]}** ({num(s.iloc[0], 2)}), lowest in **{s.index[-1]}** ({num(s.iloc[-1], 2)}).")
        elif t == "hist":
            if not x:
                raise DataError(tr("É precisa uma variável numérica.", "A numeric variable is needed."))
            v = df[x].dropna()
            f, ti = C.hist(df[x], x, groups=df[g] if g else None), f"{tr('Distribuição de', 'Distribution of')} {x}"
            say = tr(f"Mediana {num(v.median(), 2)}, média {num(v.mean(), 2)}; 90% dos casos entre {num(v.quantile(.05), 2)} e {num(v.quantile(.95), 2)}.", f"Median {num(v.median(), 2)}, mean {num(v.mean(), 2)}; 90% of cases between {num(v.quantile(.05), 2)} and {num(v.quantile(.95), 2)}.")
        elif t == "box":
            if not (x and y):
                raise DataError(tr("São precisas uma categoria e uma variável numérica.", "A category and a numeric variable are needed."))
            m = df.groupby(df[x].astype(str))[y].median().sort_values(ascending=False)
            f, ti = C.box({i: df.loc[df[x].astype(str) == i, y].dropna() for i in m.index[:15]}, y), f"{y} {tr('por', 'by')} {x}"
            say = tr(f"Mediana mais alta em **{m.index[0]}** ({num(m.iloc[0], 2)}); mais baixa em **{m.index[-1]}** ({num(m.iloc[-1], 2)}).", f"Highest median in **{m.index[0]}** ({num(m.iloc[0], 2)}); lowest in **{m.index[-1]}** ({num(m.iloc[-1], 2)}).")
        elif t == "scatter":
            if not (x and y):
                raise DataError(tr("São precisas duas variáveis numéricas.", "Two numeric variables are needed."))
            s = df[list(dict.fromkeys([x, y] + ([g] if g else [])))].dropna()
            s = s.sample(min(2500, len(s)), random_state=0)
            r = s[x].corr(s[y], method="spearman") if x != y else 1
            f, ti = C.scatter(s[x], s[y], s[g] if g else None, xl=x, yl=y), f"{y} × {x}"
            say = tr(f"Correlação de Spearman ρ = **{num(r, 2)}**: relação " + ("forte" if abs(r) > .5 else "moderada" if abs(r) > .3 else "fraca") + (" e positiva." if r > 0 else " e negativa."), f"Spearman ρ = **{num(r, 2)}**: " + ("strong" if abs(r) > .5 else "moderate" if abs(r) > .3 else "weak") + (", positive." if r > 0 else ", negative."))
        elif t == "line":
            if not (x and y):
                raise DataError(tr("São precisas uma data e uma variável numérica.", "A date and a numeric variable are needed."))
            s = df.dropna(subset=[x, y]).set_index(x)
            fq = {"D": "D", "W": "W", "M": "MS", "Q": "QS", "Y": "YS"}[p]
            o = lambda z: getattr(z[y].resample(fq), a)()
            ser = {str(i): o(s[s[g].astype(str) == str(i)]) for i in s[g].astype(str).value_counts().index[:8]} if g else {y: o(s)}
            ix = sorted(set().union(*[v.index for v in ser.values()]))
            f, ti = C.lines(ix, {i: v.reindex(ix) for i, v in ser.items()}, "", f"{ag[a]} · {y}"), f"{y} {tr('ao longo do tempo', 'over time')}"
            v = next(iter(ser.values())).dropna()
            say = tr(f"Passa de {num(v.iloc[0], 1)} para {num(v.iloc[-1], 1)}; máximo em {v.idxmax():%Y-%m-%d} ({num(v.max(), 1)}).", f"From {num(v.iloc[0], 1)} to {num(v.iloc[-1], 1)}; maximum on {v.idxmax():%Y-%m-%d} ({num(v.max(), 1)}).")
        else:
            if not (x and g) or x == g:
                raise DataError(tr("São precisas duas categorias diferentes.", "Two different categories are needed."))
            z = pd.crosstab(df[x].astype(str), df[g].astype(str)) if a == "count" or not y else df.assign(_a=df[x].astype(str), _b=df[g].astype(str)).pivot_table(index="_a", columns="_b", values=y, aggfunc=a)
            z = z.iloc[:20, :20]
            f, ti = C.heat(z, z.columns, z.index, fmt=0 if a == "count" or not y else 1, xl=g, yl=x), f"{x} × {g}"
            i, j = np.unravel_index(np.nanargmax(z.to_numpy(float)), z.shape)
            say = tr(f"O valor mais alto é em **{z.index[i]}** × **{z.columns[j]}** ({num(z.iloc[i, j], 1)}).", f"Highest at **{z.index[i]}** × **{z.columns[j]}** ({num(z.iloc[i, j], 1)}).")
        A = Analysis("grafico", ti, ui.name(), {"type": t, "x": x, "y": y, "group": g, "agg": a}, models=[])
        A.add_fig(ti, f, "", say)
        A.find(say)
        return A
    y = g = None
    a, p = "mean", "M"
    if t in ("bar", "box"):
        x = w.select("xc", tr("Categoria", "Category"), ca, where=c[1])
        y = w.select("y", tr("Valor", "Value"), nu, nu[0] if nu else None, none=t == "bar", where=c[2])
    elif t == "hist":
        x = w.select("xn", tr("Variável", "Variable"), nu, where=c[1])
        g = w.select("g", tr("Comparar grupos", "Compare groups"), ca, none=True, where=c[2])
    elif t == "scatter":
        x = w.select("xn", tr("Eixo X", "X axis"), nu, where=c[1])
        y = w.select("y2", tr("Eixo Y", "Y axis"), nu, nu[-1] if nu else None, where=c[2])
        g = w.select("g", tr("Cor", "Colour"), ca, none=True, where=c[3])
    elif t == "line":
        x = w.select("xd", tr("Data", "Date"), da, where=c[1])
        y = w.select("y", tr("Valor", "Value"), nu, where=c[2])
        g = w.select("g", tr("Separar por", "Split by"), ca, none=True, where=c[3])
        p = w.select("p", tr("Período", "Period"), ["D", "W", "M", "Q", "Y"], "M", {"D": tr("Dia", "Day"), "W": tr("Semana", "Week"), "M": tr("Mês", "Month"), "Q": tr("Trimestre", "Quarter"), "Y": tr("Ano", "Year")}.get)
    else:
        x = w.select("xc", tr("Linhas", "Rows"), ca, where=c[1])
        g = w.select("gh", tr("Colunas", "Columns"), ca, ca[-1] if ca else None, where=c[2])
        y = w.select("yh", tr("Valor (opcional)", "Value (optional)"), nu, none=True, where=c[3])
    if t in ("bar", "line", "heat"):
        a = w.select("a", tr("Cálculo", "Calculation"), ["mean", "sum", "median"] + (["count"] if t != "line" else []), "mean", ag.get)
    ui.run("grafico", build, tr("📊 Criar gráfico", "📊 Create chart"))


def preparacao():
    ss, df = st.session_state, ui.D()
    ui.header("🧹", "Preparação dos dados", "Data preparation", "Cada operação fica registada numa receita que pode anular, descarregar e repetir noutro ficheiro. A imputação, a normalização e a codificação para os modelos são feitas automaticamente dentro da validação, por isso aqui só precisa do que faz sentido para o negócio.",
              "Each operation is logged in a recipe you can undo, download and replay on another file. Imputation, scaling and encoding for models happen automatically inside validation, so here you only need what makes business sense.")
    q = DT.quality(df)
    c = st.columns([1, 3])
    c[0].metric(tr("Qualidade", "Quality"), f"{q['score']:.0f}/100")
    with c[1]:
        if q["issues"]:
            st.markdown(tr("**Problemas detetados**", "**Issues found**"))
            ui.bullets(q["issues"][:8])
        else:
            st.success(tr("Não foram detetados problemas de qualidade.", "No quality issues found."))
    k = DT.kinds(df)
    nu, tx, da = DT.numeric_cols(df), [c for c in df if k[c] in ("cat", "bin", "id", "text") and not pd.api.types.is_numeric_dtype(df[c])], [c for c in df if k[c] == "date"]
    st.subheader(tr("Nova operação", "New operation"))
    op = st.selectbox(tr("Operação", "Operation"), list(DT.OPS), format_func=lambda o: tr(*DT.OPS[o]), key="op")
    p = {}
    with st.container(border=True):
        C2 = {"drop_cols": list(df), "dedupe": list(df), "drop_na": list(df), "impute": [c for c in df if df[c].isna().any()], "clip": nu, "log": nu, "scale": nu, "bin": nu, "type": list(df), "date_parts": da, "unify": tx, "rare": tx, "group": nu}.get(op)
        if C2 is not None and op != "group":
            opt = op in ("dedupe", "drop_na")
            p["cols"] = st.multiselect(tr("Colunas", "Columns") + (tr(" (vazio = todas)", " (empty = all)") if opt else ""), C2, default=C2 if op == "impute" else [], key=f"opc_{op}_{ss.dv}")
        if op == "impute":
            o = {"median": tr("Mediana / moda", "Median / mode"), "mean": tr("Média / moda", "Mean / mode"), "zero": tr("Zero / categoria «em falta»", "Zero / “missing” category"), "interpolate": tr("Interpolação / moda", "Interpolation / mode")}
            p["method"] = st.selectbox(tr("Método (numéricas / categóricas)", "Method (numeric / categorical)"), list(o), format_func=o.get)
            p["flag"] = st.toggle(tr("Criar coluna que assinala a ausência", "Add a missingness flag column"))
        elif op == "clip":
            p["q"] = st.slider(tr("Percentagem a limitar em cada ponta", "Share capped at each end"), 0.005, 0.1, 0.01, 0.005)
        elif op == "scale":
            o = {"z": tr("Padronizar (média 0, desvio 1)", "Standardise (mean 0, SD 1)"), "minmax": tr("Normalizar (0 a 1)", "Normalise (0 to 1)")}
            p["method"] = st.selectbox(tr("Método", "Method"), list(o), format_func=o.get)
        elif op == "bin":
            o = {"quantile": tr("Classes com igual número de casos", "Equal-count classes"), "width": tr("Classes de igual amplitude", "Equal-width classes")}
            p["method"], p["k"] = st.selectbox(tr("Método", "Method"), list(o), format_func=o.get), st.number_input(tr("Número de classes", "Number of classes"), 2, 20, 4)
        elif op == "type":
            o = {"cat": tr("Categoria / texto", "Category / text"), "num": tr("Número", "Number"), "date": tr("Data", "Date")}
            p["to"] = st.selectbox(tr("Novo tipo", "New type"), list(o), format_func=o.get)
        elif op == "filter":
            a, b, d = st.columns(3)
            p["col"] = a.selectbox(tr("Coluna", "Column"), list(df))
            s = df[p["col"]]
            if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
                p["cmp"] = b.selectbox(tr("Condição", "Condition"), [">=", "<=", ">", "<", "=", "≠"])
                p["value"] = str(d.date_input(tr("Data", "Date"), s.median())) if pd.api.types.is_datetime64_any_dtype(s) else d.number_input(tr("Valor", "Value"), value=float(s.median()))
            else:
                o = {"in": tr("é um de", "is one of"), "not in": tr("não é", "is not")}
                p["cmp"] = b.selectbox(tr("Condição", "Condition"), list(o), format_func=o.get)
                p["value"] = d.multiselect(tr("Valores", "Values"), list(s.dropna().astype(str).value_counts().index[:300]))
        elif op == "formula":
            a, b = st.columns([1, 3])
            p["name"] = a.text_input(tr("Nome da nova coluna", "New column name"), "nova")
            p["expr"] = b.text_input(tr("Fórmula", "Formula"), placeholder="[preco_eur] / [area_m2]")
            st.caption(tr("Nomes de colunas entre [ ]. Operações: + − * / ** %, comparações (dão 0 ou 1) e log, log1p, sqrt, abs, exp, round.", "Column names inside [ ]. Operations: + − * / ** %, comparisons (give 0 or 1) and log, log1p, sqrt, abs, exp, round."))
        elif op == "rare":
            p["q"] = st.slider(tr("Juntar em «Outros» categorias com menos de", "Merge into “Other” categories below"), 0.005, 0.2, 0.02, 0.005)
        elif op == "group":
            p["by"] = st.multiselect(tr("Agrupar por", "Group by"), list(df))
            p["cols"] = st.multiselect(tr("Colunas a resumir", "Columns to summarise"), [c for c in nu if c not in p["by"]])
            o = {"mean": tr("Média", "Mean"), "sum": tr("Soma", "Sum"), "median": tr("Mediana", "Median"), "max": tr("Máximo", "Maximum"), "min": tr("Mínimo", "Minimum")}
            p["method"] = st.selectbox(tr("Cálculo", "Calculation"), list(o), format_func=o.get)
        elif op == "sample":
            p["n"] = st.number_input(tr("Número de linhas", "Number of rows"), 10, max(10, len(df)), min(1000, max(10, len(df))))
        if st.button(tr("Aplicar", "Apply"), type="primary"):
            need = op not in ("dedupe", "drop_na", "filter", "formula", "group", "sample")
            if (need and not p.get("cols")) or (op == "group" and not p["by"]) or (op == "filter" and p["value"] == []):
                st.warning(tr("Escolha as colunas ou os valores.", "Choose the columns or values."))
            else:
                try:
                    new = DT.apply_op(df, op, p)
                    ss.df, ss.ops = new, ss.ops + [{"op": op, "params": p}]
                    ui.touch()
                    st.toast(f"{num(len(df))}×{df.shape[1]} → {num(len(new))}×{new.shape[1]}")
                    st.rerun()
                except DataError as e:
                    st.warning(str(e))
                except Exception as e:
                    st.error(tr(f"Operação não aplicada: {e}", f"Operation not applied: {e}"))
    st.subheader(tr("Receita", "Recipe") + f" ({len(ss.ops)})")
    for i, o in enumerate(ss.ops):
        st.markdown(f"{i + 1}. **{tr(*DT.OPS[o['op']])}** · " + ", ".join(f"{a}: {b}" for a, b in o["params"].items() if b not in ([], None, False)))
    c = st.columns(4)
    if c[0].button(tr("↩️ Anular a última", "↩️ Undo last"), disabled=not ss.ops, width="stretch"):
        _replay(ss.ops[:-1])
    if c[1].button(tr("🔄 Voltar ao original", "🔄 Back to original"), disabled=not ss.ops, width="stretch"):
        _replay([])
    c[2].download_button(tr("⬇️ Receita (JSON)", "⬇️ Recipe (JSON)"), json.dumps(ss.ops, ensure_ascii=False, indent=2, default=str), "receita.json", disabled=not ss.ops, width="stretch", on_click="ignore")
    c[3].download_button(tr("⬇️ Dados preparados (CSV)", "⬇️ Prepared data (CSV)"), lambda: ui.D().to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), ui.slug(ui.name()) + "_preparado.csv", width="stretch", on_click="ignore")
    f = st.file_uploader(tr("Aplicar uma receita guardada", "Apply a saved recipe"), type="json")
    if f and st.button(tr("Aplicar receita", "Apply recipe")):
        try:
            _replay(ss.ops + [o for o in json.loads(f.getvalue()) if o.get("op") in DT.OPS])
        except (ValueError, AttributeError, TypeError):
            st.warning(tr("O ficheiro não é uma receita válida.", "The file is not a valid recipe."))
    st.dataframe(df.head(200), width="stretch", height=280)


def _replay(ops):
    ss = st.session_state
    d = ss.raw
    try:
        for o in ops:
            d = DT.apply_op(d, o["op"], o["params"])
    except Exception as e:
        st.warning(tr(f"A receita não é aplicável a estes dados: {e}", f"The recipe does not apply to this data: {e}"))
        return
    ss.df, ss.ops = d, ops
    ui.touch()
    st.rerun()


def selecao():
    from engines import unsupervised as U
    ui.header("🎯", "Seleção de variáveis", "Feature selection", "Que variáveis ajudam mesmo a prever o alvo, e quais são redundantes? Junta quatro critérios numa só ordenação.", "Which features really help predict the target, and which are redundant? Four criteria in one ranking.")
    ui.demo_bar("selecao")
    w, df = ui.Ctl("selecao"), ui.D()
    t = w.select("t", tr("Variável-alvo", "Target"), [c for c in df if DT.kind(df[c]) in ("num", "bin", "cat")], ui.guess(df, "cancelou", "fraude", "preco", "diagnostico", "progressao", "especie", "produtor", "target", "alvo"))
    fs = [c for c in DT.default_features(df) if c != t]
    f = w.multi("f", tr("Variáveis a avaliar", "Features to assess"), fs)
    ui.theory_panel("preparar", ["mi", "lasso", "rf_c", "perm"])
    ui.run("selecao", lambda: U.select_features(df, t, f, ui.name()), disabled=not (t and f))
