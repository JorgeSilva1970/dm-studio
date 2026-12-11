"""Testar e decidir: testes de hipóteses e A/B, regressão explicativa, causalidade, semissupervisionada e bandits."""
import pandas as pd
import streamlit as st

from core import data as DT
from core import ui
from core.i18n import tr
from core.result import DataError


def testes():
    from engines import statistics_ as ST
    ui.header("🧪", "Testes de hipóteses e A/B", "Hypothesis & A/B tests", "Escolhe o teste adequado aos dados, mostra a dimensão do efeito e traduz o valor p.", "Picks the right test, shows the effect size and translates the p-value.")
    ui.demo_bar("testes")
    w, df = ui.Ctl("testes"), ui.D()
    k = DT.kinds(df)
    a1, a2 = st.tabs([tr("Relação entre duas variáveis", "Relationship between two variables"), tr("Teste A/B", "A/B test")])
    with a1:
        cs = [c for c in df if k[c] in ("num", "cat", "bin")]
        if len(cs) < 2:
            st.info(tr("São precisas duas colunas numéricas ou categóricas.", "Two numeric or categorical columns are needed."))
        else:
            c = st.columns(3)
            a = w.select("a", tr("Variável 1", "Variable 1"), cs, ui.guess(df, "contrato", "recebeu", "grupo", "zona", among=cs), where=c[0])
            rest = [x for x in cs if x != a]
            b = w.select(f"b{a}", tr("Variável 2", "Variable 2"), rest, ui.guess(df, "cancelou", "gasto_post", "satisf", "preco", among=rest), where=c[1])
            al = w.select("al", tr("Nível de significância", "Significance level"), [.01, .05, .1], .05, lambda v: f"{100 * v:g}%", where=c[2])
            ui.theory_panel("testes")
            ui.run("teste", lambda: ST.hypothesis(df, a, b, al, ui.name()), tr("▶️ Testar", "▶️ Test"))
    with a2:
        st.markdown(tr("Indique quantas pessoas viram cada versão e quantas converteram, ou calcule a partir dos dados abertos.", "Enter how many people saw each version and how many converted, or compute from the open data."))
        bi = [c for c in df if k[c] == "bin"]
        src = {"man": tr("Escrever os valores", "Type the values"), "data": tr("Usar os dados abertos", "Use the open data")}
        s = w.select("src", tr("Origem dos valores", "Source of values"), src if len(bi) >= 2 else ["man"], "man", src.get)
        if s == "man":
            c = st.columns(4)
            v = [int(w.number(x, l, d, 0, step=1, where=c[i])) for i, (x, l, d) in enumerate((("n1", tr("Visitantes A", "Visitors A"), 2400), ("c1", tr("Conversões A", "Conversions A"), 192), ("n2", tr("Visitantes B", "Visitors B"), 2380), ("c2", tr("Conversões B", "Conversions B"), 238)))]
        else:
            c = st.columns(3)
            g = w.select("g", tr("Grupo (A/B)", "Group (A/B)"), bi, where=c[0])
            o = [x for x in bi if x != g]
            y = w.select(f"y{g}", tr("Conversão", "Conversion"), o, ui.guess(df, "converteu", "cancelou", among=o), where=c[1])
            ps = sorted(df[y].dropna().astype(str).unique())
            p = w.select(f"p{y}", tr("Valor que conta como conversão", "Value counted as conversion"), ps, next((x for x in ps if x.lower() in ("sim", "1", "1.0", "yes")), ps[-1]), where=c[2])
            z = df[[g, y]].dropna()
            gs = sorted(z[g].astype(str).unique())
            v = []
            for i in gs:
                q = z[z[g].astype(str) == i]
                v += [len(q), int((q[y].astype(str) == p).sum())]
            st.caption(f"A = {gs[0]}: {v[1]}/{v[0]} · B = {gs[1]}: {v[3]}/{v[2]}")
        ui.run("ab", lambda: ST.ab_test(*v, dataset=ui.name()), tr("▶️ Analisar o teste A/B", "▶️ Analyse the A/B test"))


def regressao_explicativa():
    from engines import statistics_ as ST
    ui.header("🔍", "Regressão logística e de contagens", "Logistic & count regression", "Para resultados sim/não (logística) ou contagens (Poisson, binomial negativa). Para um resultado numérico contínuo, a página **Regressão linear** tem a equação, a importância relativa e a procura da melhor equação. Mede o efeito de cada variável mantendo as outras constantes, com valor p, intervalo de confiança e verificação dos pressupostos. Para prever, use Regressão ou Classificação.", "Measures each variable's effect holding the others constant, with p-value, confidence interval and assumption checks. To predict, use Regression or Classification.")
    ui.demo_bar("regressao_inf")
    w, df = ui.Ctl("reginf"), ui.D()
    k = DT.kinds(df)
    cs = [c for c in df if k[c] in ("num", "bin")]
    if not cs:
        st.info(tr("É precisa uma coluna numérica ou binária.", "A numeric or binary column is needed."))
        return
    c = st.columns([2, 2, 4])
    t = w.select("t", tr("Variável dependente", "Dependent variable"), cs, ui.guess(df, "preco", "cancelou", "progressao", "gasto_posterior", among=cs), where=c[0])
    o = {"auto": tr("Automático", "Automatic"), "ols": tr("Linear (OLS)", "Linear (OLS)"), "logit": tr("Logística", "Logistic"), "poisson": "Poisson", "negbin": tr("Binomial negativa", "Negative binomial")}
    fm = w.select("f", tr("Modelo", "Model"), o, "auto", o.get, where=c[1])
    f = w.multi(f"x{t}", tr("Variáveis explicativas", "Explanatory variables"), [x for x in DT.default_features(df) if x != t and k[x] != "date"], where=c[2])
    ui.theory_panel("regressao", ["ols", "logreg", "poisson", "negbin"])
    ui.run("regressao_inf", lambda: ST.inference(df, t, f, fm, ui.name()), disabled=not f)


def causal():
    from engines import statistics_ as ST
    ui.header("⚖️", "Inferência causal", "Causal inference", "A campanha, a formação ou a medida **provocou** o resultado? Corrige as diferenças que já existiam entre quem a recebeu e quem não a recebeu.", "Did the campaign, training or measure **cause** the result? Corrects pre-existing differences between those who received it and those who did not.")
    ui.demo_bar("causal")
    w, df = ui.Ctl("causal"), ui.D()
    k = DT.kinds(df)
    bi = [c for c in df if k[c] == "bin"]
    nu = [c for c in df if k[c] in ("num", "bin")]
    a1, a2 = st.tabs([tr("Ajuste por variáveis de confusão", "Adjust for confounders"), tr("Diferenças em diferenças", "Difference-in-differences")])
    with a1:
        if not bi or len(nu) < 2:
            st.info(tr("São precisas uma coluna de tratamento com dois valores e um resultado.", "A two-valued treatment column and an outcome are needed."))
        else:
            c = st.columns([2, 2, 4])
            t = w.select("t", tr("Tratamento (dois valores)", "Treatment (two values)"), bi, ui.guess(df, "recebeu", "trat", "app_digital", among=bi), where=c[0])
            ro = [x for x in nu if x != t]
            y = w.select(f"y{t}", tr("Resultado", "Outcome"), ro, ui.guess(df, "gasto_posterior", "cancelou", "satisf", among=ro), where=c[1])
            fs = [x for x in DT.default_features(df) if x not in (t, y) and k[x] != "date"]
            x = w.multi(f"x{t}{y}", tr("Variáveis de confusão (medidas antes)", "Confounders (measured before)"), fs, [i for i in fs if i != "converteu"], where=c[2], help=tr("Inclua o que influencia tanto o tratamento como o resultado. Exclua o que foi medido depois.", "Include what influences both treatment and outcome. Exclude anything measured afterwards."))
            ui.theory_panel("causal")
            ui.run("causal", lambda: ST.causal(df, t, y, x, dataset=ui.name()), tr("▶️ Estimar o efeito", "▶️ Estimate the effect"), disabled=not x)
    with a2:
        n2 = [c for c in df if k[c] == "num"]
        if len(bi) < 2 or not n2:
            st.info(tr("São precisos um grupo (tratado/controlo), um período (antes/depois) e um resultado numérico. Abra a base «Formação em lojas».", "A group (treated/control), a period (before/after) and a numeric outcome are needed. Open the “Store training” dataset."))
        else:
            c = st.columns(5)
            y = w.select("dy", tr("Resultado", "Outcome"), n2, ui.guess(df, "satisf", "gasto_posterior", among=n2), where=c[0])
            g = w.select("dg", tr("Grupo", "Group"), bi, ui.guess(df, "grupo", "group", among=bi), where=c[1])
            rp = [x for x in bi if x != g]
            p = w.select(f"dp{g}", tr("Antes/depois", "Before/after"), rp, ui.guess(df, "depois", "post", among=rp), where=c[2])
            rt = [x for x in df if k[x] in ("num", "date") and x != y]
            ti = w.select(f"dt{y}", tr("Período (opcional)", "Period (optional)"), rt, ui.guess(df, "mes", "data", among=rt) if rt else None, none=True, where=c[3])
            un = w.select("du", tr("Unidade repetida (opcional)", "Repeated unit (optional)"), [x for x in df if k[x] in ("cat", "id")], ui.guess(df, "loja", "unidade"), none=True, where=c[4])
            ui.run("did", lambda: ST.diff_in_diff(df, y, g, p, ti, un, ui.name()), tr("▶️ Estimar o efeito", "▶️ Estimate the effect"))


def semi():
    from engines import learning as Q
    ui.header("🌗", "Aprendizagem semissupervisionada", "Semi-supervised learning", "Quando só alguns casos têm rótulo: aproveita os restantes, sugere-lhes uma classe e mede se isso compensa.", "When only some cases are labelled: uses the rest, suggests a class for them and measures whether it pays off.")
    ui.demo_bar("classificacao")
    w, df = ui.Ctl("semi"), ui.D()
    k = DT.kinds(df)
    cs = [c for c in df if k[c] in ("bin", "cat") and df[c].nunique() <= 15]
    if not cs:
        st.info(tr("É precisa uma coluna de classe com 2 a 15 valores.", "A class column with 2 to 15 values is needed."))
        return
    c = st.columns([2, 5])
    t = w.select("t", tr("Classe (pode ter valores em falta)", "Class (may have missing values)"), cs, ui.guess(df, "cancelou", "produtor", "especie", "diagnostico", "fraude", among=cs), where=c[0])
    f = w.multi(f"f{t}", tr("Variáveis", "Features"), [x for x in DT.default_features(df) if x != t and k[x] != "date"], where=c[1])
    ui.theory_panel("semi")
    ui.run("semi", lambda: Q.semi(df, t, f, dataset=ui.name()), disabled=not f)


def bandits():
    from engines import learning as Q
    ui.header("🎰", "Decisão sequencial (bandits)", "Sequential decisions (bandits)", "Simula estratégias que aprendem qual é a melhor opção enquanto a usam, e compara-as com o teste A/B clássico. Não precisa de dados.", "Simulates strategies that learn the best option while using it, versus the classic A/B test. No data needed.")
    w = ui.Ctl("bandits")
    c = st.columns([4, 2])
    r = w.text("r", tr("Taxas de sucesso de cada opção, em % e separadas por ponto e vírgula", "Success rate of each option, in % and separated by semicolons"), "4; 5; 6,5", where=c[0])
    n = w.slider("n", tr("Utilizadores", "Users"), 500, 20000, 5000, 500, where=c[1])
    ui.theory_panel("semi", ["bandit"])

    def go():
        try:
            p = [float(x.strip().replace(",", ".")) / 100 for x in r.split(";") if x.strip()]
        except ValueError:
            raise DataError(tr("Escreva números separados por ponto e vírgula.", "Type numbers separated by semicolons.")) from None
        if len(p) > 8:
            raise DataError(tr("No máximo 8 opções.", "At most 8 options."))
        return Q.bandits(p, n)
    ui.run("bandits", go, tr("▶️ Simular", "▶️ Simulate"))
