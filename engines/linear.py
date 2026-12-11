"""Regressão linear simples e múltipla, importância relativa das variáveis, procura da melhor equação e mapa de influências.

- Importância relativa: análise de dominância (Budescu, 1993; Azen & Budescu, 2003), também chamada LMG (Lindeman, Merenda & Gold, 1980):
  o R² do modelo é repartido pela média dos ganhos de R² de cada variável em todos os subconjuntos das outras.
  A soma das partes é exatamente o R². Exata até 12 variáveis; acima disso é estimada por permutações (valores de Shapley).
- Melhor equação: seleção passo a passo (forward-backward) por BIC ou AIC, com termos quadráticos e interações opcionais
  (respeitando a hierarquia) e logaritmo do alvo, comparada por validação cruzada contra o modelo com todas as variáveis.
- Mapa de influências: correlações parciais (cada par, descontando todas as outras variáveis), a partir da matriz de precisão.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from core import charts as C
from core.data import default_features, kind, need
from core.i18n import tr
from core.result import Analysis, DataError, join, num, pct, pval

warnings.filterwarnings("ignore", module="statsmodels")


# ============================================================================= desenho do modelo
def spec(df: pd.DataFrame, features: list[str]):
    """Termos principais: numéricas (centradas) e categóricas (categoria mais frequente como referência)."""
    T, out = [], []
    for c in features:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            out.append(c)
            continue
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 1:
            T.append({"t": "num", "c": c, "m": float(s.mean()), "sd": float(s.std() or 1)})
        elif not pd.api.types.is_numeric_dtype(s) and 2 <= s.nunique() <= 15:
            vc = s.astype(str).value_counts()
            T.append({"t": "cat", "c": c, "ref": vc.index[0], "lv": list(vc.index[1:])})
        else:
            out.append(c)
    return T, out


def tname(t) -> str:
    return {"num": lambda: t["c"], "sq": lambda: f"{t['c']}²", "int": lambda: f"{t['a']} × {t['b']}", "cat": lambda: t["c"]}[t["t"]]()


def cols_of(t) -> list[str]:
    return [f"{t['c']} = {l}" for l in t["lv"]] if t["t"] == "cat" else [tname(t)]


def design(df: pd.DataFrame, terms) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for t in terms:
        if t["t"] == "num":
            X[t["c"]] = df[t["c"]].astype(float)
        elif t["t"] == "sq":
            X[tname(t)] = (df[t["c"]].astype(float) - t["m"]) ** 2
        elif t["t"] == "int":
            X[tname(t)] = (df[t["a"]].astype(float) - t["ma"]) * (df[t["b"]].astype(float) - t["mb"])
        else:
            s = df[t["c"]].astype(str)
            for l in t["lv"]:
                X[f"{t['c']} = {l}"] = (s == l).astype(float)
    return X


def extra_terms(df, y, main, k_int=6):
    """Curvas (quadrados centrados) e interações entre as numéricas mais associadas ao alvo."""
    nu = [t for t in main if t["t"] == "num" and df[t["c"]].nunique() > 5]
    sq = [{"t": "sq", "c": t["c"], "m": t["m"]} for t in nu]
    top = sorted(nu, key=lambda t: -abs(np.corrcoef(df[t["c"]], y)[0, 1]))[:k_int]
    it = [{"t": "int", "a": a["c"], "b": b["c"], "ma": a["m"], "mb": b["m"]} for a, b in itertools.combinations(top, 2)]
    return sq + it


def parents(t):
    return {t["c"]} if t["t"] == "sq" else {t["a"], t["b"]} if t["t"] == "int" else set()


def _ols(X, y):
    """Ajuste rápido por mínimos quadrados: devolve SSE e número de parâmetros."""
    Z = np.c_[np.ones(len(y)), X] if X.shape[1] else np.ones((len(y), 1))
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ b
    return float(e @ e), np.linalg.matrix_rank(Z), b


def ic(sse, n, k, crit):
    return n * np.log(max(sse, 1e-300) / n) + (np.log(n) if crit == "bic" else 2) * k


def stepwise(df, y, cand, crit="bic", start=None):
    """Seleção forward-backward por critério de informação, respeitando a hierarquia (interação só com os efeitos principais)."""
    n = len(y)
    D = {tname(t): design(df, [t]).to_numpy() for t in cand}
    cur = list(start or [])

    def score(ts):
        X = np.hstack([D[tname(t)] for t in ts]) if ts else np.zeros((n, 0))
        s, k, _ = _ols(X, y)
        return ic(s, n, k, crit)
    best = score(cur)
    for _ in range(4 * len(cand)):
        have = {t["c"] for t in cur if t["t"] in ("num", "cat")}
        mains = {t["c"]: t for t in cand if t["t"] in ("num", "cat")}
        # uma curva ou interação pode entrar com os efeitos principais que lhe faltam (hierarquia respeitada)
        moves = [("+", [mains[c] for c in sorted(parents(t) - have) if c in mains] + [t]) for t in cand if t not in cur and parents(t) <= set(mains)]
        moves += [("-", t) for t in cur if not (t["t"] in ("num", "cat") and any(t["c"] in parents(u) for u in cur))]
        sc = [(score(cur + t if m == "+" else [u for u in cur if u is not t]), m, t) for m, t in moves]
        if not sc:
            break
        s, m, t = min(sc, key=lambda x: x[0])
        if s >= best - 1e-9:
            break
        best, cur = s, (cur + t if m == "+" else [u for u in cur if u is not t])
    return cur


def cv_rmse(df, y_raw, terms, logy=False, k=5):
    from sklearn.model_selection import KFold
    X = design(df, terms).to_numpy()
    y = np.log(y_raw) if logy else y_raw
    e = []
    for a, b in KFold(k, shuffle=True, random_state=0).split(X):
        _, _, beta = _ols(X[a], y[a])
        p = np.c_[np.ones(len(b)), X[b]] @ beta
        if logy:
            sm = np.mean(np.exp(y[a] - np.c_[np.ones(len(a)), X[a]] @ beta))       # correção de Duan
            p = np.exp(p) * sm
        e.append(y_raw[b] - p)
    e = np.concatenate(e)
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))


# ============================================================================= importância relativa
def dominance(X: pd.DataFrame, y, groups: dict[str, list[str]], max_exact=12, perms=400):
    """Dominância geral (LMG). groups: nome -> colunas do desenho. Devolve Series com a parte do R² de cada grupo."""
    names = list(groups)
    p = len(names)
    Z = np.c_[np.ones(len(y)), X.to_numpy(float)]
    G, g, yy = Z.T @ Z, Z.T @ y, float(y @ y)
    sst = float(((y - y.mean()) ** 2).sum())
    idx = {k: [0] + [1 + list(X.columns).index(c) for c in v] for k, v in groups.items()}
    memo = {}

    def r2(S):
        S = frozenset(S)
        if S not in memo:
            cols = sorted({0} | {i for k in S for i in idx[names[k]]})
            b = np.linalg.lstsq(G[np.ix_(cols, cols)], g[cols], rcond=None)[0]
            memo[S] = 1 - (yy - b @ g[cols]) / sst if sst > 0 else 0.0
        return memo[S]
    out = np.zeros(p)
    if p <= max_exact:
        from math import comb
        for j in range(p):
            rest = [i for i in range(p) if i != j]
            for k in range(p):
                out[j] += np.mean([r2(set(S) | {j}) - r2(S) for S in itertools.combinations(rest, k)]) / p if comb(p - 1, k) else 0
        exact = True
    else:
        r = np.random.default_rng(0)
        for _ in range(perms):
            S, prev = set(), 0.0
            for j in r.permutation(p):
                S.add(j)
                v = r2(S)
                out[j] += v - prev
                prev = v
        out /= perms
        exact = False
    return pd.Series(out, names).sort_values(ascending=False), r2(range(p)), exact


# ============================================================================= página: regressão linear
def linear(df, target, features=None, search=True, crit="bic", curves=True, logy="auto", dataset="") -> Analysis:
    import plotly.graph_objects as go
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import OLSInfluence
    from statsmodels.stats.stattools import durbin_watson, jarque_bera
    if target not in df or not pd.api.types.is_numeric_dtype(df[target]) or df[target].nunique() <= 2:
        raise DataError(tr("A variável dependente tem de ser numérica e contínua. Para uma variável sim/não use a Classificação ou a Regressão logística.", "The dependent variable must be numeric and continuous. For yes/no use Classification or logistic regression."))
    features = [c for c in (features or default_features(df, target)) if c != target and kind(df[c]) not in ("id", "text", "const")]
    main, out = spec(df, features)
    if not main:
        raise DataError(tr("Escolha pelo menos uma variável explicativa numérica ou categórica.", "Choose at least one numeric or categorical predictor."))
    d = df[[target] + [t["c"] for t in main]].dropna().reset_index(drop=True)
    n0 = len(df)
    main, _ = spec(d, [t["c"] for t in main])
    k_cols = sum(len(cols_of(t)) for t in main)
    need(d, max(10, k_cols + 10))
    y = d[target].to_numpy(float)
    simple = len(main) == 1 and main[0]["t"] == "num"
    A = Analysis("linear", (tr("Regressão linear simples", "Simple linear regression") if simple else tr("Regressão linear múltipla", "Multiple linear regression")) + f": {target}", dataset,
                 {"target": target, "features": [t["c"] for t in main], "search": search, "crit": crit, "curves": curves, "logy": logy}, models=["linsimple" if simple else "ols", "dominance"])
    if out:
        A.warn(tr(f"Não entram no modelo (datas, identificadores, texto ou mais de 15 categorias): {join(out)}.", f"Not used (dates, identifiers, text or more than 15 categories): {join(out)}."))
    if n0 > len(d):
        A.warn(tr(f"{num(n0 - len(d))} linhas com valores em falta foram excluídas.", f"{num(n0 - len(d))} rows with missing values were excluded."))

    # ------------------------------------------------ escolha da equação
    cands = {tr("Todas as variáveis", "All variables"): (main, False)}
    if search and not simple:
        cands[tr(f"Seleção passo a passo ({crit.upper()})", f"Stepwise selection ({crit.upper()})")] = (stepwise(d, y, main + (extra_terms(d, y, main) if curves else []), crit), False)
    if simple and curves and d[main[0]["c"]].nunique() > 5:
        cands[tr("Com curva (termo quadrático)", "With curve (quadratic term)")] = (main + [{"t": "sq", "c": main[0]["c"], "m": main[0]["m"]}], False)
    pos = (y > 0).all()
    if pos and (logy is True or (logy == "auto" and stats.skew(y) > .75)):
        base = list(cands.values())[-1][0]
        lt = stepwise(d, np.log(y), main + (extra_terms(d, np.log(y), main) if curves and not simple else []), crit) if search and not simple else base
        cands[tr(f"Logaritmo de {target}", f"Log of {target}")] = (lt or base, True)
    rows = []
    for nm, (ts, lg) in cands.items():
        if not ts:
            continue
        X = design(d, ts).to_numpy()
        sse, k, _ = _ols(X, np.log(y) if lg else y)
        rm, ma = cv_rmse(d, y, ts, lg)
        yy = np.log(y) if lg else y
        r2 = 1 - sse / ((yy - yy.mean()) ** 2).sum()
        rows.append((nm, ts, lg, len(ts), k - 1, 1 - (1 - r2) * (len(y) - 1) / max(len(y) - k, 1), ic(sse, len(y), k, "aic"), ic(sse, len(y), k, "bic"), rm, ma))
    R = pd.DataFrame(rows, columns=["nm", "ts", "lg", "nt", "np", "r2a", "aic", "bic", "rmse", "mae"])
    full = R.iloc[0]
    # a de menor erro em dados novos; com erro praticamente igual (até 1% acima), a mais simples
    best = R[R.rmse <= 1.01 * R.rmse.min()].sort_values(["np", "rmse"]).iloc[0]
    terms, lg = best.ts, bool(best.lg)
    if len(R) > 1:
        A.add_tab(tr("Comparação de equações", "Equation comparison"), pd.DataFrame({tr("Modelo", "Model"): R.nm, tr("Termos", "Terms"): R.nt, tr("Coeficientes", "Coefficients"): R.np, tr("R² ajustado", "Adjusted R²"): R.r2a.round(3), "AIC": R.aic.round(1), "BIC": R.bic.round(1),
                                                                                         tr("Erro médio em dados novos (RMSE, validação cruzada)", "Error on new data (RMSE, cross-validation)"): R.rmse.round(3), "MAE (CV)": R.mae.round(3), tr("Escolhido", "Chosen"): ["✔" if i == best.name else "" for i in R.index]}),
                  tr("O R² ajustado e o AIC/BIC usam a amostra toda; o erro por validação cruzada mede o que realmente interessa: errar pouco em dados novos. A equação escolhida é a de menor erro em dados novos. Com logaritmo, o R² refere-se ao log, por isso compare pelo erro.",
                     "Adjusted R² and AIC/BIC use the whole sample; cross-validated error measures what matters: low error on new data. The chosen equation has the lowest such error. With a log target, R² refers to the log scale, so compare by error."))
        A.models.append("stepwise")
        if best.nm != full.nm and best.rmse > .99 * full.rmse:
            A.find(tr(f"A equação «{best.nm}» erra praticamente o mesmo que a equação com todas as variáveis, mas usa {best.np} coeficientes em vez de {full.np}: é preferível por ser mais simples.", f"The “{best.nm}” equation errs about as much as the full one but uses {best.np} coefficients instead of {full.np}: preferable for simplicity."))
        elif best.nm != full.nm:
            g = 1 - best.rmse / full.rmse
            drop = [t["c"] for t in main if t not in terms]
            A.find(tr(f"A equação mais eficiente é «{best.nm}»: erra {pct(g)} menos em dados novos do que a equação com todas as variáveis" + (f" e dispensa {join(drop)}" if drop else "") + ".", f"The most efficient equation is “{best.nm}”: {pct(g)} less error on new data than using all variables" + (f", and drops {join(drop)}" if drop else "") + "."))
        else:
            A.find(tr("A equação com todas as variáveis escolhidas já é a mais eficiente: a seleção automática não reduziu o erro em dados novos.", "The equation with all chosen variables is already the most efficient: automatic selection did not reduce error on new data."))
    X = design(d, terms)
    yy = np.log(y) if lg else y
    Xc = sm.add_constant(X, has_constant="add")
    m = sm.OLS(yy, Xc).fit()
    bp = het_breuschpagan(m.resid, Xc)[1] if X.shape[1] else 1.0
    rb = m.get_robustcov_results("HC3") if bp < .05 else m
    P = pd.DataFrame({"b": m.params.to_numpy(), "se": np.asarray(rb.bse), "p": np.asarray(rb.pvalues)}, index=Xc.columns)
    ci = np.asarray(rb.conf_int())
    P["lo"], P["hi"] = ci[:, 0], ci[:, 1]
    sy = yy.std()
    P["beta"] = [np.nan if c == "const" else P.b[c] * X[c].std() / sy for c in P.index]
    smear = float(np.mean(np.exp(m.resid))) if lg else 1.0
    # ------------------------------------------------ indicadores e equação
    A.kpi("R²", num(m.rsquared), tr("Parte da variação de " + ("log de " if lg else "") + f"{target} explicada pela equação.", "Share of variation explained."))
    A.kpi(tr("R² ajustado", "Adjusted R²"), num(m.rsquared_adj), tr("Penaliza termos que não ajudam.", "Penalises unhelpful terms."))
    A.kpi(tr("Erro em dados novos", "Error on new data"), num(best.rmse, 2), tr(f"RMSE por validação cruzada, em unidades de {target}.", f"Cross-validated RMSE in units of {target}."))
    A.kpi(tr("Teste F global", "Overall F test"), pval(float(m.f_pvalue)), tr("p < 0,05: a equação explica mais do que a média.", "p < 0.05: the equation beats the mean."))
    A.kpi("n", num(len(d)))
    yl = f"log({target})" if lg else target
    eq = [f"{num(P.b['const'], 3)}"]
    for c in X.columns:
        v = P.b[c]
        t = next(t for t in terms if c in cols_of(t))
        lab = f"[{c}]" if t["t"] == "cat" else f"({t['c']} − {num(t['m'], 2)})²" if t["t"] == "sq" else f"({t['a']} − {num(t['ma'], 2)})·({t['b']} − {num(t['mb'], 2)})" if t["t"] == "int" else c
        eq.append(f"{'−' if v < 0 else '+'} {num(abs(v), 4)} · {lab}")
    A.find(tr("**Equação estimada:** ", "**Estimated equation:** ") + f"`{yl} = " + " ".join(eq) + "`" + (tr(f" (para voltar à escala original: {target} = exp(…) × {num(smear, 3)}).", f" (back to the original scale: {target} = exp(…) × {num(smear, 3)}).") if lg else ""))
    if any(t["t"] == "cat" for t in terms):
        A.find(tr("Nas categóricas, [coluna = valor] vale 1 quando o caso tem esse valor e 0 caso contrário; a categoria de referência é a mais frequente: ", "For categorical variables, [column = value] is 1 for that value and 0 otherwise; the reference is the most frequent category: ") + join([f"{t['c']} = {t['ref']}" for t in terms if t["t"] == "cat"]) + ".")
    q = tr("forte", "strong") if m.rsquared > .7 else tr("moderado", "moderate") if m.rsquared > .4 else tr("fraco", "weak")
    A.find(tr(f"Poder explicativo **{q}**: a equação explica {pct(m.rsquared, 0)} da variação de {yl} e, em dados novos, erra em média {num(best.mae, 2)} unidades.", f"**{q.capitalize()}** explanatory power: the equation explains {pct(m.rsquared, 0)} of the variation in {yl} and errs on average by {num(best.mae, 2)} units on new data."))
    # ------------------------------------------------ simples: reta, faixas e leitura do declive
    if simple:
        c = main[0]["c"]
        x = d[c].to_numpy(float)
        g = np.linspace(x.min(), x.max(), 80)
        G = sm.add_constant(design(pd.DataFrame({c: g}), terms), has_constant="add")
        pr = m.get_prediction(G).summary_frame(alpha=.05)
        tf = (lambda v: np.exp(v) * smear) if lg else (lambda v: v)
        s = d.sample(min(1500, len(d)), random_state=0)
        f = go.Figure()
        C.band(f, g, tf(pr.obs_ci_lower), tf(pr.obs_ci_upper), tr("Intervalo de previsão 95% (um caso)", "95% prediction interval (one case)"), "rgba(37,125,224,0.10)")
        C.band(f, g, tf(pr.mean_ci_lower), tf(pr.mean_ci_upper), tr("Intervalo de confiança 95% (média)", "95% confidence interval (mean)"), "rgba(37,125,224,0.28)")
        f.add_scatter(x=C.L(s[c]), y=C.L(s[target]), mode="markers", marker=dict(size=6, color=C.MUTE, opacity=.6), name=tr("Casos", "Cases"))
        f.add_scatter(x=C.L(g), y=C.L(tf(pr["mean"])), mode="lines", line=dict(color=C.PAL[0], width=2.5), name=tr("Reta ajustada", "Fitted line") if len(terms) == 1 else tr("Curva ajustada", "Fitted curve"))
        C.style(f, c, target, 460)
        b, (lo, hi) = P.b[c], (P.lo[c], P.hi[c])
        r = np.corrcoef(x, y)[0, 1]
        say = tr(f"Por cada unidade a mais de {c}, {target} varia em média **{num(b, 3)}** (IC 95%: {num(lo, 3)} a {num(hi, 3)}); correlação r = {num(r, 2)}.", f"Each extra unit of {c} changes {target} by **{num(b, 3)}** on average (95% CI {num(lo, 3)} to {num(hi, 3)}); r = {num(r, 2)}.") if not lg and len(terms) == 1 else tr("A relação não é uma reta: veja a curva ajustada.", "The relationship is not a straight line: see the fitted curve.")
        A.add_fig(tr(f"{target} em função de {c}", f"{target} as a function of {c}"), f, tr("Cada ponto é um caso. A faixa escura mostra onde está a média verdadeira; a faixa clara, onde deve cair um caso individual (95%).", "Each dot is a case. The dark band shows where the true mean lies; the light band where an individual case should fall (95%)."), say)
        if len(terms) == 1 and not lg:
            A.find(say + " " + tr(f"O declive {'é' if P.p[c] < .05 else 'não é'} estatisticamente diferente de zero ({pval(P.p[c])}).", f"The slope {'is' if P.p[c] < .05 else 'is not'} statistically different from zero ({pval(P.p[c])})."))
        quad = sm.OLS(y, sm.add_constant(np.c_[x, (x - x.mean()) ** 2])).fit()
        if quad.pvalues[2] < .01 and len(terms) == 1:
            A.find(tr(f"Há curvatura significativa ({pval(quad.pvalues[2])}): uma curva descreve melhor a relação do que uma reta.", f"There is significant curvature ({pval(quad.pvalues[2])}): a curve fits better than a line."))
    # ------------------------------------------------ importância relativa
    groups = {}
    for t in terms:
        k = t["c"] if t["t"] in ("num", "cat") else tname(t)
        groups[k] = cols_of(t)
    if len(groups) > 1:
        dm, r2f, exact = dominance(X, yy, groups)
        sh = dm / r2f if r2f > 0 else dm
        A.add_fig(tr(f"Que variável mais influencia {target}?", f"Which variable most influences {target}?"), C.bars(dm.index, 100 * dm, x=tr("Parte do R² atribuída a cada variável (pontos percentuais)", "Share of R² attributed to each variable (percentage points)"), text=[f"{num(100 * v, 1)} ({pct(s_, 0)})" for v, s_ in zip(dm, sh)], highlight=[0]),
                  tr("Análise de dominância: o R² é repartido pela contribuição média de cada variável em todas as combinações possíveis das outras. As barras somam o R² total, e a percentagem entre parênteses é a fatia de cada uma. Ao contrário dos coeficientes, não depende das unidades e lida com variáveis correlacionadas.",
                     "Dominance analysis: R² is split by each variable's average contribution across all combinations of the others. Bars add up to the total R² and the bracketed share is each one's slice. Unlike coefficients, it does not depend on units and handles correlated variables."),
                  tr(f"**{dm.index[0]}** é a variável mais influente: explica {num(100 * dm.iloc[0], 1)} dos {num(100 * r2f, 1)} pontos de R² ({pct(sh.iloc[0], 0)} do que a equação explica).", f"**{dm.index[0]}** is the most influential: {num(100 * dm.iloc[0], 1)} of {num(100 * r2f, 1)} R² points ({pct(sh.iloc[0], 0)} of what the equation explains)."))
        A.find(tr("Ordem de influência em ", "Influence ranking on ") + f"**{target}**: " + "; ".join(f"{i + 1}.º {k} ({pct(v, 0)})" for i, (k, v) in enumerate(sh.head(5).items())) + ".")
        if not exact:
            A.warn(tr("Com mais de 12 termos, a repartição do R² é estimada por amostragem de permutações (valores de Shapley).", "With more than 12 terms, the R² split is estimated by sampling permutations (Shapley values)."))
        A.extra["dominance"] = dm
    # ------------------------------------------------ coeficientes
    Q = P.drop(index="const").copy()
    if len(Q):
        o = Q.beta.abs().sort_values(ascending=False).index[:18][::-1]
        f = go.Figure()
        for flag, col, lab in ((True, C.PAL[0], tr("Significativo (p < 0,05)", "Significant (p < 0.05)")), (False, C.MUTE, tr("Não significativo", "Not significant"))):
            z = Q.loc[[i for i in o if (Q.p[i] < .05) == flag]]
            if len(z):
                sd = np.array([X[i].std() / sy for i in z.index])
                f.add_scatter(x=C.L(z.beta), y=[C.short(i) for i in z.index], mode="markers", marker=dict(size=10, color=col), name=lab)
                for (i, r), s_ in zip(z.iterrows(), sd):
                    f.add_scatter(x=[float(r.lo * s_), float(r.hi * s_)], y=[C.short(i)] * 2, mode="lines", line=dict(color=col, width=2), showlegend=False, hoverinfo="skip")
        C.style(f, tr("Coeficiente padronizado (beta): efeito de +1 desvio-padrão, em desvios-padrão do alvo", "Standardised coefficient (beta): effect of +1 SD, in target SDs"), "", max(300, 110 + 28 * len(o)), legend=True)
        f.update_yaxes(type="category", categoryorder="array", categoryarray=[C.short(i) for i in o])
        C.ref_line(f, x=0)
        top = Q.beta.abs().idxmax()
        A.add_fig(tr("Coeficientes padronizados e intervalos de 95%", "Standardised coefficients and 95% intervals"), f, tr("Põe todas as variáveis na mesma escala. À direita de zero aumenta o alvo; à esquerda diminui; se a linha cruza zero, o efeito não está demonstrado. Mede o efeito de cada variável mantendo as outras constantes.", "Puts all variables on one scale. Right of zero raises the target, left lowers it; if the line crosses zero the effect is not demonstrated. Each effect holds the others constant."),
                  tr(f"O maior efeito unitário padronizado é o de **{top}** (beta = {num(Q.beta[top], 2)}).", f"The largest standardised effect is **{top}** (beta = {num(Q.beta[top], 2)})."))
        for c in Q[Q.p < .05].reindex(Q.beta.abs().sort_values(ascending=False).index).dropna().index[:4]:
            t = next(t for t in terms if c in cols_of(t))
            if t["t"] == "num":
                e = tr(f"cada unidade adicional de **{c}** está associada a {'+' if Q.b[c] > 0 else '−'}{num(abs(Q.b[c]), 3)} em {yl}", f"each extra unit of **{c}** is associated with {'+' if Q.b[c] > 0 else '−'}{num(abs(Q.b[c]), 3)} in {yl}")
                if lg:
                    e += tr(f" (≈ {pct(np.exp(Q.b[c]) - 1)} em {target})", f" (≈ {pct(np.exp(Q.b[c]) - 1)} in {target})")
            elif t["t"] == "cat":
                e = tr(f"**{c}** difere de «{t['ref']}» em {'+' if Q.b[c] > 0 else '−'}{num(abs(Q.b[c]), 3)} em {yl}", f"**{c}** differs from “{t['ref']}” by {'+' if Q.b[c] > 0 else '−'}{num(abs(Q.b[c]), 3)} in {yl}")
                if lg:
                    e += tr(f" (≈ {pct(np.exp(Q.b[c]) - 1)} em {target})", f" (≈ {pct(np.exp(Q.b[c]) - 1)} in {target})")
            else:
                e = tr(f"o termo **{c}** é significativo: o efeito " + ("muda de intensidade ao longo dos valores (curva)" if t["t"] == "sq" else "de uma variável depende do valor da outra (interação)"), f"the term **{c}** is significant: the effect " + ("changes along the values (curve)" if t["t"] == "sq" else "of one variable depends on the other (interaction)"))
            A.find(tr("Mantendo o resto constante, ", "Other things equal, ") + e + f" ({pval(Q.p[c])}).")
        T = pd.DataFrame({tr("Termo", "Term"): P.index.str.replace("const", tr("Constante", "Intercept")), tr("Coeficiente", "Coefficient"): P.b, tr("Erro-padrão", "Std. error"): P.se, tr("IC 95% inf.", "95% CI low"): P.lo, tr("IC 95% sup.", "95% CI high"): P.hi, tr("Valor p", "p-value"): P.p, "Beta": P.beta})
        for c in T.columns[1:]:
            T[c] = T[c].map(lambda v: float(f"{v:.4g}") if pd.notna(v) else v)      # 4 algarismos significativos: não esconde coeficientes pequenos
        A.add_tab(tr("Coeficientes", "Coefficients"), T, tr("Beta = coeficiente padronizado. Termos quadráticos e interações usam variáveis centradas na média, para que os efeitos principais se leiam no valor médio.", "Beta = standardised coefficient. Quadratic and interaction terms use mean-centred variables so main effects read at the mean.") + (tr(" Erros-padrão robustos (HC3), por haver heterocedasticidade.", " Robust (HC3) standard errors due to heteroscedasticity.") if bp < .05 else ""))
    # ------------------------------------------------ efeito parcial da variável mais influente
    tn = [t for t in terms if t["t"] == "num"]
    if not simple and tn:
        c = (A.extra.get("dominance").index[0] if "dominance" in A.extra and A.extra["dominance"].index[0] in [t["c"] for t in tn] else tn[0]["c"])
        cr = m.resid + sum(P.b[k] * X[k] for k in X.columns if k == c or (next(t for t in terms if k in cols_of(t))["t"] in ("sq", "int") and c in parents(next(t for t in terms if k in cols_of(t)))))
        s = pd.DataFrame({"x": d[c], "y": cr}).sample(min(1500, len(d)), random_state=0)
        f = C.scatter(s.x, s.y, xl=c, yl=tr(f"Efeito de {c} + resíduo", f"Effect of {c} + residual"), height=380)
        o = np.argsort(d[c].to_numpy())
        f.add_scatter(x=C.L(d[c].to_numpy()[o]), y=C.L((cr - m.resid).to_numpy()[o]), mode="lines", line=dict(color=C.PAL[0], width=2.5), name=tr("Efeito estimado", "Estimated effect"))
        A.add_fig(tr(f"Efeito de {c} descontando as outras variáveis", f"Effect of {c} net of the other variables"), f, tr("Gráfico de componente mais resíduo: mostra a relação entre esta variável e o alvo depois de retirar a parte explicada pelas outras. Se os pontos se curvam em torno da linha, falta um termo de curva.", "Component-plus-residual plot: the relation between this variable and the target after removing what the others explain. If points bend around the line, a curve term is missing."),
                  tr("A linha acompanha os pontos: a forma do efeito está bem captada.", "The line follows the points: the effect's shape is well captured.") if abs(stats.spearmanr(d[c], m.resid)[0]) < .1 else tr("Os pontos afastam-se da linha: pode faltar uma curva ou interação.", "Points depart from the line: a curve or interaction may be missing."))
    # ------------------------------------------------ pressupostos
    fit = m.fittedvalues.to_numpy()
    e = m.resid.to_numpy()
    if lg:
        fv, ev = np.exp(fit) * smear, y - np.exp(fit) * smear
    else:
        fv, ev = fit, e
    f = C.scatter(fv, y, xl=tr("Valor previsto pela equação", "Predicted"), yl=tr("Valor real", "Actual"), height=380)
    C.diagonal(f, min(fv.min(), y.min()), max(fv.max(), y.max()), tr("Previsão perfeita", "Perfect prediction"))
    f.update_layout(showlegend=False)
    A.add_fig(tr("Real contra previsto", "Actual vs predicted"), f, tr("Quanto mais perto da diagonal, melhor a equação.", "The closer to the diagonal, the better."), tr(f"Metade dos erros é inferior a {num(np.median(np.abs(ev)), 2)} unidades.", f"Half of the errors are below {num(np.median(np.abs(ev)), 2)} units."))
    jb, dw = jarque_bera(e)[1], durbin_watson(e)
    ck = OLSInfluence(m).cooks_distance[0]
    infl = int((ck > 4 / len(d)).sum())
    vif = []
    if X.shape[1] > 1:
        from statsmodels.stats.outliers_influence import variance_inflation_factor as VIF
        vif = [(c, VIF(Xc.to_numpy(float), i)) for i, c in enumerate(Xc.columns) if c != "const"]
    vmax = max(vif, key=lambda v: v[1]) if vif else (None, 1.0)
    T = [[tr("Linearidade e erros sem padrão", "Linearity, patternless errors"), tr("ver gráfico de resíduos", "see residual plot"), ""],
         [tr("Variância constante (Breusch-Pagan)", "Constant variance (Breusch-Pagan)"), pval(bp), tr("Violada: usados erros robustos HC3", "Violated: robust HC3 errors used") if bp < .05 else "OK"],
         [tr("Normalidade dos erros (Jarque-Bera)", "Normal errors (Jarque-Bera)"), pval(jb), (tr("Violada; pouco grave com n grande", "Violated; minor with large n") if len(d) > 100 else tr("Violada: intervalos aproximados", "Violated: approximate intervals")) if jb < .05 else "OK"],
         [tr("Independência (Durbin-Watson)", "Independence (Durbin-Watson)"), num(dw, 2), "OK" if 1.5 < dw < 2.5 else tr("Possível autocorrelação (dados no tempo?)", "Possible autocorrelation (time data?)")],
         [tr("Multicolinearidade (VIF máximo)", "Multicollinearity (max VIF)"), f"{num(vmax[1], 1)}" + (f" ({vmax[0]})" if vmax[0] else ""), "OK" if vmax[1] < 5 else tr("Atenção: coeficientes instáveis", "Caution: unstable coefficients") if vmax[1] < 10 else tr("Problema: retire variáveis redundantes", "Problem: remove redundant variables")],
         [tr("Casos influentes (Cook > 4/n)", "Influential cases (Cook > 4/n)"), str(infl), "OK" if infl < .05 * len(d) else tr("Reveja estes casos", "Review these cases")]]
    A.add_tab(tr("Verificação dos pressupostos", "Assumption checks"), pd.DataFrame(T, columns=[tr("Pressuposto", "Assumption"), tr("Resultado", "Result"), tr("Leitura", "Reading")]), tr("Termos de curva e interação centrados têm VIF naturalmente mais alto com os efeitos principais.", "Centred curve and interaction terms naturally have higher VIF with main effects."))
    g = C.scatter(fit, e, xl=tr("Valor ajustado", "Fitted"), yl=tr("Resíduo", "Residual"), height=340)
    C.ref_line(g, y=0)
    A.add_fig(tr("Resíduos", "Residuals"), g, tr("Uma nuvem sem padrão à volta de zero apoia a equação; uma curva indica que falta um termo; um funil, que o erro cresce com o valor (experimente o logaritmo).", "A patternless cloud around zero supports the equation; a curve means a missing term; a funnel that error grows with the value (try the log)."),
              tr("O erro cresce com o valor previsto: o logaritmo do alvo pode ajudar." if bp < .05 and not lg else "Sem padrão forte nos resíduos.", "Error grows with the predicted value: a log target may help." if bp < .05 and not lg else "No strong pattern in the residuals."))
    if vmax[1] >= 10 and vmax[0] and all(t["t"] in ("num", "cat") for t in terms):
        A.warn(tr(f"{vmax[0]} é quase redundante com outras variáveis (VIF = {num(vmax[1], 1)}): o seu coeficiente é instável, mas a análise de dominância continua válida.", f"{vmax[0]} is nearly redundant (VIF = {num(vmax[1], 1)}): its coefficient is unstable, but dominance analysis remains valid."))
    A.warn(tr("A equação descreve associações nestes dados. Só se lê como causa se as variáveis relevantes estiverem todas incluídas; para medir o efeito de uma ação, use a página Inferência causal.", "The equation describes associations in this data. It is causal only if all relevant variables are included; to measure an action's effect, use Causal inference."))
    A.act(tr("Use a calculadora abaixo para simular cenários com a equação final.", "Use the calculator below to simulate scenarios with the final equation."), tr("Para comparar com modelos não lineares (florestas, boosting), use a página Regressão.", "To compare with non-linear models (forests, boosting) use the Regression page."))
    A.extra.update({"fit": m, "terms": terms, "logy": lg, "smear": smear, "target": target, "data": d, "features": [t["c"] for t in main]})
    return A


def predict(ex: dict, row: dict, alpha=.05):
    """Previsão e intervalo de previsão para um caso, com a equação final."""
    import statsmodels.api as sm
    X = sm.add_constant(design(pd.DataFrame([row]), ex["terms"]), has_constant="add")
    f = ex["fit"].get_prediction(X).summary_frame(alpha=alpha).iloc[0]
    v = (float(f["mean"]), float(f.obs_ci_lower), float(f.obs_ci_upper))
    return tuple(np.exp(x) * (ex["smear"] if i == 0 else 1) for i, x in enumerate(v)) if ex["logy"] else v


# ============================================================================= mapa de influências
def influence(df, features=None, method="spearman", alpha=.05, dataset="") -> Analysis:
    from sklearn.covariance import LedoitWolf
    feats = [c for c in (features or df.columns) if kind(df[c]) in ("num", "bin")]
    d = df[feats].copy()
    for c in feats:
        if not pd.api.types.is_numeric_dtype(d[c]):
            v = sorted(d[c].dropna().astype(str).unique())
            d[c] = (d[c].astype(str) == v[-1]).astype(float).where(d[c].notna())
    d = d.dropna()
    d = d[[c for c in d if d[c].std() > 0]]
    if d.shape[1] < 3:
        raise DataError(tr("São precisas pelo menos três variáveis numéricas ou sim/não.", "At least three numeric or yes/no variables are needed."))
    if d.shape[1] > 40:
        d = d[d.var().sort_values(ascending=False).index[:40]]
    n, p = d.shape
    need(d, p + 10)
    Z = d.rank().to_numpy() if method == "spearman" else d.to_numpy(float)
    Z = (Z - Z.mean(0)) / Z.std(0)
    R = np.corrcoef(Z.T)
    S = LedoitWolf().fit(Z).covariance_ if n < 5 * p else R
    Om = np.linalg.pinv(S)
    dg = np.sqrt(np.diag(Om))
    Pc = -Om / np.outer(dg, dg)
    np.fill_diagonal(Pc, 1)
    r2 = 1 - 1 / np.clip(np.diag(np.linalg.pinv(R)), 1, None)        # R² de cada variável explicada por todas as outras
    dfree = n - p - 1
    z = np.arctanh(np.clip(Pc, -.9999, .9999)) * np.sqrt(max(dfree, 1))
    pv = 2 * stats.norm.sf(np.abs(z))
    from .statistics_ import holm
    iu = np.triu_indices(p, 1)
    padj = np.ones_like(pv)
    padj[iu] = holm(pv[iu])
    padj = np.minimum(padj, padj.T)
    names = list(d.columns)
    sig = (padj < alpha) & (np.abs(Pc) > .05)
    np.fill_diagonal(sig, False)
    strength = pd.Series((np.abs(Pc) * sig).sum(1), names)
    deg = pd.Series(sig.sum(1), names)
    A = Analysis("influencia", tr("Mapa de influências entre variáveis", "Map of influences between variables"), dataset, {"features": names, "method": method, "alpha": alpha}, models=["partialcorr", "dominance"])
    hub = strength.idxmax()
    A.kpi(tr("Variáveis", "Variables"), str(p))
    A.kpi(tr("Ligações diretas", "Direct links"), str(int(sig[iu].sum())), tr(f"Correlações parciais significativas (Holm, {pct(alpha, 0)}).", f"Significant partial correlations (Holm, {pct(alpha, 0)})."))
    A.kpi(tr("Variável central", "Central variable"), hub, tr("A que tem mais ligações diretas e mais fortes com as restantes.", "The one with most and strongest direct links."))
    A.kpi("n", num(n))
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(names)
    E = [(names[i], names[j], abs(Pc[i, j])) for i, j in zip(*iu) if sig[i, j]]
    G.add_weighted_edges_from(E)
    pos = nx.spring_layout(G, seed=3, k=2.0 / np.sqrt(p), weight="weight")
    sz = {k: 12 + 30 * v / max(strength.max(), 1e-9) for k, v in strength.items()}
    sign = {k: (tr("Mais ligações positivas", "Mostly positive links") if (Pc[i] * sig[i]).sum() >= 0 else tr("Mais ligações negativas", "Mostly negative links")) for i, k in enumerate(names)}
    f = C.network(pos, E, sz, sign, height=560)
    A.add_fig(tr("Rede de influências diretas", "Network of direct influences"), f, tr("Cada linha liga duas variáveis que continuam relacionadas depois de descontar todas as outras (correlação parcial). Linha mais grossa = ligação mais forte; círculo maior = variável mais central. Variáveis sem linha entre si só se relacionam através de terceiras.",
                                                                                         "Each line joins two variables still related after removing all the others (partial correlation). Thicker = stronger; larger circle = more central. Unlinked variables relate only through others."),
              tr(f"**{hub}** é a variável com mais influência direta sobre as restantes ({int(deg[hub])} ligações).", f"**{hub}** has the most direct influence on the others ({int(deg[hub])} links)."))
    o = strength.sort_values(ascending=False)
    A.add_fig(tr("Centralidade: força das ligações diretas", "Centrality: strength of direct links"), C.bars(o.index[:20], o[:20], x=tr("Soma das correlações parciais significativas (em módulo)", "Sum of significant partial correlations (absolute)"), highlight=[0, 1, 2]), tr("Quanto maior, mais a variável está diretamente ligada às outras. É a melhor resposta estatística à pergunta «que variável mais influencia as restantes?», mas sem indicar direção.", "Higher means more directly linked to the others. The best statistical answer to “which variable most influences the rest?”, without direction."),
              tr(f"As três mais centrais: {join(list(o.index[:3]))}.", f"The three most central: {join(list(o.index[:3]))}."))
    r2s = pd.Series(r2, names).sort_values(ascending=False)
    A.add_fig(tr("Quanto cada variável é explicada pelas outras", "How much each variable is explained by the others"), C.bars(r2s.index[:20], 100 * r2s[:20], x=tr("R² ao prever esta variável com todas as outras (%)", "R² predicting this variable from all others (%)"), text=[pct(v, 0) for v in r2s[:20]]),
              tr("Uma variável muito explicada pelas outras é redundante ou é um resultado delas; uma pouco explicada traz informação própria.", "A variable highly explained by the others is redundant or an outcome of them; a poorly explained one brings its own information."),
              tr(f"**{r2s.index[0]}** é a mais explicada pelas outras ({pct(r2s.iloc[0], 0)}); **{r2s.index[-1]}** a mais independente ({pct(r2s.iloc[-1], 0)}).", f"**{r2s.index[0]}** is the most explained by the others ({pct(r2s.iloc[0], 0)}); **{r2s.index[-1]}** the most independent ({pct(r2s.iloc[-1], 0)})."))
    k = min(p, 15)
    top = list(o.index[:k])
    ix = [names.index(c) for c in top]
    M = np.where(np.eye(k, dtype=bool), np.nan, np.triu(R[np.ix_(ix, ix)], 1) + np.tril(Pc[np.ix_(ix, ix)], -1))
    A.add_fig(tr("Correlação total (acima) e parcial (abaixo da diagonal)", "Total (above) and partial (below diagonal) correlation"), C.heat(M, top, top, diverging=True, zmax=1, fmt=2), tr("Acima da diagonal, a correlação simples; abaixo, a correlação parcial, descontando as outras variáveis. Uma correlação forte que desaparece abaixo indica uma relação indireta, através de terceiras variáveis.", "Above the diagonal, simple correlation; below, partial correlation net of the other variables. A strong correlation that vanishes below indicates an indirect relationship."), "")
    rows = []
    for i, j in zip(*iu):
        rows.append((names[i], names[j], R[i, j], Pc[i, j], padj[i, j]))
    T = pd.DataFrame(rows, columns=["a", "b", "r", "pc", "p"])
    T["kind"] = np.where(T.p < alpha, np.where(np.sign(T.r) != np.sign(T.pc), tr("Direta, com sinal invertido", "Direct, sign flipped"), tr("Direta", "Direct")), np.where(T.r.abs() > .3, tr("Indireta (através de outras)", "Indirect (through others)"), tr("Fraca ou inexistente", "Weak or none")))
    ind = T[(T.p >= alpha) & (T.r.abs() > .3)].reindex(T.r.abs().sort_values(ascending=False).index).dropna()
    if len(ind):
        x = ind.iloc[0]
        others = [names[q] for q in np.argsort(-(np.abs(Pc[names.index(x.a)]) * np.abs(Pc[names.index(x.b)]))) if names[q] not in (x.a, x.b)][:2]
        A.blocks[-1].say = tr(f"{x.a} e {x.b} têm correlação {num(x.r, 2)}, mas apenas {num(x.pc, 2)} depois de descontar as outras: a relação passa sobretudo por {join(others)}.", f"{x.a} and {x.b} correlate at {num(x.r, 2)}, but only {num(x.pc, 2)} net of the others: the link runs mainly through {join(others)}.")
        A.find(tr(f"**Relações indiretas:** {len(ind)} pares fortemente correlacionados deixam de estar ligados quando se descontam as outras variáveis. Exemplo: ", f"**Indirect relationships:** {len(ind)} strongly correlated pairs stop being linked once the other variables are accounted for. Example: ") + A.blocks[-1].say)
    else:
        A.blocks[-1].say = tr("As correlações fortes mantêm-se depois de descontar as outras variáveis: são ligações diretas.", "Strong correlations survive after removing the others: they are direct links.")
    fl = T[T.kind == tr("Direta, com sinal invertido", "Direct, sign flipped")]
    if len(fl):
        A.find(tr(f"**Efeito supressor:** em {len(fl)} pares o sinal muda ao descontar as outras variáveis (por exemplo {fl.iloc[0].a} e {fl.iloc[0].b}: {num(fl.iloc[0].r, 2)} → {num(fl.iloc[0].pc, 2)}).", f"**Suppressor effect:** in {len(fl)} pairs the sign flips net of the others (e.g. {fl.iloc[0].a} and {fl.iloc[0].b}: {num(fl.iloc[0].r, 2)} → {num(fl.iloc[0].pc, 2)})."))
    st_ = T[T.p < alpha].reindex(T.pc.abs().sort_values(ascending=False).index).dropna().head(3)
    if len(st_):
        A.find(tr("Ligações diretas mais fortes: ", "Strongest direct links: ") + "; ".join(f"{r.a} – {r.b} ({'+' if r.pc > 0 else '−'}{num(abs(r.pc), 2)})" for r in st_.itertuples()) + ".")
    A.find(tr(f"**{hub}** é a variável mais central: está diretamente ligada a {int(deg[hub])} das outras {p - 1}. Mexer nela é a forma mais provável de afetar várias variáveis ao mesmo tempo, se a relação for causal.", f"**{hub}** is the most central variable: directly linked to {int(deg[hub])} of the other {p - 1}. Acting on it is the likeliest way to affect several variables at once, if the relationship is causal."))
    A.add_tab(tr("Pares de variáveis", "Variable pairs"), T.sort_values("pc", key=abs, ascending=False).rename(columns={"a": tr("Variável A", "Variable A"), "b": tr("Variável B", "Variable B"), "r": tr("Correlação total", "Total correlation"), "pc": tr("Correlação parcial", "Partial correlation"), "p": tr("p ajustado (Holm)", "Adjusted p (Holm)"), "kind": tr("Tipo de ligação", "Link type")}).round(3),
              tr("Correlação parcial: relação entre A e B mantendo constantes todas as outras variáveis da lista.", "Partial correlation: relationship between A and B holding all other listed variables constant."))
    A.warn(tr("A rede mostra quem está ligado a quem, não quem causa quem: a direção não se pode tirar destes dados. Para isso é preciso conhecimento do negócio, a ordem temporal ou uma experiência (teste A/B).", "The network shows who is linked to whom, not who causes whom: direction cannot be read from this data. That needs domain knowledge, time order or an experiment."),
           tr("O resultado depende das variáveis incluídas: acrescentar ou retirar uma pode criar ou apagar ligações.", "Results depend on the variables included: adding or removing one can create or remove links."))
    if method == "spearman":
        A.warn(tr("Usam-se ordens (Spearman), o que torna a análise robusta a valores extremos e capta relações monótonas não lineares.", "Ranks (Spearman) are used, making the analysis robust to outliers and able to capture monotonic non-linear relations."))
    A.act(tr("Escolha a variável que lhe interessa e abra a Regressão linear para medir quanto cada uma das outras a influencia.", "Pick the variable you care about and open Linear regression to measure how much each of the others influences it."))
    A.extra = {"table": T}
    return A
