"""Estatística: análise exploratória, testes de hipóteses, teste A/B, regressão explicativa e inferência causal."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from core import charts as C
from core.data import default_features, distinct, describe_columns, kind, kinds, make_X, need, numeric_cols, quality, split_types
from core.i18n import tr
from core.result import Analysis, DataError, join, num, pct, pval


# ============================================================================= medidas de associação
def cramers_v(a, b) -> float:
    t = pd.crosstab(a, b)
    if min(t.shape) < 2:
        return 0.0
    chi = stats.chi2_contingency(t, correction=False)[0]
    n, (r, k) = t.to_numpy().sum(), t.shape
    p2 = max(0, chi / n - (k - 1) * (r - 1) / (n - 1))          # correção de enviesamento (Bergsma, 2013)
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(p2 / max(1e-9, min(kc - 1, rc - 1))))


def eta(cat, v) -> float:
    d = pd.DataFrame({"c": np.asarray(cat, object), "v": np.asarray(v, float)}).dropna()
    if d.c.nunique() < 2 or d.v.std() == 0:
        return 0.0
    g = d.groupby("c").v
    return float(np.sqrt((g.size() * (g.mean() - d.v.mean()) ** 2).sum() / ((d.v - d.v.mean()) ** 2).sum()))


def assoc(a: pd.Series, b: pd.Series) -> float:
    """Associação entre 0 e 1 para qualquer par de tipos: |Spearman|, razão de correlação ou V de Cramér."""
    na, nb = pd.api.types.is_numeric_dtype(a), pd.api.types.is_numeric_dtype(b)
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if na and nb:
        m = a.notna() & b.notna()
        r = stats.spearmanr(a[m], b[m])[0] if m.sum() > 3 and a[m].nunique() > 1 and b[m].nunique() > 1 else 0
        return float(abs(r)) if np.isfinite(r) else 0.0
    if na != nb:
        return eta(b, a) if na else eta(a, b)
    return cramers_v(a, b)


# ============================================================================= exploração
def explore(df, target=None, dataset="", legends=None, max_cols=25) -> Analysis:
    k = kinds(df)
    q = quality(df)
    A = Analysis("exploracao", tr("Análise exploratória", "Exploratory analysis"), dataset, {"target": target}, models=["eda"])
    A.kpi(tr("Linhas", "Rows"), num(len(df)))
    A.kpi(tr("Colunas", "Columns"), num(df.shape[1]))
    A.kpi(tr("Valores em falta", "Missing values"), pct(q["missing"]))
    A.kpi(tr("Qualidade dos dados", "Data quality"), f"{num(q['score'], 0)}/100", tr("Heurística: produto de completude, unicidade, informação útil e consistência.", "Heuristic: product of completeness, uniqueness, useful information and consistency."))
    A.add_tab(tr("Dicionário de dados", "Data dictionary"), describe_columns(df, legends))
    miss = df.isna().mean()
    miss = miss[miss > 0].sort_values(ascending=False)[:20]
    if len(miss):
        A.add_fig(tr("Valores em falta por coluna", "Missing values by column"), C.bars(miss.index, 100 * miss, x=tr("% em falta", "% missing"), text=[pct(v) for v in miss]), tr("Percentagem de linhas sem valor em cada coluna.", "Share of rows without a value."), tr(f"A coluna mais incompleta é **{miss.index[0]}** ({pct(miss.iloc[0])}).", f"The most incomplete column is **{miss.index[0]}** ({pct(miss.iloc[0])})."))
    for i in q["issues"][:6]:
        A.warn(i)
    nu = [c for c in df if k[c] == "num"]
    ds = []
    for c in nu[:max_cols]:
        v = df[c].dropna()
        sk = v.skew()
        ds.append({tr("Variável", "Variable"): c, tr("Média", "Mean"): v.mean(), tr("Mediana", "Median"): v.median(), tr("Desvio-padrão", "SD"): v.std(), "P5": v.quantile(.05), "P95": v.quantile(.95), tr("Assimetria", "Skewness"): sk, tr("Curtose", "Kurtosis"): v.kurt()})
    if ds:
        T = pd.DataFrame(ds).round(3)
        A.add_tab(tr("Estatística descritiva", "Descriptive statistics"), T, tr("Assimetria perto de 0: distribuição simétrica; acima de 1: cauda longa à direita, e a mediana descreve melhor o caso típico do que a média.", "Skewness near 0: symmetric; above 1: long right tail, where the median describes the typical case better than the mean."))
        sk = T[T[tr("Assimetria", "Skewness")] > 1.5][tr("Variável", "Variable")].tolist()
        if sk:
            A.find(tr(f"{join(sk[:5])}: distribuição muito assimétrica. Prefira a mediana à média e considere o logaritmo.", f"{join(sk[:5])}: strongly skewed. Prefer the median and consider a log transform."))
    use = [c for c in df if k[c] in ("num", "bin", "cat") and df[c].nunique() <= max(60, 10 ** 9 if k[c] == "num" else 60)][:18]
    if len(use) > 1:
        R = pd.DataFrame(1.0, use, use)
        for i, a in enumerate(use):
            for b in use[i + 1:]:
                R.loc[a, b] = R.loc[b, a] = assoc(df[a], df[b])
        pr = [(a, b, R.loc[a, b]) for i, a in enumerate(use) for b in use[i + 1:]]
        pr.sort(key=lambda t: -t[2])
        t0 = pr[0]
        A.add_fig(tr("Mapa de associações (todos os tipos de variável)", "Association map (all variable types)"), C.heat(R, use, use, zmin=0, zmax=1), tr("0 = sem associação; 1 = associação total. Usa |ρ de Spearman| entre numéricas, razão de correlação entre numérica e categórica e V de Cramér entre categóricas. Não indica direção nem causa.", "0 = none; 1 = total. Uses |Spearman ρ| for numeric pairs, correlation ratio for mixed pairs and Cramér's V for categorical pairs. No direction or causation."),
                  tr(f"A associação mais forte é entre **{t0[0]}** e **{t0[1]}** ({num(t0[2], 2)}).", f"The strongest association is between **{t0[0]}** and **{t0[1]}** ({num(t0[2], 2)})."))
        st = [p for p in pr if p[2] > .5][:4]
        A.find(tr("Associações mais fortes: ", "Strongest associations: ") + "; ".join(f"{a} × {b} ({num(v, 2)})" for a, b, v in st) + "." if st else tr("Não há associações fortes (> 0,5) entre pares de variáveis.", "There are no strong pairwise associations (> 0.5)."))
        if nu and len(nu) > 1:
            P = df[nu[:15]].corr(method="spearman").fillna(0)
            i_, j_ = np.unravel_index(np.abs(np.triu(P.to_numpy(), 1)).argmax(), P.shape)
            A.add_fig(tr("Correlações com sinal (Spearman)", "Signed correlations (Spearman)"), C.heat(P, P.columns, P.columns, diverging=True, zmax=1), tr("Azul: sobem juntas; vermelho: uma sobe quando a outra desce. Baseado em ordens, por isso resiste a valores extremos.", "Blue: rise together; red: one rises as the other falls. Rank-based, so robust to outliers."), tr("Par com maior correlação: ", "Strongest pair: ") + f"**{P.index[i_]}** × **{P.columns[j_]}** (ρ = {num(P.iloc[i_, j_], 2)}).")
    if target and target in df:
        A.blocks += relate(df, target, A).blocks
    for c in [c for c in nu if c != target][:6]:
        v = df[c].dropna()
        A.add_fig(tr(f"Distribuição de {c}", f"Distribution of {c}"), C.hist(v, c, height=300), tr("Altura = número de casos em cada intervalo.", "Height = number of cases in each interval."), tr(f"Metade dos casos está entre {num(v.quantile(.25), 2)} e {num(v.quantile(.75), 2)}; mediana {num(v.median(), 2)}, média {num(v.mean(), 2)}.", f"Half the cases lie between {num(v.quantile(.25), 2)} and {num(v.quantile(.75), 2)}; median {num(v.median(), 2)}, mean {num(v.mean(), 2)}."))
    for c in [c for c in df if k[c] in ("cat", "bin") and c != target and not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 40][:4]:
        vc = df[c].value_counts()[:12]
        A.add_fig(tr(f"Categorias de {c}", f"Categories of {c}"), C.bars(vc.index, vc, x=tr("Casos", "Cases"), text=[pct(v / df[c].notna().sum(), 0) for v in vc]), tr("Número de casos por categoria.", "Number of cases per category."), tr(f"«{vc.index[0]}» é a mais frequente ({pct(vc.iloc[0] / df[c].notna().sum(), 0)}).", f"“{vc.index[0]}” is the most frequent ({pct(vc.iloc[0] / df[c].notna().sum(), 0)})."))
    A.act(tr("Trate primeiro os avisos de qualidade na página Preparação.", "Address quality warnings first in Preparation."), tr("Defina a pergunta: prever um valor (regressão), uma categoria (classificação) ou descobrir padrões (clusters, associação, anomalias).", "Define the question: predict a value (regression), a category (classification) or discover patterns (clusters, association, anomalies)."))
    return A


def relate(df, target, A) -> Analysis:
    B = Analysis("x", "x")
    fs = [c for c in default_features(df, target) if not pd.api.types.is_datetime64_any_dtype(df[c])]
    t = df[target]
    tn = pd.api.types.is_numeric_dtype(t) and t.nunique() > 10
    ty = t if tn else t.astype(str).where(t.notna())
    r = pd.Series({c: assoc(df[c], ty) for c in fs}).sort_values(ascending=False)
    if r.empty:
        return B
    B.add_fig(tr(f"Associação com {target}", f"Association with {target}"), C.bars(r.index[:15], r[:15], x=tr("Associação (0-1)", "Association (0-1)")), tr("Força da relação de cada variável, isoladamente, com a variável de interesse.", "Strength of each variable's individual relationship with the variable of interest."), tr(f"As mais associadas a {target} são {join([f'**{c}**' for c in r.index[:3]])}.", f"Most associated with {target}: {join([f'**{c}**' for c in r.index[:3]])}."))
    A.find(tr(f"Variáveis mais associadas a **{target}**: " + join([f"{c} ({num(v, 2)})" for c, v in r[:3].items()]) + ".", f"Variables most associated with **{target}**: " + join([f"{c} ({num(v, 2)})" for c, v in r[:3].items()]) + "."))
    for c in r.index[:3]:
        cn = pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 8
        if tn and cn:
            s = df[[c, target]].dropna()
            s = s.sample(min(1500, len(s)), random_state=0)
            rho = stats.spearmanr(s[c], s[target])[0]
            B.add_fig(f"{c} × {target}", C.scatter(s[c], s[target], xl=c, yl=target, height=360), tr("Cada ponto é um caso.", "Each point is a case."), tr(f"Relação {'positiva' if rho > 0 else 'negativa'} (ρ = {num(rho, 2)}).", f"{'Positive' if rho > 0 else 'Negative'} relationship (ρ = {num(rho, 2)})."))
        elif cn != tn:
            g, v = (target, c) if cn else (c, target)
            o = df.groupby(df[g].astype(str))[v].median().sort_values(ascending=False)
            B.add_fig(f"{c} × {target}", C.box({i: df.loc[df[g].astype(str) == i, v].dropna() for i in o.index[:12] if i != "nan"}, v, 360), tr("A linha central é a mediana; a caixa contém metade dos casos; os pontos são valores extremos.", "The centre line is the median; the box holds half the cases; dots are extremes."), tr(f"A mediana de {v} é mais alta em {g} = **{o.index[0]}** ({num(o.iloc[0], 2)}) e mais baixa em **{o.index[-1]}** ({num(o.iloc[-1], 2)}).", f"The median of {v} is highest for {g} = **{o.index[0]}** ({num(o.iloc[0], 2)}) and lowest for **{o.index[-1]}** ({num(o.iloc[-1], 2)})."))
        else:
            z = df[[c, target]].dropna().astype(str)
            if z.empty:
                continue
            x = pd.crosstab(z[c], z[target], normalize="index").loc[z[c].value_counts().index[:10], z[target].value_counts().index[:8]]
            last = x.columns[-1]
            B.add_fig(f"{c} × {target}", C.grouped_bars(x.index, {i: 100 * x[i] for i in x}, y="%", x=c, stack=True, height=360), tr("Composição percentual de cada categoria.", "Percentage make-up of each category."), tr(f"«{last}» é mais frequente em {c} = **{x[last].idxmax()}** ({pct(x[last].max(), 0)}) e menos em **{x[last].idxmin()}** ({pct(x[last].min(), 0)}).", f"“{last}” is most frequent for {c} = **{x[last].idxmax()}** ({pct(x[last].max(), 0)}) and least for **{x[last].idxmin()}** ({pct(x[last].min(), 0)})."))
    return B


# ============================================================================= testes de hipóteses
def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    a = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]).clip(max=1)
    r = np.empty(len(p))
    r[o] = a
    return r


def hypothesis(df, a, b, alpha=0.05, dataset="") -> Analysis:
    """Escolhe o teste adequado ao par de variáveis e explica a escolha."""
    distinct(a, b)
    d = df[[a, b]].dropna()
    need(d, 8)
    na, nb = (pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 5 for c in (a, b))
    A = Analysis("testes", tr("Teste de hipóteses", "Hypothesis test") + f": {a} × {b}", dataset, {"a": a, "b": b, "alpha": alpha})
    sig = lambda p: p < alpha
    if na and nb:
        r, p = stats.pearsonr(d[a], d[b])
        rs, ps = stats.spearmanr(d[a], d[b])
        tau, pt = stats.kendalltau(d[a], d[b])
        z = np.arctanh(np.clip(rs, -.9999, .9999))
        se = np.sqrt((1 + rs ** 2 / 2) / (len(d) - 3))
        lo, hi = np.tanh([z - 1.96 * se, z + 1.96 * se])
        A.models = ["corr"]
        A.kpi("Spearman ρ", num(rs, 3), f"IC 95%: {num(lo, 2)} – {num(hi, 2)} · {pval(ps)}")
        A.kpi("Pearson r", num(r, 3), pval(p))
        A.kpi("Kendall τ", num(tau, 3), pval(pt))
        st = tr("forte", "strong") if abs(rs) > .5 else tr("moderada", "moderate") if abs(rs) > .3 else tr("fraca", "weak") if abs(rs) > .1 else tr("quase nula", "negligible")
        A.find(tr(f"**H₀:** não há relação monótona entre {a} e {b}. {'Rejeita-se' if sig(ps) else 'Não se rejeita'} H₀ ({pval(ps)}).", f"**H₀:** no monotonic relationship between {a} and {b}. H₀ is {'rejected' if sig(ps) else 'not rejected'} ({pval(ps)})."), tr(f"A relação é **{st}** e {'positiva' if rs > 0 else 'negativa'} (ρ = {num(rs, 2)}): as ordens partilham cerca de {pct(rs ** 2, 0)} da variação.", f"The relationship is **{st}** and {'positive' if rs > 0 else 'negative'} (ρ = {num(rs, 2)}): ranks share about {pct(rs ** 2, 0)} of variation."))
        if abs(r - rs) > .15:
            A.warn(tr("Pearson e Spearman diferem bastante: relação não linear ou valores extremos. Confie mais em Spearman.", "Pearson and Spearman differ: non-linear relationship or outliers. Trust Spearman more."))
        s = d.sample(min(1500, len(d)), random_state=0)
        A.add_fig(f"{a} × {b}", C.scatter(s[a], s[b], xl=a, yl=b), tr("Cada ponto é um caso.", "Each point is a case."), tr(f"Relação {st} e {'positiva' if rs > 0 else 'negativa'} (ρ = {num(rs, 2)}).", f"{st.capitalize()} {'positive' if rs > 0 else 'negative'} relationship (ρ = {num(rs, 2)})."))
    elif na != nb:
        v, g = (a, b) if na else (b, a)
        G = {k: x[v].to_numpy(float) for k, x in d.assign(**{g: d[g].astype(str)}).groupby(g) if len(x) >= 3}
        if len(G) < 2:
            raise DataError(tr("São precisos pelo menos dois grupos com 3 ou mais casos.", "At least two groups with 3+ cases are needed."))
        if len(G) > 15:
            raise DataError(tr("Demasiados grupos (máximo 15).", "Too many groups (max 15)."))
        x = list(G.values())
        norm = all(stats.shapiro(i[:4000])[1] > .05 if len(i) < 50 and np.std(i) > 0 else abs(stats.skew(i)) < 1.5 for i in x)
        lev = stats.levene(*x)[1]
        if len(G) == 2:
            t, p1 = stats.ttest_ind(*x, equal_var=False)
            u, p2 = stats.mannwhitneyu(*x)
            sp = np.sqrt((x[0].var(ddof=1) + x[1].var(ddof=1)) / 2)
            dc = (x[0].mean() - x[1].mean()) / sp if sp else 0
            ci = stats.ttest_ind(*x, equal_var=False).confidence_interval()
            eff, en, es = dc, tr("d de Cohen", "Cohen's d"), tr("grande", "large") if abs(dc) > .8 else tr("médio", "medium") if abs(dc) > .5 else tr("pequeno", "small") if abs(dc) > .2 else tr("desprezável", "negligible")
            n1, n2 = tr("t de Welch", "Welch's t"), "Mann-Whitney U"
            ks = list(G)
            A.find(tr(f"Diferença de médias ({ks[0]} − {ks[1]}): **{num(x[0].mean() - x[1].mean(), 2)}**, IC 95% de {num(ci.low, 2)} a {num(ci.high, 2)}.", f"Mean difference ({ks[0]} − {ks[1]}): **{num(x[0].mean() - x[1].mean(), 2)}**, 95% CI {num(ci.low, 2)} to {num(ci.high, 2)}."))
        else:
            p1 = stats.f_oneway(*x, equal_var=False)[1]
            h, p2 = stats.kruskal(*x)
            e2 = eta(np.repeat(list(G), [len(i) for i in x]), np.concatenate(x)) ** 2
            eff, en, es = e2, "η²", tr("grande", "large") if e2 > .14 else tr("médio", "medium") if e2 > .06 else tr("pequeno", "small") if e2 > .01 else tr("desprezável", "negligible")
            n1, n2 = tr("ANOVA de Welch", "Welch's ANOVA"), "Kruskal-Wallis"
        p, used = (p1, n1) if norm else (p2, n2)
        A.models = ["ttest"]
        A.kpi(used, pval(p), tr("Teste recomendado para estes dados.", "Recommended test for this data."))
        A.kpi(n2 if norm else n1, pval(p2 if norm else p1), tr("Teste alternativo, para confirmar.", "Alternative test, for confirmation."))
        A.kpi(en, num(eff, 2), tr("Dimensão do efeito: ", "Effect size: ") + es)
        A.find(tr(f"**H₀:** {v} é igual em todos os grupos de {g}. {'Rejeita-se' if sig(p) else 'Não se rejeita'} H₀ ({used}, {pval(p)}).", f"**H₀:** {v} is equal across groups of {g}. H₀ is {'rejected' if sig(p) else 'not rejected'} ({used}, {pval(p)})."),
               tr(f"Escolheu-se **{used}** porque as distribuições {'não se afastam muito da normal' if norm else 'se afastam da normal'}. O efeito é **{es}** ({en} = {num(eff, 2)}).", f"**{used}** was chosen because distributions {'are close to normal' if norm else 'depart from normal'}. The effect is **{es}** ({en} = {num(eff, 2)})."))
        if lev < .05:
            A.find(tr(f"As variâncias diferem entre grupos (Levene, {pval(lev)}); os testes de Welch já têm isso em conta.", f"Variances differ between groups (Levene, {pval(lev)}); Welch tests allow for this."))
        o = sorted(G, key=lambda k: -np.median(G[k]))
        A.add_fig(tr(f"{v} por {g}", f"{v} by {g}"), C.box({k: G[k] for k in o}, v), tr("Linha central = mediana; caixa = metade central dos casos; pontos = valores extremos.", "Centre line = median; box = middle half; dots = extremes."), tr(f"Mediana mais alta em **{o[0]}** ({num(np.median(G[o[0]]), 2)}); mais baixa em **{o[-1]}** ({num(np.median(G[o[-1]]), 2)}).", f"Highest median in **{o[0]}** ({num(np.median(G[o[0]]), 2)}); lowest in **{o[-1]}** ({num(np.median(G[o[-1]]), 2)})."))
        A.add_tab(tr("Resumo por grupo", "Summary by group"), pd.DataFrame([{g: k, "n": len(i), tr("Média", "Mean"): i.mean(), tr("Mediana", "Median"): np.median(i), tr("Desvio-padrão", "SD"): i.std(ddof=1), tr("IC 95% da média", "95% CI of mean"): f"{num(i.mean() - 1.96 * i.std(ddof=1) / np.sqrt(len(i)), 2)} – {num(i.mean() + 1.96 * i.std(ddof=1) / np.sqrt(len(i)), 2)}"} for k, i in G.items()]).round(3))
        if len(G) > 2:
            ks = list(G)
            pr = [(i, j) for q, i in enumerate(ks) for j in ks[q + 1:]]
            raw = [stats.mannwhitneyu(G[i], G[j])[1] if not norm else stats.ttest_ind(G[i], G[j], equal_var=False)[1] for i, j in pr]
            ad = holm(raw)
            T = pd.DataFrame({tr("Comparação", "Comparison"): [f"{i} – {j}" for i, j in pr], tr("Diferença de médias", "Mean difference"): [round(G[i].mean() - G[j].mean(), 3) for i, j in pr], tr("p ajustado (Holm)", "Adjusted p (Holm)"): ad.round(4), tr("Significativa", "Significant"): [tr("Sim", "Yes") if sig(q) else tr("Não", "No") for q in ad]}).sort_values(tr("p ajustado (Holm)", "Adjusted p (Holm)"), ignore_index=True)
            A.add_tab(tr("Comparações entre pares", "Pairwise comparisons"), T, tr("O ajuste de Holm evita falsos positivos por se fazerem várias comparações.", "Holm's adjustment guards against false positives from multiple comparisons."))
            A.find(tr(f"{int(sum(sig(q) for q in ad))} de {len(pr)} pares diferem significativamente após correção de Holm.", f"{int(sum(sig(q) for q in ad))} of {len(pr)} pairs differ significantly after Holm correction."))
    else:
        t = pd.crosstab(d[a].astype(str), d[b].astype(str))
        if max(t.shape) > 20 or min(t.shape) < 2:
            raise DataError(tr("Cada variável deve ter entre 2 e 20 categorias.", "Each variable must have between 2 and 20 categories."))
        chi, p, dof, ex = stats.chi2_contingency(t)
        v = cramers_v(d[a].astype(str), d[b].astype(str))
        A.models = ["chi2"]
        used = tr("Qui-quadrado", "Chi-square")
        if (ex < 5).mean() > .2:
            if t.shape == (2, 2):
                p, used = stats.fisher_exact(t)[1], tr("Exato de Fisher", "Fisher's exact")
            else:
                A.warn(tr(f"{pct((ex < 5).mean(), 0)} das células têm frequência esperada inferior a 5: o qui-quadrado é aproximado. Junte categorias raras.", f"{pct((ex < 5).mean(), 0)} of cells have expected count below 5: chi-square is approximate. Merge rare categories."))
        s = tr("forte", "strong") if v > .5 else tr("moderada", "moderate") if v > .3 else tr("fraca", "weak") if v > .1 else tr("desprezável", "negligible")
        A.kpi(used, pval(p), f"χ² = {num(chi, 2)}; gl = {dof}")
        A.kpi(tr("V de Cramér", "Cramér's V"), num(v, 2), s)
        if t.shape == (2, 2) and (t.to_numpy() > 0).all():
            m = t.to_numpy()
            orr = m[0, 0] * m[1, 1] / (m[0, 1] * m[1, 0])
            e = 1.96 * np.sqrt((1 / m).sum())
            A.kpi(tr("Razão de chances", "Odds ratio"), num(orr, 2), f"IC 95%: {num(np.exp(np.log(orr) - e), 2)} – {num(np.exp(np.log(orr) + e), 2)}")
        A.find(tr(f"**H₀:** {a} e {b} são independentes. {'Rejeita-se' if sig(p) else 'Não se rejeita'} H₀ ({used}, {pval(p)}).", f"**H₀:** {a} and {b} are independent. H₀ is {'rejected' if sig(p) else 'not rejected'} ({used}, {pval(p)})."), tr(f"A associação é **{s}** (V de Cramér = {num(v, 2)}).", f"The association is **{s}** (Cramér's V = {num(v, 2)})."))
        Z = (t - ex) / np.sqrt(ex)
        i, j = np.unravel_index(np.abs(Z.to_numpy()).argmax(), Z.shape)
        q_ = 100 * t.iloc[:, -1] / t.sum(axis=1)
        A.add_fig(tr("Percentagens por linha", "Row percentages"), C.heat(100 * t.div(t.sum(axis=1), axis=0), t.columns, t.index, fmt=1, xl=b, yl=a, annotate=True), tr("Cada linha soma 100%.", "Each row sums to 100%."), tr(f"«{t.columns[-1]}» vai de {num(q_.min(), 0)}% (em **{q_.idxmin()}**) a {num(q_.max(), 0)}% (em **{q_.idxmax()}**).", f"“{t.columns[-1]}” ranges from {num(q_.min(), 0)}% (**{q_.idxmin()}**) to {num(q_.max(), 0)}% (**{q_.idxmax()}**)."))
        A.add_fig(tr("Onde está a associação (resíduos)", "Where the association lies (residuals)"), C.heat(Z, t.columns, t.index, diverging=True, fmt=1, xl=b, yl=a, annotate=True), tr("Azul: mais casos do que o esperado se fossem independentes; vermelho: menos. Acima de 2 (em módulo) é relevante.", "Blue: more cases than expected under independence; red: fewer. Beyond 2 in absolute value is notable."), tr(f"O maior desvio é {a} = **{Z.index[i]}** com {b} = **{Z.columns[j]}** ({num(Z.iloc[i, j], 1)}).", f"The largest deviation is {a} = **{Z.index[i]}** with {b} = **{Z.columns[j]}** ({num(Z.iloc[i, j], 1)})."))
        A.add_tab(tr("Contagens", "Counts"), t.reset_index())
    A.warn(tr("Um valor p mede a compatibilidade dos dados com H₀; não mede a importância do efeito nem prova causa. Com amostras grandes, efeitos minúsculos tornam-se «significativos».", "A p-value measures compatibility with H₀; not effect importance nor causation. With large samples, tiny effects become “significant”."))
    if len(d) > 5000:
        A.warn(tr(f"Amostra grande ({num(len(d))}): olhe sobretudo para a dimensão do efeito.", f"Large sample ({num(len(d))}): focus on effect size."))
    A.act(tr("Decida pela dimensão do efeito e pelo intervalo de confiança, não só pelo valor p.", "Decide on effect size and confidence interval, not the p-value alone."))
    return A


def ab_test(n1, c1, n2, c2, alpha=0.05, dataset="", mde=None) -> Analysis:
    """Teste A/B de proporções: frequencista e bayesiano, com potência e dimensão de amostra."""
    if min(n1, n2) < 1 or c1 > n1 or c2 > n2 or min(c1, c2) < 0:
        raise DataError(tr("Verifique os valores: as conversões não podem exceder os visitantes.", "Check the values: conversions cannot exceed visitors."))
    p1, p2 = c1 / n1, c2 / n2
    pp = (c1 + c2) / (n1 + n2)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se0 if se0 else 0
    p = 2 * stats.norm.sf(abs(z))
    from engines.supervised import wilson
    (l1, u1), (l2, u2) = wilson(c1, n1), wilson(c2, n2)
    lo, hi = p2 - p1 - np.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), p2 - p1 + np.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)      # Newcombe
    r = np.random.default_rng(0)
    a, b = r.beta(1 + c1, 1 + n1 - c1, 60000), r.beta(1 + c2, 1 + n2 - c2, 60000)
    pb, loss = float((b > a).mean()), float(np.maximum(a - b, 0).mean())
    A = Analysis("testes", tr("Teste A/B", "A/B test"), dataset, {"n_A": n1, "conv_A": c1, "n_B": n2, "conv_B": c2, "alpha": alpha}, models=["ab"])
    A.kpi(tr("Taxa A", "Rate A"), pct(p1, 2), f"IC 95%: {pct(l1, 2)} – {pct(u1, 2)}")
    A.kpi(tr("Taxa B", "Rate B"), pct(p2, 2), f"IC 95%: {pct(l2, 2)} – {pct(u2, 2)}")
    A.kpi(tr("Variação relativa", "Relative lift"), pct(p2 / p1 - 1) if p1 else "—")
    A.kpi(tr("Valor p", "p-value"), pval(p).replace("p = ", ""), tr("Teste z de duas proporções, bilateral.", "Two-sided two-proportion z test."))
    A.kpi(tr("P(B melhor que A)", "P(B beats A)"), pct(pb), tr("Bayesiano, com distribuição inicial uniforme.", "Bayesian, uniform prior."))
    sig = p < alpha
    A.find(tr(f"B − A = **{num(100 * (p2 - p1), 2)} pontos percentuais** (IC 95% de {num(100 * lo, 2)} a {num(100 * hi, 2)}).", f"B − A = **{num(100 * (p2 - p1), 2)} percentage points** (95% CI {num(100 * lo, 2)} to {num(100 * hi, 2)})."),
           tr(f"A diferença {'é' if sig else 'não é'} estatisticamente significativa a {pct(alpha, 0)} ({pval(p)}).", f"The difference {'is' if sig else 'is not'} statistically significant at {pct(alpha, 0)} ({pval(p)})."),
           tr(f"Probabilidade de B ser melhor: **{pct(pb)}**. Se escolher B e estiver errado, a perda média esperada é {num(100 * loss, 3)} pontos percentuais.", f"Probability that B is better: **{pct(pb)}**. If you pick B and are wrong, the expected loss is {num(100 * loss, 3)} pp."))
    xs = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 220)
    A.add_fig(tr("Taxas plausíveis para A e B", "Plausible rates for A and B"), C.lines(100 * xs, {"A": stats.beta.pdf(xs, 1 + c1, 1 + n1 - c1), "B": stats.beta.pdf(xs, 1 + c2, 1 + n2 - c2)}, tr("Taxa de conversão (%)", "Conversion rate (%)"), tr("Densidade", "Density"), 360), tr("Cada curva mostra que taxas verdadeiras são compatíveis com os dados. Quanto menos se sobrepõem, mais clara é a diferença.", "Each curve shows which true rates are compatible with the data. Less overlap, clearer difference."), tr("As curvas quase não se sobrepõem." if p < .001 else "As curvas sobrepõem-se: ainda há incerteza.", "The curves barely overlap." if p < .001 else "The curves overlap: uncertainty remains."))
    m = mde or max(abs(p2 - p1), .1 * max(p1, .01))
    nn = lambda m_: int(np.ceil((stats.norm.ppf(1 - alpha / 2) * np.sqrt(2 * (p1 + m_ / 2) * (1 - p1 - m_ / 2)) + stats.norm.ppf(.8) * np.sqrt(p1 * (1 - p1) + (p1 + m_) * (1 - p1 - m_))) ** 2 / m_ ** 2)) if 0 < p1 + m_ < 1 else np.nan
    ms = np.array([.25, .5, 1, 1.5, 2, 3]) * m
    ms = ms[p1 + ms < .98]
    A.add_tab(tr("Dimensão de amostra necessária por grupo (potência 80%)", "Sample size per group (80% power)"), pd.DataFrame({tr("Diferença a detetar (pontos percentuais)", "Detectable difference (pp)"): (100 * ms).round(2), tr("Casos por grupo", "Cases per group"): [nn(i) for i in ms]}), tr("Defina a amostra antes de começar; parar assim que o valor p desce abaixo de 5% aumenta muito os falsos positivos.", "Fix the sample before starting; stopping as soon as p drops below 5% greatly inflates false positives."))
    need_n = nn(abs(p2 - p1)) if p1 != p2 else np.nan
    if not sig and np.isfinite(need_n) and need_n > min(n1, n2):
        A.act(tr(f"Para confirmar uma diferença desta dimensão seriam precisos cerca de {num(need_n)} casos por grupo.", f"Confirming a difference this size would need about {num(need_n)} cases per group."))
    A.act(tr("Se B for melhor e a diferença compensar o custo da mudança, adote B; caso contrário, mantenha A.", "If B is better and the gain justifies the cost, adopt B; otherwise keep A."))
    srm = stats.chisquare([n1, n2])[1]
    if srm < .001:
        A.warn(tr(f"Os grupos têm dimensões muito diferentes ({num(n1)} e {num(n2)}). Se a divisão devia ser 50/50, há um problema na atribuição aleatória.", f"Group sizes differ a lot ({num(n1)} vs {num(n2)}). If the split should be 50/50, randomisation is broken."))
    A.warn(tr("Só é válido como prova de efeito se os casos tiverem sido atribuídos a A e B ao acaso.", "Only valid as proof of effect if cases were randomly assigned to A and B."))
    return A


# ============================================================================= regressão explicativa
def inference(df, target, features=None, family="auto", dataset="") -> Analysis:
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor as VIF
    import warnings
    warnings.filterwarnings("ignore", module="statsmodels")
    features = [c for c in (features or default_features(df, target)) if c != target]
    d = df[[target] + features].copy()
    n0 = len(d)
    d = d.dropna().reset_index(drop=True)
    X = make_X(d, features)
    nu, ca = split_types(X)
    for c in list(ca):
        if X[c].nunique() > 15:
            X = X.drop(columns=c)
            ca.remove(c)
    Xd = pd.get_dummies(X, columns=ca, drop_first=True, dtype=float)
    Xd = Xd[[c for c in Xd if Xd[c].std() > 0]]
    need(d, Xd.shape[1] + 15)
    k = kind(d[target])
    pos = None
    if family == "auto":
        v = d[target]
        if k == "bin" or v.nunique() == 2:
            family = "logit"
        elif pd.api.types.is_numeric_dtype(v):
            family = "poisson" if (v >= 0).all() and np.allclose(v % 1, 0) and v.nunique() < 15 else "ols"
        else:
            raise DataError(tr("A variável dependente deve ser numérica ou binária.", "The dependent variable must be numeric or binary."))
    if family == "logit":
        if d[target].nunique() != 2:
            raise DataError(tr("A regressão logística exige uma variável com dois valores.", "Logit needs a two-valued variable."))
        ks = sorted(d[target].astype(str).unique())
        pos = next((i for i in ks if i.lower() in ("sim", "yes", "1", "1.0", "true")), ks[-1])
        y = (d[target].astype(str) == pos).astype(float)
    else:
        if not pd.api.types.is_numeric_dtype(d[target]):
            raise DataError(tr("A variável dependente deve ser numérica.", "The dependent variable must be numeric."))
        y = d[target].astype(float)
        if family in ("poisson", "negbin") and (y < 0).any():
            raise DataError(tr("Modelos de contagem exigem valores não negativos.", "Count models need non-negative values."))
    Xc = sm.add_constant(Xd, has_constant="add")
    nm = {"ols": tr("Regressão linear (OLS)", "Linear regression (OLS)"), "logit": tr("Regressão logística", "Logistic regression"), "poisson": tr("Regressão de Poisson", "Poisson regression"), "negbin": tr("Binomial negativa", "Negative binomial")}[family]
    A = Analysis("regressao_inf", f"{nm}: {target}", dataset, {"target": target, "features": features, "family": family}, models=[{"ols": "ols", "logit": "logreg", "poisson": "poisson", "negbin": "negbin"}[family]])
    try:
        if family == "ols":
            m = sm.OLS(y, Xc).fit()
            bp = het_breuschpagan(m.resid, Xc)[1]
            rb = m.get_robustcov_results("HC3") if bp < .05 else m
            P = pd.DataFrame({"b": m.params.to_numpy(), "p": np.asarray(rb.pvalues)}, index=Xc.columns)
            ci = np.asarray(rb.conf_int())
        else:
            m = sm.Logit(y, Xc).fit(disp=0, maxiter=200) if family == "logit" else (sm.Poisson(y, Xc).fit(disp=0, maxiter=200, cov_type="HC1") if family == "poisson" else sm.NegativeBinomial(y, Xc).fit(disp=0, maxiter=300))
            P = pd.DataFrame({"b": m.params, "p": m.pvalues}).loc[Xc.columns]
            ci = m.conf_int().loc[Xc.columns].to_numpy()
        if family == "negbin" and not np.isfinite(P.to_numpy()).all():
            raise DataError(tr("A binomial negativa não é estimável: os dados não mostram sobredispersão. Use a regressão de Poisson.", "The negative binomial is not estimable: no overdispersion in the data. Use Poisson regression."))
    except DataError:
        raise
    except Exception as e:
        raise DataError(tr(f"O modelo não convergiu ({type(e).__name__}). Pode haver separação perfeita ou variáveis redundantes: retire variáveis.", f"The model did not converge ({type(e).__name__}). There may be perfect separation or redundant features: remove some.")) from e
    P["lo"], P["hi"] = ci[:, 0], ci[:, 1]
    P = P.drop(index="const")
    if not np.isfinite(P.to_numpy()).all() or (family == "logit" and P.b.abs().max() > 25):
        A.warn(tr("Alguns coeficientes não são estimáveis (separação ou redundância perfeita). Retire variáveis.", "Some coefficients are not estimable (separation or perfect redundancy). Remove features."))
    ratio = family != "ols"
    en = {"logit": tr("Razão de chances (OR)", "Odds ratio (OR)"), "poisson": tr("Razão de taxas (IRR)", "Rate ratio (IRR)"), "negbin": tr("Razão de taxas (IRR)", "Rate ratio (IRR)")}.get(family)
    T = pd.DataFrame({tr("Variável", "Variable"): P.index, tr("Coeficiente", "Coefficient"): P.b.to_numpy()})
    if ratio:
        T[en] = np.exp(P.b.clip(-30, 30)).to_numpy()
    E = (lambda v: np.exp(np.clip(v, -30, 30))) if ratio else (lambda v: v)
    T[tr("IC 95% inf.", "95% CI low")], T[tr("IC 95% sup.", "95% CI high")], T[tr("Valor p", "p-value")] = E(P.lo.to_numpy()), E(P.hi.to_numpy()), P.p.to_numpy()
    T[tr("Signif.", "Signif.")] = ["+++" if p < .001 else "++" if p < .01 else "+" if p < .05 else "" for p in P.p]
    if family == "ols":
        A.kpi("R²", num(m.rsquared), tr("Variação explicada na amostra.", "In-sample variance explained."))
        A.kpi(tr("R² ajustado", "Adjusted R²"), num(m.rsquared_adj), tr("Penaliza variáveis inúteis.", "Penalises useless features."))
        A.kpi(tr("Teste F global", "Overall F test"), pval(float(m.f_pvalue)))
        A.find(tr(f"O modelo explica **{pct(m.rsquared, 0)}** da variação de {target} nesta amostra.", f"The model explains **{pct(m.rsquared, 0)}** of the variation in {target} in this sample."))
    else:
        A.kpi("Pseudo-R² (McFadden)", num(m.prsquared), tr("0,2 a 0,4 já indica bom ajuste.", "0.2–0.4 already indicates good fit."))
        A.kpi(tr("Razão de verosimilhança", "Likelihood ratio"), pval(float(m.llr_pvalue)))
        A.kpi("AIC", num(m.aic, 0), tr("Compare modelos na mesma amostra: menor é melhor.", "Compare models on the same sample: lower is better."))
        if family == "logit":
            from sklearn.metrics import roc_auc_score
            A.kpi(tr("AUC (na amostra)", "AUC (in-sample)"), num(roc_auc_score(y, m.predict(Xc))))
    A.kpi("n", num(len(d)))
    A.add_tab(tr("Coeficientes", "Coefficients"), T.round(4), tr("+++ p < 0,001; ++ p < 0,01; + p < 0,05. Categóricas comparadas com a primeira categoria por ordem alfabética.", "+++ p < 0.001; ++ p < 0.01; + p < 0.05. Categorical variables compared with the first category alphabetically.") + (tr(" Erros-padrão robustos (HC3), por haver heterocedasticidade.", " Robust (HC3) standard errors due to heteroscedasticity.") if family == "ols" and bp < .05 else ""))
    s = P[(P.p < .05) & np.isfinite(P.b)].copy()
    sdx = Xd.std()
    s["w"] = (s.b * sdx.reindex(s.index)).abs()
    s = s.sort_values("w", ascending=False)
    for v, r in s.head(5).iterrows():
        dm = v not in nu
        if family == "ols":
            what = tr(f"pertencer a «{v}» está associado a uma diferença de **{num(r.b, 2)}** em {target}", f"being “{v}” is associated with a difference of **{num(r.b, 2)}** in {target}") if dm else tr(f"cada unidade adicional de **{v}** está associada a uma variação de **{num(r.b, 3)}** em {target}", f"each extra unit of **{v}** is associated with a change of **{num(r.b, 3)}** in {target}")
        else:
            q = np.exp(r.b)
            w = tr("as chances de «" + str(pos) + "»", "the odds of “" + str(pos) + "”") if family == "logit" else tr(f"o valor esperado de {target}", f"the expected {target}")
            what = (tr(f"pertencer a «{v}»", f"being “{v}”") if dm else tr(f"cada unidade adicional de **{v}**", f"each extra unit of **{v}**")) + " " + tr("multiplica", "multiplies") + f" {w} {tr('por', 'by')} **{num(q, 2)}** ({'+' if q > 1 else ''}{num(100 * (q - 1), 0)}%)"
        A.find(tr("Mantendo o resto constante, ", "Other things equal, ") + what + f" ({pval(r.p)}).")
    ns = P[P.p >= .05].index.tolist()
    if ns:
        A.find(tr(f"Sem efeito estatisticamente demonstrado: {join(ns[:8])}.", f"No statistically demonstrated effect: {join(ns[:8])}."))
    import plotly.graph_objects as go
    Q = P.copy()
    sc = sdx.reindex(Q.index).where([i in nu for i in Q.index], 1.0)
    Q[["b", "lo", "hi"]] = Q[["b", "lo", "hi"]].mul(sc, axis=0)
    Q = Q[np.isfinite(Q.b)].reindex(Q.b.abs().sort_values(ascending=False).index).head(18)[::-1]
    f = go.Figure()
    for flag, col, lab in ((True, C.PAL[0], tr("Significativo (p < 0,05)", "Significant (p < 0.05)")), (False, C.MUTE, tr("Não significativo", "Not significant"))):
        z = Q[(Q.p < .05) == flag]
        if len(z):
            f.add_scatter(x=C.L(z.b), y=[C.short(i) for i in z.index], mode="markers", marker=dict(size=10, color=col), name=lab)
            for i, r in z.iterrows():
                f.add_scatter(x=[float(r.lo), float(r.hi)], y=[C.short(i)] * 2, mode="lines", line=dict(color=col, width=2), showlegend=False, hoverinfo="skip")
    C.style(f, tr("Efeito de +1 desvio-padrão (numéricas) ou de pertencer à categoria", "Effect of +1 SD (numeric) or of belonging to the category") + (" (log)" if ratio else ""), "", max(300, 110 + 28 * len(Q)), legend=True)
    f.update_yaxes(type="category", categoryorder="array", categoryarray=[C.short(i) for i in Q.index])
    C.ref_line(f, x=0)
    A.add_fig(tr("Efeitos e intervalos de confiança de 95%", "Effects and 95% confidence intervals"), f, tr("Se a linha cruza zero, o efeito não se distingue do acaso. À direita aumenta, à esquerda diminui.", "If the line crosses zero, the effect is indistinguishable from chance. Right increases, left decreases."), tr(f"O efeito mais forte é o de **{Q.index[-1]}**.", f"The strongest effect is **{Q.index[-1]}**.") if len(Q) else "")
    if Xd.shape[1] > 1:
        vi = pd.Series([VIF(Xc.to_numpy(float), i) for i in range(1, Xc.shape[1])], Xd.columns).sort_values(ascending=False)
        bad = vi[vi > 10]
        if len(bad):
            A.warn(tr(f"Multicolinearidade forte (VIF > 10) em {join(bad.index[:5])}: os coeficientes destas variáveis são instáveis.", f"Strong multicollinearity (VIF > 10) in {join(bad.index[:5])}: these coefficients are unstable."))
        A.add_tab(tr("Multicolinearidade (VIF)", "Multicollinearity (VIF)"), pd.DataFrame({tr("Variável", "Variable"): vi.index[:20], "VIF": vi.round(2).to_numpy()[:20]}), tr("< 5 sem problema; 5 a 10 atenção; > 10 problema.", "< 5 fine; 5–10 caution; > 10 problem."))
    if family == "ols":
        e, fit = m.resid.to_numpy(), m.fittedvalues.to_numpy()
        from statsmodels.stats.stattools import durbin_watson, jarque_bera
        jb, dw = jarque_bera(e)[1], durbin_watson(e)
        from statsmodels.stats.outliers_influence import OLSInfluence
        ck = OLSInfluence(m).cooks_distance[0]
        infl = int((ck > 4 / len(d)).sum())
        A.add_tab(tr("Verificação dos pressupostos", "Assumption checks"), pd.DataFrame([
            [tr("Homocedasticidade (Breusch-Pagan)", "Homoscedasticity (Breusch-Pagan)"), pval(bp), tr("Violada: usados erros robustos", "Violated: robust errors used") if bp < .05 else "OK"],
            [tr("Normalidade dos resíduos (Jarque-Bera)", "Residual normality (Jarque-Bera)"), pval(jb), tr("Violada; pouco grave com n grande", "Violated; minor with large n") if jb < .05 else "OK"],
            [tr("Independência (Durbin-Watson)", "Independence (Durbin-Watson)"), num(dw, 2), "OK" if 1.5 < dw < 2.5 else tr("Possível autocorrelação", "Possible autocorrelation")],
            [tr("Casos influentes (Cook > 4/n)", "Influential cases (Cook > 4/n)"), str(infl), "OK" if infl < .05 * len(d) else tr("Rever estes casos", "Review these cases")]], columns=[tr("Pressuposto", "Assumption"), tr("Resultado", "Result"), tr("Leitura", "Reading")]))
        g = C.scatter(fit, e, xl=tr("Valor ajustado", "Fitted"), yl=tr("Resíduo", "Residual"), height=340)
        C.ref_line(g, y=0)
        A.add_fig(tr("Resíduos", "Residuals"), g, tr("Uma nuvem sem padrão apoia o modelo linear; curvas ou funis apontam problemas.", "A patternless cloud supports the linear model; curves or funnels point to problems."), tr("O teste deteta variância não constante." if bp < .05 else "Sem sinal forte de variância não constante.", "The test detects non-constant variance." if bp < .05 else "No strong sign of non-constant variance."))
        (so, sr), _ = stats.probplot(e / e.std())
        h = C.scatter(so, sr, xl=tr("Quantis teóricos (normal)", "Theoretical quantiles (normal)"), yl=tr("Quantis dos resíduos", "Residual quantiles"), height=340)
        C.diagonal(h, so.min(), so.max())
        h.update_layout(showlegend=False)
        A.add_fig("Q-Q plot", h, tr("Pontos sobre a linha indicam resíduos normais; desvios nas pontas indicam valores extremos.", "Points on the line indicate normal residuals; deviations at the ends indicate extremes."), tr("Os resíduos afastam-se da normal." if jb < .05 else "Resíduos compatíveis com a normal.", "Residuals depart from normal." if jb < .05 else "Residuals compatible with normal."))
    elif family == "poisson":
        dsp = float((m.resid ** 2 / m.predict(Xc)).sum() / m.df_resid)
        A.kpi(tr("Dispersão", "Dispersion"), num(dsp, 2), tr("≈ 1 é o esperado na Poisson.", "≈ 1 is expected for Poisson."))
        if dsp > 1.5:
            A.act(tr(f"Há sobredispersão ({num(dsp, 2)}): experimente a binomial negativa.", f"There is overdispersion ({num(dsp, 2)}): try the negative binomial."))
    if n0 > len(d):
        A.warn(tr(f"{num(n0 - len(d))} linhas com valores em falta foram excluídas.", f"{num(n0 - len(d))} rows with missing values were excluded."))
    A.warn(tr("Os coeficientes descrevem associações condicionais; só têm leitura causal se todas as causas comuns relevantes estiverem no modelo.", "Coefficients describe conditional associations; causal only if all relevant common causes are in the model."))
    return A


# ============================================================================= inferência causal
def causal(df, treatment, outcome, confounders, treated=None, dataset="", boots=120) -> Analysis:
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from core.data import preprocessor
    distinct(treatment, outcome)
    confounders = [c for c in dict.fromkeys(confounders) if c not in (treatment, outcome)]
    d = df[[treatment, outcome] + confounders].dropna(subset=[treatment, outcome]).reset_index(drop=True)
    if d[treatment].nunique() != 2:
        raise DataError(tr("O tratamento deve ter exatamente dois valores.", "The treatment must have exactly two values."))
    if not confounders:
        raise DataError(tr("Escolha pelo menos uma variável de confusão.", "Choose at least one confounder."))
    lab = d[treatment].map(lambda v: str(int(v)) if isinstance(v, (int, float, np.number)) and v == int(v) else str(v))
    ks = sorted(lab.unique())
    treated = str(treated) if treated is not None and str(treated) in ks else next((k for k in ks if k.lower() in ("1", "sim", "yes", "true")), ks[-1])
    T = (lab == treated).to_numpy().astype(int)
    o = d[outcome]
    if not pd.api.types.is_numeric_dtype(o):
        if o.nunique() != 2:
            raise DataError(tr("O resultado deve ser numérico ou binário.", "The outcome must be numeric or binary."))
        o = (o.astype(str) == sorted(o.astype(str).unique())[-1]).astype(float)
    y = o.to_numpy(float)
    if min(T.sum(), (1 - T).sum()) < 20:
        raise DataError(tr("São precisos pelo menos 20 casos em cada grupo.", "At least 20 cases per group are needed."))
    X = make_X(d, confounders)
    M = np.asarray(preprocessor(X).fit_transform(X), float)

    def est(i):
        m, t, v = M[i], T[i], y[i]
        e = LogisticRegression(max_iter=1000).fit(m, t).predict_proba(m)[:, 1].clip(.02, .98)
        m1, m0 = LinearRegression().fit(m[t == 1], v[t == 1]).predict(m), LinearRegression().fit(m[t == 0], v[t == 0]).predict(m)
        w1, w0 = t / e, (1 - t) / (1 - e)
        lo = np.log(e / (1 - e))
        from sklearn.neighbors import NearestNeighbors
        j = NearestNeighbors(n_neighbors=1).fit(lo[t == 0][:, None]).kneighbors(lo[t == 1][:, None])[1].ravel()
        return dict(naive=v[t == 1].mean() - v[t == 0].mean(), reg=(m1 - m0).mean(), psm=(v[t == 1] - v[t == 0][j]).mean(), ipw=(w1 * v).sum() / w1.sum() - (w0 * v).sum() / w0.sum(), dr=(m1 - m0 + t * (v - m1) / e - (1 - t) * (v - m0) / (1 - e)).mean()), e
    P, e = est(np.arange(len(y)))
    r = np.random.default_rng(0)
    B = []
    for _ in range(boots):
        i = r.integers(0, len(y), len(y))
        if 5 < T[i].sum() < len(i) - 5:
            B.append(est(i)[0])
    B = pd.DataFrame(B)
    nm = {"naive": tr("Diferença simples (sem ajuste)", "Naive difference (unadjusted)"), "reg": tr("Ajuste por regressão", "Regression adjustment"), "psm": tr("Emparelhamento por propensão (ATT)", "Propensity score matching (ATT)"), "ipw": tr("Ponderação inversa (IPW)", "Inverse probability weighting (IPW)"), "dr": tr("Duplamente robusto (AIPW)", "Doubly robust (AIPW)")}
    R = pd.DataFrame({tr("Método", "Method"): [nm[k] for k in nm], tr("Efeito estimado", "Estimated effect"): [P[k] for k in nm], tr("IC 95% inf.", "95% CI low"): [B[k].quantile(.025) for k in nm], tr("IC 95% sup.", "95% CI high"): [B[k].quantile(.975) for k in nm]})
    lo, hi = B["dr"].quantile([.025, .975])
    A = Analysis("causal", tr("Efeito causal", "Causal effect") + f": {treatment} → {outcome}", dataset, {"treatment": treatment, "outcome": outcome, "confounders": confounders, "treated": treated}, models=["psm", "ipw", "dr"])
    A.kpi(tr("Efeito médio (AIPW)", "Average effect (AIPW)"), num(P["dr"], 2), f"IC 95%: {num(lo, 2)} – {num(hi, 2)}")
    A.kpi(tr("Diferença simples", "Naive difference"), num(P["naive"], 2), tr("Sem corrigir diferenças entre grupos.", "Without correcting for group differences."))
    A.kpi(tr("Tratados / controlo", "Treated / control"), f"{num(T.sum())} / {num((1 - T).sum())}")
    f = C.bars(R.iloc[:, 0], R.iloc[:, 1], x=tr("Efeito estimado em ", "Estimated effect on ") + outcome, err=(R.iloc[:, 3] - R.iloc[:, 2]) / 2, highlight=[1, 2, 3, 4])
    A.add_fig(tr("Efeito segundo cada método", "Effect by method"), f, tr("A barra cinzenta compara grupos que podiam já ser diferentes à partida; as azuis corrigem as diferenças observadas. A linha fina é o intervalo de 95% (bootstrap).", "The grey bar compares groups that may have differed from the start; blue bars correct observed differences. The thin line is the 95% bootstrap interval."),
              tr(f"O ajuste muda o efeito de {num(P['naive'], 2)} para cerca de {num(P['dr'], 2)}.", f"Adjustment moves the effect from {num(P['naive'], 2)} to about {num(P['dr'], 2)}."))
    A.add_tab(tr("Estimativas", "Estimates"), R.round(3), tr("O duplamente robusto mantém-se correto se pelo menos um dos dois modelos (propensão ou resultado) estiver bem especificado.", "Doubly robust stays correct if at least one model (propensity or outcome) is right."))
    sg = lo > 0 or hi < 0
    A.find(tr(f"Ajustando por {join(confounders[:6])}, o efeito médio estimado é **{num(P['dr'], 2)}** (IC 95% de {num(lo, 2)} a {num(hi, 2)}): " + ("o intervalo exclui zero." if sg else "o intervalo inclui zero, por isso o efeito não está demonstrado."), f"Adjusting for {join(confounders[:6])}, the estimated average effect is **{num(P['dr'], 2)}** (95% CI {num(lo, 2)} to {num(hi, 2)}): " + ("the interval excludes zero." if sg else "the interval includes zero, so the effect is not demonstrated.")))
    b = P["naive"] - P["dr"]
    if abs(b) > .15 * max(abs(P["dr"]), 1e-9):
        A.find(tr(f"A comparação simples está enviesada em **{num(b, 2)}**: os tratados já eram diferentes antes do tratamento.", f"The naive comparison is biased by **{num(b, 2)}**: treated cases already differed beforehand."))
    names = list(preprocessor(X).fit(X).get_feature_names_out())
    w = T / e + (1 - T) / (1 - e)
    wm = lambda v, t: np.average(v[T == t], weights=w[T == t])
    sd = np.sqrt((M[T == 1].var(0) + M[T == 0].var(0)) / 2)
    sd = np.where(sd > 0, sd, 1)
    s0 = np.abs(M[T == 1].mean(0) - M[T == 0].mean(0)) / sd
    s1 = np.abs(np.array([wm(M[:, j], 1) - wm(M[:, j], 0) for j in range(M.shape[1])])) / sd
    q = np.argsort(-s0)[:15]
    g = C.grouped_bars([names[j] for j in q][::-1], {tr("Antes do ajuste", "Before"): s0[q][::-1], tr("Depois do ajuste", "After"): s1[q][::-1]}, tr("Diferença padronizada absoluta", "Absolute standardised difference"), horizontal=True, height=max(320, 100 + 36 * len(q)))
    C.ref_line(g, x=.1, label=" 0,1")
    A.add_fig(tr("Equilíbrio entre grupos", "Covariate balance"), g, tr("Mede quão diferentes são tratados e controlo em cada variável. Depois do ajuste, valores abaixo de 0,1 indicam bom equilíbrio.", "How different treated and control are on each variable. After adjustment, values below 0.1 indicate good balance."), tr(f"Maior desequilíbrio: {num(s0.max(), 2)} antes, {num(s1.max(), 2)} depois.", f"Largest imbalance: {num(s0.max(), 2)} before, {num(s1.max(), 2)} after."))
    A.add_fig(tr("Sobreposição das propensões", "Propensity overlap"), C.hist(e, tr("Probabilidade de receber o tratamento", "Probability of treatment"), groups=np.where(T == 1, tr("Tratados", "Treated"), tr("Controlo", "Control")), height=340), tr("Só se podem comparar casos que existem nos dois grupos: as curvas devem sobrepor-se.", "Only cases present in both groups can be compared: the curves should overlap."), tr(f"{pct(((e < .05) | (e > .95)).mean())} dos casos têm propensão extrema.", f"{pct(((e < .05) | (e > .95)).mean())} of cases have extreme propensity."))
    if ((e < .05) | (e > .95)).mean() > .1:
        A.warn(tr("Pouca sobreposição: para parte dos casos não há comparação credível.", "Poor overlap: part of the cases has no credible comparison."))
    if s1.max() > .1:
        A.warn(tr("O ajuste não eliminou todo o desequilíbrio observado.", "Adjustment did not remove all observed imbalance."))
    A.warn(tr("**Pressuposto essencial:** não há causas comuns importantes fora da lista. Nenhum método o pode verificar com estes dados; só um ensaio aleatorizado o garante.", "**Key assumption:** no important common causes are missing. No method can verify this from the data; only a randomised trial guarantees it."), tr("Não inclua como confusão variáveis medidas depois do tratamento: podem apagar parte do efeito.", "Do not include variables measured after treatment as confounders: they can erase part of the effect."))
    A.act(tr("Se possível, confirme com um teste A/B aleatorizado.", "If possible, confirm with a randomised A/B test."))
    return A


def diff_in_diff(df, outcome, group, post, time=None, unit=None, dataset="") -> Analysis:
    import statsmodels.api as sm
    distinct(outcome, group, post, time)
    if time and not (pd.api.types.is_numeric_dtype(df[time]) or pd.api.types.is_datetime64_any_dtype(df[time])):
        raise DataError(tr(f"{time} deve ser uma data ou um número.", f"{time} must be a date or a number."))
    cs = list(dict.fromkeys([c for c in (outcome, group, post, time, unit) if c]))
    d = df[cs].dropna().reset_index(drop=True)
    for c in (group, post):
        if d[c].nunique() != 2:
            raise DataError(tr(f"{c} deve ter exatamente dois valores.", f"{c} must have exactly two values."))
    if not pd.api.types.is_numeric_dtype(d[outcome]):
        raise DataError(tr(f"{outcome} deve ser numérico.", f"{outcome} must be numeric."))
    if (pd.crosstab(d[group], d[post]) < 2).any().any():
        raise DataError(tr("Faltam casos em alguma combinação de grupo e período.", "Some group and period combination lacks cases."))
    gl, pl = sorted(d[group].astype(str).unique()), sorted(d[post].unique(), key=str)
    tl = next((k for k in gl if k.lower().startswith(("com ", "trat", "sim", "1", "yes", "treat"))), gl[-1])
    G, P = (d[group].astype(str) == tl).astype(float), (d[post] == pl[-1]).astype(float)
    X = sm.add_constant(pd.DataFrame({"g": G, "p": P, "gp": G * P}))
    ft = sm.OLS(d[outcome], X).fit(**(dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[unit])[0]}) if unit else dict(cov_type="HC1")))
    ef, (lo, hi), p = ft.params["gp"], ft.conf_int().loc["gp"], ft.pvalues["gp"]
    mm = d.groupby([group, post])[outcome].mean().unstack()
    A = Analysis("causal", tr("Diferenças em diferenças", "Difference-in-differences") + f": {outcome}", dataset, {"outcome": outcome, "group": group, "post": post, "time": time, "unit": unit}, models=["did"])
    A.kpi(tr("Efeito (DiD)", "Effect (DiD)"), num(ef, 2), f"IC 95%: {num(lo, 2)} – {num(hi, 2)}")
    A.kpi(tr("Valor p", "p-value"), pval(p).replace("p = ", ""), tr("Erros agrupados por unidade." if unit else "Erros robustos.", "Clustered errors." if unit else "Robust errors."))
    A.find(tr(f"O grupo «{tl}» melhorou **{num(ef, 2)}** além do que seria de esperar pela evolução do grupo de comparação (IC 95% de {num(lo, 2)} a {num(hi, 2)}, {pval(p)}).", f"Group “{tl}” changed by **{num(ef, 2)}** beyond the comparison group's evolution (95% CI {num(lo, 2)} to {num(hi, 2)}, {pval(p)}).") if ef > 0 else tr(f"O efeito estimado para «{tl}» é **{num(ef, 2)}** (IC 95% de {num(lo, 2)} a {num(hi, 2)}, {pval(p)}).", f"The estimated effect for “{tl}” is **{num(ef, 2)}** (95% CI {num(lo, 2)} to {num(hi, 2)}, {pval(p)})."))
    A.add_tab(tr("Médias por grupo e período", "Means by group and period"), mm.round(2).reset_index(), tr("DiD = (tratado depois − tratado antes) − (controlo depois − controlo antes).", "DiD = (treated after − before) − (control after − before)."))
    if time:
        w = d.groupby([time, group])[outcome].mean().unstack()
        f = C.lines(w.index, {str(c): w[c] for c in w}, time, outcome, markers=True)
        cut = d.loc[P == 1, time].min()
        C.ref_line(f, x=cut.isoformat() if hasattr(cut, "isoformat") else float(cut), label=tr(" intervenção", " intervention"))
        pre = d[P == 0]
        say = tr("Há poucos períodos antes da intervenção para testar se as tendências eram paralelas.", "Too few pre-intervention periods to test for parallel trends.")
        if pre[time].nunique() >= 3:
            tt = pd.Series(pd.factorize(pre[time], sort=True)[0].astype(float), pre.index)
            g0 = G[pre.index]
            z = sm.OLS(pre[outcome], sm.add_constant(pd.DataFrame({"g": g0, "t": tt, "gt": g0 * tt}))).fit(**(dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(pre[unit])[0]}) if unit else dict(cov_type="HC1")))
            pt = z.pvalues["gt"]
            say = tr(f"Antes da intervenção, as tendências {'não diferem' if pt > .05 else 'diferem'} significativamente ({pval(pt)}).", f"Before the intervention, trends {'do not differ' if pt > .05 else 'differ'} significantly ({pval(pt)}).")
            A.find(say) if pt > .05 else A.warn(tr("As tendências prévias não são paralelas: o efeito estimado não é credível sem outro método.", "Pre-trends are not parallel: the estimate is not credible without another method."))
        A.add_fig(tr("Evolução dos grupos", "Group evolution"), f, tr("Antes da intervenção as linhas devem ser paralelas; o efeito é o afastamento depois dela.", "Before the intervention lines should be parallel; the effect is the divergence afterwards."), say)
    A.warn(tr("**Pressuposto:** sem intervenção, os dois grupos teriam evoluído em paralelo.", "**Assumption:** without the intervention both groups would have evolved in parallel."))
    A.act(tr("Verifique se houve outros acontecimentos no mesmo período que só afetaram um dos grupos.", "Check for other events in the same period that affected only one group."))
    return A
