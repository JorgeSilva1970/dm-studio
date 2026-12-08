"""Padrões em transações, clientes, avaliações e redes: associação, sequências, RFM, recomendação e análise de redes."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from core import charts as C
from core.data import distinct
from core.i18n import tr
from core.result import Analysis, DataError, join, num, pct


# ============================================================================= conjuntos frequentes
def apriori(tx: list[frozenset], minsup: float, maxlen=4) -> dict:
    """Apriori com conjuntos de transações em bits (equivalente a Eclat na contagem)."""
    n, mc = len(tx), max(1, int(np.ceil(minsup * len(tx) - 1e-9)))
    bits = defaultdict(int)
    for i, t in enumerate(tx):
        for it in t:
            bits[it] |= 1 << i
    L = {(i,): b for i, b in sorted(bits.items(), key=lambda x: str(x[0])) if b.bit_count() >= mc}
    out, k = {frozenset(i): b.bit_count() / n for i, b in L.items()}, 2
    while L and k <= maxlen:
        ks, new = list(L), {}
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                if ks[a][:-1] != ks[b][:-1]:
                    break
                c = ks[a] + (ks[b][-1],)
                if k > 2 and any(frozenset(s) not in out for s in combinations(c, k - 1)):
                    continue
                v = L[ks[a]] & L[ks[b]]
                if v.bit_count() >= mc:
                    new[c] = v
        out.update({frozenset(i): b.bit_count() / n for i, b in new.items()})
        if len(out) > 60000:
            raise DataError(tr("Demasiados conjuntos frequentes: aumente o suporte mínimo.", "Too many frequent itemsets: raise the minimum support."))
        L, k = new, k + 1
    return out


def fpgrowth(tx: list[frozenset], minsup: float, maxlen=4) -> dict:
    """FP-Growth: árvore de prefixos e bases condicionais, sem gerar candidatos."""
    n, mc = len(tx), max(1, int(np.ceil(minsup * len(tx) - 1e-9)))
    out = {}

    def mine(pats, suffix):
        cnt = Counter()
        for p, c in pats:
            for i in p:
                cnt[i] += c
        fr = {i: c for i, c in cnt.items() if c >= mc}
        if not fr:
            return
        order = sorted(fr, key=lambda i: (-fr[i], str(i)))
        rank = {i: r for r, i in enumerate(order)}
        nodes, children, heads = [(None, -1, 0)], [{}], defaultdict(list)
        cn = [0]
        for p, c in pats:
            cur = 0
            for i in sorted((i for i in p if i in fr), key=rank.get):
                if i not in children[cur]:
                    children[cur][i] = len(nodes)
                    heads[i].append(len(nodes))
                    nodes.append((i, cur, 0))
                    children.append({})
                    cn.append(0)
                cur = children[cur][i]
                cn[cur] += c
        for i in reversed(order):
            s = suffix | {i}
            out[frozenset(s)] = fr[i] / n
            if len(out) > 60000:
                raise DataError(tr("Demasiados conjuntos frequentes: aumente o suporte mínimo.", "Too many frequent itemsets: raise the minimum support."))
            if len(s) < maxlen:
                base = []
                for h in heads[i]:
                    path, p = [], nodes[h][1]
                    while p > 0:
                        path.append(nodes[p][0])
                        p = nodes[p][1]
                    if path:
                        base.append((path, cn[h]))
                if base:
                    mine(base, s)
    mine([(list(t), c) for t, c in Counter(tx).items()], frozenset())
    return out


def rules(fs: dict, minconf=.3, minlift=1.0) -> pd.DataFrame:
    R = []
    for s, sup in fs.items():
        if len(s) < 2:
            continue
        for k in range(1, len(s)):
            for a in combinations(sorted(s, key=str), k):
                a = frozenset(a)
                c = s - a
                if len(c) > 2:
                    continue
                sa, sc = fs[a], fs[c]
                conf = sup / sa
                lift = conf / sc
                if conf >= minconf and lift >= minlift:
                    lev = sup - sa * sc
                    R.append((join(sorted(map(str, a)), "+"), join(sorted(map(str, c)), "+"), sup, conf, lift, lev, (1 - sc) / (1 - conf) if conf < 1 else np.inf, lev / max(sup * (1 - sa), sa * (sc - sup)) if max(sup * (1 - sa), sa * (sc - sup)) > 0 else 0, a, c))
    return pd.DataFrame(R, columns=["a", "c", "sup", "conf", "lift", "lev", "conv", "zhang", "fa", "fc"]).sort_values(["lift", "conf"], ascending=False, ignore_index=True)


def to_transactions(df, tid=None, item=None, basket=None, sep=","):
    if basket:
        return [frozenset(i.strip() for i in str(v).split(sep) if i.strip()) for v in df[basket].dropna()]
    d = df[[tid, item]].dropna()
    return [frozenset(g) for g in d.assign(**{item: d[item].astype(str)}).groupby(tid)[item].agg(list)]


def association(df, tid=None, item=None, basket=None, sep=",", algo="fpgrowth", minsup=.02, minconf=.3, minlift=1.1, maxlen=3, dataset="") -> Analysis:
    if not basket and not (tid and item):
        raise DataError(tr("Indique a coluna da transação e a do item.", "Choose the transaction and item columns."))
    distinct(tid, item)
    tx = [t for t in to_transactions(df, tid, item, basket, sep) if t]
    if len(tx) < 20:
        raise DataError(tr(f"São precisas pelo menos 20 transações; há {len(tx)}.", f"At least 20 transactions are needed; there are {len(tx)}."))
    if np.mean([len(t) for t in tx]) < 1.05:
        raise DataError(tr("Quase todas as transações têm um só item: não há combinações a descobrir. Verifique a coluna da transação.", "Almost every transaction has one item: nothing to combine. Check the transaction column."))
    fs = (fpgrowth if algo == "fpgrowth" else apriori)(tx, minsup, maxlen)
    R = rules(fs, minconf, minlift)
    it = sorted(((next(iter(s)), v) for s, v in fs.items() if len(s) == 1), key=lambda x: -x[1])
    A = Analysis("associacao", tr("Regras de associação", "Association rules"), dataset, {"tid": tid, "item": item, "basket": basket, "algo": algo, "minsup": minsup, "minconf": minconf, "minlift": minlift, "maxlen": maxlen}, models=[algo])
    A.kpi(tr("Transações", "Transactions"), num(len(tx)))
    A.kpi(tr("Itens distintos", "Distinct items"), num(len({i for t in tx for i in t})))
    A.kpi(tr("Conjuntos frequentes", "Frequent itemsets"), num(len(fs)), tr(f"Presentes em pelo menos {pct(minsup)} das transações.", f"Present in at least {pct(minsup)} of transactions."))
    A.kpi(tr("Regras", "Rules"), num(len(R)), f"{tr('confiança', 'confidence')} ≥ {pct(minconf, 0)}; lift ≥ {num(minlift, 1)}")
    A.add_fig(tr("Itens mais frequentes", "Most frequent items"), C.bars([i for i, _ in it[:15]], [100 * v for _, v in it[:15]], x=tr("% das transações", "% of transactions"), text=[pct(v, 0) for _, v in it[:15]]), tr("Suporte de cada item: em que percentagem das transações aparece.", "Support of each item: share of transactions containing it."), tr(f"«{it[0][0]}» aparece em {pct(it[0][1], 0)} das transações." if it else "", f"“{it[0][0]}” appears in {pct(it[0][1], 0)} of transactions." if it else ""))
    if R.empty:
        A.find(tr("Nenhuma regra cumpre os limites. Baixe o suporte, a confiança ou o lift.", "No rule meets the thresholds. Lower support, confidence or lift."))
        A.extra = {"table": R}
        return A
    # significância de cada regra (Fisher unilateral, Holm)
    from scipy.stats import hypergeom
    from .statistics_ import holm
    n = len(tx)
    p = [hypergeom.sf(round(r.sup * n) - 1, n, round(fs[r.fa] * n), round(fs[r.fc] * n)) for r in R.itertuples()]
    R["p"] = holm(p)
    T = pd.DataFrame({tr("Se compra…", "If buys…"): R.a, tr("…também compra", "…also buys"): R.c, tr("Suporte", "Support"): R["sup"].map(pct), tr("Confiança", "Confidence"): R.conf.map(lambda v: pct(v, 0)), "Lift": R.lift.round(2), "Leverage": R.lev.round(4), tr("Convicção", "Conviction"): R.conv.replace(np.inf, np.nan).round(2), "Zhang": R.zhang.round(2), tr("p ajustado", "Adjusted p"): R.p.round(4)})
    A.add_tab(tr("Regras encontradas", "Rules found"), T.head(100), tr("Suporte: % de transações com os itens todos. Confiança: % das que têm o primeiro que também têm o segundo. Lift: quantas vezes mais do que se fossem independentes (1 = acaso). Convicção: quanto mais alta, mais a regra raramente falha. Zhang: −1 a 1.",
                                                                                  "Support: % of transactions with all items. Confidence: % of those with the first that also have the second. Lift: times more than under independence (1 = chance). Conviction: higher means the rule rarely fails. Zhang: −1 to 1."))
    f = C.scatter(100 * R["sup"], 100 * R.conf, text=[f"{r.a} → {r.c} · lift {r.lift:.2f}" for r in R.itertuples()], groups=np.where(R.lift >= R.lift.quantile(.67), tr("Lift alto", "High lift"), np.where(R.lift >= R.lift.quantile(.33), tr("Lift médio", "Medium lift"), tr("Lift baixo", "Low lift"))), order=[g for g in (tr("Lift alto", "High lift"), tr("Lift médio", "Medium lift"), tr("Lift baixo", "Low lift"))], xl=tr("Suporte (%)", "Support (%)"), yl=tr("Confiança (%)", "Confidence (%)"), size=10)
    A.add_fig(tr("Mapa das regras", "Rule map"), f, tr("Cada ponto é uma regra. No canto superior direito estão as frequentes e fiáveis; o lift alto indica as mais surpreendentes.", "Each dot is a rule. Top-right are frequent and reliable; high lift marks the most surprising."), tr(f"Lift entre {num(R.lift.min(), 2)} e {num(R.lift.max(), 2)}.", f"Lift from {num(R.lift.min(), 2)} to {num(R.lift.max(), 2)}."))
    S = R[(R.fa.map(len) == 1) & (R.fc.map(len) == 1)].head(40)
    if len(S) > 1:
        import networkx as nx
        G = nx.Graph()
        for r in S.itertuples():
            G.add_edge(r.a, r.c, weight=max(r.lift, G.get_edge_data(r.a, r.c, {"weight": 0})["weight"]))
        pos = nx.spring_layout(G, seed=3, k=1.6 / np.sqrt(len(G)), weight=None)
        sp = {str(next(iter(s))): v for s, v in fs.items() if len(s) == 1}
        hub = max(G.degree, key=lambda x: x[1])
        A.add_fig(tr("Rede de produtos associados", "Network of associated items"), C.network(pos, [(u, v, d["weight"]) for u, v, d in G.edges(data=True)], {k: 12 + 50 * np.sqrt(sp.get(k, 0)) / 1.5 for k in G}, height=460), tr("Uma linha liga itens que se compram juntos mais do que o acaso; linha mais grossa = lift maior; círculo maior = item mais frequente.", "A line joins items bought together more than by chance; thicker = higher lift; larger circle = more frequent item."), tr(f"«{hub[0]}» é o item com mais ligações ({hub[1]}).", f"“{hub[0]}” has the most links ({hub[1]})."))
    one = R[(R.fa.map(len) == 1) & (R.fc.map(len) == 1)]
    for r in (one if len(one) else R).drop_duplicates(subset="sup").head(5).itertuples():
        A.find(tr(f"Quem compra **{r.a}** também compra **{r.c}** em {pct(r.conf, 0)} das vezes, {num(r.lift, 1)} vezes mais do que o normal (em {pct(r.sup)} das transações).", f"Those buying **{r.a}** also buy **{r.c}** {pct(r.conf, 0)} of the time, {num(r.lift, 1)} times more than usual (in {pct(r.sup)} of transactions)."))
    ns = int((R.p > .05).sum())
    if ns:
        A.warn(tr(f"{ns} de {len(R)} regras não são estatisticamente significativas após correção de Holm: podem ser coincidência.", f"{ns} of {len(R)} rules are not statistically significant after Holm correction: they may be coincidence."))
    A.warn(tr("As regras mostram coocorrência, não causa: promover um produto pode não aumentar a venda do outro.", "Rules show co-occurrence, not causation: promoting one product may not lift the other."))
    A.act(tr("Teste as regras de maior lift em colocação conjunta, pacotes ou recomendações, e meça com um teste A/B.", "Test the highest-lift rules in placement, bundles or recommendations, and measure with an A/B test."))
    A.extra = {"table": T}
    return A


# ============================================================================= sequências
def prefixspan(seqs, stamp, minsup, maxlen=3):
    """PrefixSpan com projeção por posição; stamp dá o instante de cada item (o seguinte tem de ser estritamente posterior)."""
    n, mc, out = len(seqs), max(1, int(np.ceil(minsup * len(seqs) - 1e-9))), {}

    def grow(prefix, proj):
        cnt = defaultdict(list)
        for s, st, last in proj:
            seen = set()
            for j in range(st, len(seqs[s])):
                if last is not None and stamp[s][j] <= last:
                    continue
                i = seqs[s][j]
                if i not in seen:
                    seen.add(i)
                    cnt[i].append((s, j + 1, stamp[s][j]))
        for i, pr in cnt.items():
            if len(pr) >= mc:
                q = prefix + (i,)
                out[q] = len(pr) / n
                if len(out) > 30000:
                    raise DataError(tr("Demasiadas sequências: aumente o suporte mínimo.", "Too many sequences: raise the minimum support."))
                if len(q) < maxlen:
                    grow(q, pr)
    grow((), [(i, 0, None) for i in range(n)])
    return out


def sequences(df, cust, time, item, minsup=.1, maxlen=3, dataset="") -> Analysis:
    distinct(cust, time, item)
    d = df[[cust, time, item]].dropna().sort_values([cust, time], kind="stable")
    seqs = [[str(i) for i in g] for g in d.groupby(cust)[item].agg(list)]
    if len(seqs) < 10:
        raise DataError(tr("São precisas pelo menos 10 sequências (clientes).", "At least 10 sequences (customers) are needed."))
    # itens comprados no mesmo instante não têm ordem entre si: exige-se tempo estritamente posterior
    stamp = list(d.groupby(cust)[time].agg(list))
    out = prefixspan(seqs, stamp, minsup, maxlen)
    P = pd.DataFrame([(k, v) for k, v in out.items() if len(k) > 1], columns=["s", "sup"])
    A = Analysis("associacao", tr("Padrões sequenciais", "Sequential patterns"), dataset, {"cust": cust, "time": time, "item": item, "minsup": minsup, "maxlen": maxlen}, models=["prefixspan"])
    A.kpi(tr("Sequências", "Sequences"), num(len(seqs)))
    A.kpi(tr("Padrões com ordem", "Ordered patterns"), num(len(P)))
    if P.empty:
        A.find(tr("Nenhum padrão cumpre o suporte mínimo; baixe-o.", "No pattern meets the minimum support; lower it."))
        return A
    P["conf"] = [r["sup"] / out[r["s"][:-1]] for _, r in P.iterrows()]
    P["base"] = [out[(r["s"][-1],)] for _, r in P.iterrows()]
    P["lift"] = P.conf / P.base
    P["t"] = P.s.map(" → ".join)
    P = P.sort_values(["lift", "sup"], ascending=False, ignore_index=True)
    top = P.sort_values("sup", ascending=False).head(15)
    A.add_fig(tr("Sequências mais frequentes", "Most frequent sequences"), C.bars(top.t, 100 * top["sup"], x=tr("% dos clientes", "% of customers"), text=[pct(v, 0) for v in top["sup"]]), tr("Percentagem de clientes que fez as compras por esta ordem, em momentos diferentes (podendo haver outras pelo meio).", "Share of customers who bought in this order, at different times (others may occur in between)."), tr(f"A mais comum é **{top.t.iloc[0]}** ({pct(top['sup'].iloc[0], 0)} dos clientes).", f"The most common is **{top.t.iloc[0]}** ({pct(top['sup'].iloc[0], 0)} of customers)."))
    A.add_tab(tr("Padrões", "Patterns"), pd.DataFrame({tr("Sequência", "Sequence"): P.t, tr("Suporte", "Support"): P["sup"].map(pct), tr("Confiança do último passo", "Confidence of last step"): P.conf.map(lambda v: pct(v, 0)), "Lift": P.lift.round(2)}).head(150), tr("Confiança: dos clientes que fizeram os passos anteriores, quantos fizeram o último. Lift > 1: mais do que na população.", "Confidence: of those who did the previous steps, how many did the last. Lift > 1: more than in the population."))
    b = P.iloc[0]
    A.find(tr(f"Depois de **{' → '.join(b.s[:-1])}**, {pct(b.conf, 0)} dos clientes compram **{b.s[-1]}** mais tarde (lift {num(b.lift, 2)}).", f"After **{' → '.join(b.s[:-1])}**, {pct(b.conf, 0)} of customers later buy **{b.s[-1]}** (lift {num(b.lift, 2)})."))
    if P.lift.max() < 1.15:
        A.warn(tr("Todos os lifts estão perto de 1: a ordem das compras traz pouca informação além da popularidade dos itens.", "All lifts are near 1: purchase order adds little beyond item popularity."))
    A.act(tr("Use as sequências de maior lift para programar a próxima oferta no momento certo.", "Use high-lift sequences to time the next offer."))
    return A


# ============================================================================= RFM, coortes, ABC
def rfm(df, cust, date, value, order=None, dataset="") -> Analysis:
    distinct(cust, date, value)
    if not pd.api.types.is_numeric_dtype(df[value]):
        raise DataError(tr(f"{value} deve ser numérica.", f"{value} must be numeric."))
    d = df[[c for c in dict.fromkeys([cust, date, value, order]) if c]].dropna().copy()
    if not pd.api.types.is_datetime64_any_dtype(d[date]):
        raise DataError(tr(f"{date} deve ser uma data.", f"{date} must be a date."))
    if d[cust].nunique() < 20:
        raise DataError(tr("São precisos pelo menos 20 clientes.", "At least 20 customers are needed."))
    ref = d[date].max() + pd.Timedelta(days=1)
    g = d.groupby(cust)
    R = pd.DataFrame({"R": (ref - g[date].max()).dt.days, "F": g[order].nunique() if order else g[date].nunique(), "M": g[value].sum()})
    for c, rev in (("R", True), ("F", False), ("M", False)):
        q = pd.qcut(R[c].rank(method="first"), 5, labels=False) + 1
        R[c + "s"] = (6 - q) if rev else q
    S = [("Campeões", "Champions"), ("Fiéis", "Loyal"), ("Potenciais", "Potential"), ("Recentes", "New"), ("Em risco", "At risk"), ("Não perder", "Can't lose"), ("Adormecidos", "Hibernating"), ("Atenção", "Need attention")]

    def seg(r, f):
        if r >= 4 and f >= 4:
            return 0
        if r <= 2 and f == 5:
            return 5
        if r <= 2 and f >= 3:
            return 4
        if r <= 2:
            return 6
        if f >= 4:
            return 1
        if r >= 4 and f == 1:
            return 3
        if r >= 4:
            return 2
        return 7
    R["seg"] = [tr(*S[seg(r, f)]) for r, f in zip(R.Rs, R.Fs)]
    tot = R.M.sum()
    T = R.groupby("seg").agg(n=("M", "size"), rec=("R", "median"), freq=("F", "median"), val=("M", "sum"), med=("M", "mean")).sort_values("val", ascending=False)
    A = Analysis("rfm", tr("Valor do cliente: RFM, coortes e ABC", "Customer value: RFM, cohorts and ABC"), dataset, {"cust": cust, "date": date, "value": value, "order": order}, models=["rfm", "coorte", "abc"])
    A.kpi(tr("Clientes", "Customers"), num(len(R)))
    A.kpi(tr("Valor total", "Total value"), num(tot, 0))
    A.kpi(tr("Valor médio por cliente", "Mean value per customer"), num(tot / len(R), 2))
    s = R.M.sort_values(ascending=False)
    cum = s.cumsum() / tot
    p20 = float(cum.iloc[max(0, int(np.ceil(.2 * len(s))) - 1)])
    A.kpi(tr("Peso dos 20% melhores", "Share of top 20%"), pct(p20, 0), tr("Percentagem do valor gerada pelos 20% de clientes com maior valor.", "Share of value from the top 20% of customers."))
    A.add_fig(tr("Clientes e valor por segmento RFM", "Customers and value by RFM segment"), C.grouped_bars(T.index, {tr("% dos clientes", "% of customers"): 100 * T.n / len(R), tr("% do valor", "% of value"): 100 * T.val / tot}, y="%"), tr("Recência (há quanto tempo comprou), Frequência (quantas vezes) e Valor, em quintis. Segmentos com % do valor acima da % de clientes são os mais rentáveis.", "Recency, Frequency and Monetary value in quintiles. Segments whose value share exceeds their customer share are most profitable."),
              tr(f"**{T.index[0]}** são {pct(T.n.iloc[0] / len(R), 0)} dos clientes e {pct(T.val.iloc[0] / tot, 0)} do valor.", f"**{T.index[0]}** are {pct(T.n.iloc[0] / len(R), 0)} of customers and {pct(T.val.iloc[0] / tot, 0)} of value."))
    A.add_tab(tr("Segmentos RFM", "RFM segments"), T.reset_index().rename(columns={"seg": tr("Segmento", "Segment"), "n": tr("Clientes", "Customers"), "rec": tr("Recência mediana (dias)", "Median recency (days)"), "freq": tr("Frequência mediana", "Median frequency"), "val": tr("Valor total", "Total value"), "med": tr("Valor médio", "Mean value")}).round(1))
    rk = [tr(*S[4]), tr(*S[5])]
    r_ = R[R.seg.isin(rk)]
    A.find(tr(f"Os 20% de clientes com maior valor geram **{pct(p20, 0)}** do total.", f"The top 20% of customers generate **{pct(p20, 0)}** of the total."))
    if len(r_):
        A.find(tr(f"**{len(r_)} clientes** compravam com frequência e deixaram de o fazer («{rk[0]}» e «{rk[1]}»): representam {pct(r_.M.sum() / tot, 0)} do valor histórico.", f"**{len(r_)} customers** used to buy often and stopped (“{rk[0]}” and “{rk[1]}”): {pct(r_.M.sum() / tot, 0)} of historical value."))
        A.act(tr("Campanha de recuperação dirigida aos clientes em risco, começando pelos de maior valor.", "Win-back campaign for at-risk customers, starting with the highest value."))
    x = np.arange(1, len(s) + 1) / len(s)
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_scatter(x=C.L(np.r_[0, 100 * x]), y=C.L(np.r_[0, 100 * cum.to_numpy()]), mode="lines", line=dict(color=C.PAL[0], width=2), name=tr("Clientes", "Customers"))
    C.diagonal(f, 0, 100, tr("Igualdade total", "Perfect equality"))
    C.style(f, tr("% de clientes (do maior para o menor valor)", "% of customers (highest value first)"), tr("% acumulada do valor", "Cumulative % of value"), 380)
    abc = np.where(cum <= .8, "A", np.where(cum <= .95, "B", "C"))
    A.add_fig(tr("Curva de Pareto (análise ABC)", "Pareto curve (ABC analysis)"), f, tr("Classe A: clientes que somam 80% do valor; B: até 95%; C: os restantes.", "Class A: customers adding up to 80% of value; B: up to 95%; C: the rest."), tr(f"Classe A: {(abc == 'A').sum()} clientes ({pct((abc == 'A').mean(), 0)}); B: {(abc == 'B').sum()}; C: {(abc == 'C').sum()}.", f"Class A: {(abc == 'A').sum()} customers ({pct((abc == 'A').mean(), 0)}); B: {(abc == 'B').sum()}; C: {(abc == 'C').sum()}."))
    m = d[date].dt.to_period("M")
    f0 = d.assign(m=m).groupby(cust)["m"].min()
    co = pd.DataFrame({"c": d[cust].map(f0), "k": (m.astype("int64") - d[cust].map(f0).astype("int64")).to_numpy(), "u": d[cust]}).drop_duplicates()
    H = co.groupby(["c", "k"]).u.nunique().unstack().sort_index()
    if len(H) >= 3 and H.shape[1] >= 3:
        H = H.iloc[-12:, :13]
        # células ainda não observadas ficam vazias; meses observados sem compras contam como zero
        last = m.max()
        obs = np.array([[(last - c).n >= k for k in H.columns] for c in H.index])
        Q = 100 * H.fillna(0).div(H[0], axis=0).where(obs)
        r1 = float(np.average(Q[1].dropna(), weights=H.loc[Q[1].dropna().index, 0]))
        A.add_fig(tr("Retenção por coorte (%)", "Cohort retention (%)"), C.heat(Q, [f"+{k}" for k in H.columns], [f"{c} (n={int(H.loc[c, 0])})" for c in H.index], fmt=0, xl=tr("Meses após a primeira compra", "Months after first purchase"), zmin=0, zmax=100, annotate=True), tr("Cada linha é o grupo de clientes que comprou pela primeira vez nesse mês; as colunas mostram que percentagem voltou a comprar.", "Each row is the group that first bought that month; columns show what share bought again."), tr(f"Em média, {pct(r1 / 100, 0)} dos clientes compram no mês seguinte à primeira compra.", f"On average, {pct(r1 / 100, 0)} of customers buy in the month after their first purchase."))
    A.warn(tr("Os quintis são relativos a esta base: um «campeão» aqui não é necessariamente um bom cliente noutra empresa ou noutro período.", "Quintiles are relative to this dataset."))
    if len(H):
        A.warn(tr("Na primeira coorte podem estar clientes antigos cuja primeira compra é anterior aos dados.", "The first cohort may include older customers whose first purchase predates the data."))
    A.act(tr(f"Trate «{tr(*S[0])}» com benefícios de fidelização, não com descontos; use descontos para ativar «{tr(*S[3])}».", "Reward champions with loyalty perks, not discounts; use discounts to activate new customers."))
    out = R.assign(ABC=pd.Series(abc, s.index)).reset_index().rename(columns={"R": tr("recencia_dias", "recency_days"), "F": tr("frequencia", "frequency"), "M": tr("valor", "value"), "Rs": "R_1a5", "Fs": "F_1a5", "Ms": "M_1a5", "seg": tr("segmento", "segment")})
    A.extra = {"table": out}
    return A


# ============================================================================= recomendação
REC = {"pop": ("Popularidade (referência)", "Popularity (baseline)"), "user": ("Colaborativa por utilizadores", "User-based collaborative"), "item": ("Colaborativa por itens", "Item-based collaborative"), "mf": ("Fatorização de matrizes (ALS)", "Matrix factorisation (ALS)")}


def _fit_rec(Y, algo, k=20, factors=4, lam=3.0):
    """Y: utilizadores × itens com NaN. Devolve matriz de previsões."""
    O = ~np.isnan(Y)
    mu = np.nanmean(Y)
    bi = np.where(O.sum(0) > 0, np.nansum(np.where(O, Y - mu, 0), 0) / (O.sum(0) + 5), 0)
    bu = np.nansum(np.where(O, Y - mu - bi, 0), 1) / (O.sum(1) + 5)
    if algo == "pop":
        return np.tile(mu + bi, (len(Y), 1)) + bu[:, None]
    Rz = np.where(O, Y - mu - bi - bu[:, None], 0)
    base = mu + bi + bu[:, None]
    if algo == "mf":
        r = np.random.default_rng(0)
        U, V = r.normal(0, .1, (len(Y), factors)), r.normal(0, .1, (Y.shape[1], factors))
        I = lam * np.eye(factors)
        for _ in range(25):
            for u in range(len(Y)):
                v = V[O[u]]
                U[u] = np.linalg.solve(v.T @ v + I, v.T @ Rz[u, O[u]])
            for i in range(Y.shape[1]):
                w = U[O[:, i]]
                V[i] = np.linalg.solve(w.T @ w + I, w.T @ Rz[O[:, i], i])
        return base + U @ V.T
    Z = Rz if algo == "user" else Rz.T
    Oz = (O if algo == "user" else O.T).astype(float)
    nn = np.sqrt((Z ** 2) @ Oz.T)
    S = (Z @ Z.T) / np.maximum(nn * nn.T, 1e-9)
    co = Oz @ Oz.T
    S *= co / (co + 5)                        # encolhe semelhanças baseadas em poucas avaliações comuns
    np.fill_diagonal(S, 0)
    S = np.where(S >= -np.sort(-S, 1)[:, [min(k, S.shape[1]) - 1]], S, 0).clip(0)
    P = (S @ Z) / np.maximum(S @ Oz, 1e-9)
    P = np.where(S @ Oz > 1e-6, P, 0)
    return base + (P if algo == "user" else P.T)


def recommend(df, user, item, rating=None, algo=None, target_user=None, k_top=5, dataset="") -> Analysis:
    distinct(user, item, rating)
    d = df[[c for c in (user, item, rating) if c]].dropna()
    if not rating:
        raise DataError(tr("Indique a coluna da avaliação (ou o valor/quantidade comprada).", "Choose the rating column (or purchased value/quantity)."))
    if not pd.api.types.is_numeric_dtype(d[rating]):
        raise DataError(tr("A avaliação deve ser numérica.", "The rating must be numeric."))
    W = d.groupby([d[user].astype(str), d[item].astype(str)])[rating].mean().unstack()
    W = W.loc[W.notna().sum(axis=1).sort_values(ascending=False).index[:1500], W.notna().sum().sort_values(ascending=False).index[:400]].sort_index()
    if W.shape[0] < 10 or W.shape[1] < 4:
        raise DataError(tr("São precisos pelo menos 10 utilizadores e 4 itens.", "At least 10 users and 4 items are needed."))
    Y = W.to_numpy(float)
    ob = np.argwhere(~np.isnan(Y))
    r = np.random.default_rng(0)
    te = []
    for u in range(len(Y)):                     # até 20% das avaliações de cada utilizador com 4 ou mais
        j = np.where(~np.isnan(Y[u]))[0]
        if len(j) >= 4:
            te += [(u, i) for i in r.choice(j, max(1, len(j) // 5), replace=False)]
    if len(te) < 20:
        raise DataError(tr("Poucas avaliações por utilizador para validar.", "Too few ratings per user to validate."))
    te = np.array(te)
    Yt = Y.copy()
    Yt[te[:, 0], te[:, 1]] = np.nan
    real = Y[te[:, 0], te[:, 1]]
    lo, hi = np.nanmin(Y), np.nanmax(Y)
    like = np.nanquantile(Y, .6)
    rows, best = [], None
    for a in REC:
        P = _fit_rec(Yt, a).clip(lo, hi)
        e = P[te[:, 0], te[:, 1]] - real
        # ordenação: num par de avaliações ocultas do mesmo utilizador ou contra itens já avaliados, acerta a preferência?
        ok = tot = 0
        for u, i in te:
            j = np.where(~np.isnan(Y[u]) & (Y[u] != Y[u, i]))[0]
            j = [q for q in j if np.isnan(Yt[u, q]) and q != i]
            for q in j:
                tot += 1
                ok += (P[u, i] > P[u, q]) == (Y[u, i] > Y[u, q])
        rows.append((a, float(np.sqrt((e ** 2).mean())), float(np.abs(e).mean()), ok / tot if tot else np.nan))
    R = pd.DataFrame(rows, columns=["a", "rmse", "mae", "ord"]).sort_values("rmse", ignore_index=True)
    algo = algo or R.a[0]
    bl = R[R.a == "pop"].iloc[0]
    ch = R[R.a == algo].iloc[0]
    A = Analysis("recomendacao", tr("Sistema de recomendação", "Recommender system"), dataset, {"user": user, "item": item, "rating": rating, "algo": algo, "target_user": target_user}, models=list(REC))
    A.kpi(tr("Utilizadores × itens", "Users × items"), f"{num(W.shape[0])} × {num(W.shape[1])}")
    A.kpi(tr("Densidade", "Density"), pct(len(ob) / Y.size), tr("Percentagem de combinações avaliadas.", "Share of rated combinations."))
    A.kpi(tr("Método usado", "Method used"), tr(*REC[algo]))
    A.kpi("RMSE", num(ch.rmse), tr(f"Referência: {num(bl.rmse)}.", f"Baseline: {num(bl.rmse)}."))
    A.add_fig(tr("Erro em avaliações ocultas", "Error on hidden ratings"), C.bars([tr(*REC[a]) for a in R.a], R.rmse, x=tr("RMSE (menor é melhor)", "RMSE (lower is better)"), highlight=[i for i, a in enumerate(R.a) if a == algo], text=[num(v) for v in R.rmse]), tr("Escondem-se algumas avaliações de cada utilizador e mede-se o erro ao prevê-las.", "Some ratings per user are hidden and the prediction error measured."), tr(f"{tr(*REC[R.a[0]])} é o melhor.", f"{tr(*REC[R.a[0]])} is best."))
    A.add_tab(tr("Validação", "Validation"), pd.DataFrame({tr("Método", "Method"): [tr(*REC[a]) for a in R.a], "RMSE": R.rmse.round(3), "MAE": R.mae.round(3), tr("Pares bem ordenados", "Pairs ranked correctly"): R["ord"].map(lambda v: pct(v, 0))}), tr("Pares bem ordenados: entre dois itens ocultos do mesmo utilizador, quantas vezes o método acerta no preferido (50% = acaso).", "Pairs ranked correctly: between two hidden items of a user, how often the method picks the preferred one (50% = chance)."))
    g = 1 - ch.rmse / bl.rmse
    A.find(tr(f"**{tr(*REC[algo])}** reduz o erro em {pct(g)} face a recomendar apenas pela popularidade." if g > .02 else "A personalização não melhora de forma relevante face à popularidade: os gostos não variam o suficiente ou há poucos dados.", f"**{tr(*REC[algo])}** cuts error by {pct(g)} versus popularity alone." if g > .02 else "Personalisation does not improve meaningfully over popularity."))
    P = pd.DataFrame(_fit_rec(Y, algo).clip(lo, hi), W.index, W.columns)
    target_user = str(target_user) if target_user is not None and str(target_user) in P.index else P.index[0]
    q = P.loc[target_user].where(W.loc[target_user].isna()).dropna().sort_values(ascending=False)[:k_top]
    h = W.loc[target_user].dropna().sort_values(ascending=False)[:5]
    if len(q):
        A.add_fig(tr(f"Recomendações para {target_user}", f"Recommendations for {target_user}"), C.bars(q.index, q, x=tr("Avaliação prevista", "Predicted rating"), text=[num(v, 2) for v in q]), tr("Itens que o utilizador ainda não avaliou, por ordem da avaliação prevista.", "Items not yet rated, by predicted rating."), tr(f"Gostou de {join([f'{i} ({num(v, 1)})' for i, v in h.items()][:3])}; sugere-se **{q.index[0]}**.", f"Liked {join([f'{i} ({num(v, 1)})' for i, v in h.items()][:3])}; suggest **{q.index[0]}**."))
        A.find(tr(f"Para **{target_user}**, as melhores sugestões são {join(list(q.index[:3]))}.", f"For **{target_user}**, the best suggestions are {join(list(q.index[:3]))}."))
    # semelhança entre itens
    Z = W.sub(W.mean(axis=1), axis=0).corr(min_periods=8)
    tp = list(W.notna().sum().sort_values(ascending=False).index[:18])
    from scipy.cluster.hierarchy import leaves_list, linkage
    zz = Z.loc[tp, tp].fillna(0)
    o = [tp[i] for i in leaves_list(linkage(zz, "average"))]
    sim = zz.where(~np.eye(len(tp), dtype=bool)).stack().sort_values(ascending=False)
    A.add_fig(tr("Semelhança entre itens", "Item similarity"), C.heat(Z.loc[o, o], o, o, diverging=True, zmax=1, fmt=1), tr("Azul: quem gosta de um tende a gostar do outro. Itens semelhantes estão lado a lado.", "Blue: those who like one tend to like the other. Similar items sit together."), tr(f"O par mais semelhante é {sim.index[0][0]} e {sim.index[0][1]} ({num(sim.iloc[0], 2)}).", f"The most similar pair is {sim.index[0][0]} and {sim.index[0][1]} ({num(sim.iloc[0], 2)})."))
    rec = P.where(W.isna())
    A.extra = {"table": pd.DataFrame([(u, i + 1, it, round(v, 3)) for u, row in rec.iterrows() for i, (it, v) in enumerate(row.dropna().sort_values(ascending=False)[:k_top].items())], columns=[user, tr("ordem", "rank"), item, tr("avaliacao_prevista", "predicted_rating")]), "users": list(P.index)}
    A.warn(tr("Utilizadores e itens novos não têm histórico («arranque a frio»): para esses, recomende por popularidade ou por características.", "New users and items have no history (cold start): use popularity or content for them."), tr("As avaliações existentes não são uma amostra aleatória: as pessoas avaliam o que escolheram. Meça o impacto real com um teste A/B.", "Ratings are not a random sample: people rate what they chose. Measure true impact with an A/B test."))
    A.act(tr("Descarregue as recomendações para todos os utilizadores e integre-as na próxima campanha.", "Download recommendations for all users and use them in the next campaign."))
    return A


# ============================================================================= redes
def network(df, src, dst, weight=None, directed=False, dataset="", max_nodes=400) -> Analysis:
    import networkx as nx
    distinct(src, dst, weight)
    if weight and not pd.api.types.is_numeric_dtype(df[weight]):
        raise DataError(tr("O peso deve ser numérico.", "The weight must be numeric."))
    d = df[[c for c in dict.fromkeys([src, dst, weight]) if c]].dropna()
    d = d.assign(_a=d[src].astype(str), _b=d[dst].astype(str), _w=d[weight].astype(float) if weight else 1.0)
    d = d[(d._a != d._b) & (d._w > 0)]
    if not directed:
        sw = d._a > d._b
        d.loc[sw, ["_a", "_b"]] = d.loc[sw, ["_b", "_a"]].to_numpy()
    e = d.groupby(["_a", "_b"])._w.sum().reset_index()
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_weighted_edges_from(e.itertuples(index=False, name=None))
    if len(G) < 4:
        raise DataError(tr("A rede precisa de pelo menos 4 nós.", "The network needs at least 4 nodes."))
    cut = len(G) > max_nodes
    if cut:
        keep = [n for n, _ in sorted(G.degree(weight="weight"), key=lambda x: -x[1])[:max_nodes]]
        G = G.subgraph(keep).copy()
    U = G.to_undirected() if directed else G
    for *_, x in U.edges(data=True):
        x["dist"] = 1 / x["weight"]
    for *_, x in G.edges(data=True):
        x["dist"] = 1 / x["weight"]
    com = nx.community.louvain_communities(U, weight="weight", seed=0)
    com = sorted(com, key=len, reverse=True)
    mod = nx.community.modularity(U, com, weight="weight")
    cid = {n: i for i, c in enumerate(com) for n in c}
    cc = sorted(nx.connected_components(U), key=len, reverse=True)
    big = U.subgraph(cc[0])
    T = pd.DataFrame({"n": list(G)})
    dg, st = dict(G.degree()), dict(G.degree(weight="weight"))
    bt, cl, pr = nx.betweenness_centrality(G, weight="dist"), nx.closeness_centrality(G, distance="dist"), nx.pagerank(G, weight="weight")
    try:
        ev = nx.eigenvector_centrality_numpy(big, weight="weight") if len(big) > 2 else {}
    except Exception:
        ev = {}
    T["g"], T["s"], T["b"], T["c"], T["p"], T["e"], T["k"] = [T.n.map(x) for x in (dg, st, bt, cl, pr, {k: abs(v) for k, v in ev.items()}, {n: cid[n] + 1 for n in G})]
    T = T.sort_values("p", ascending=False, ignore_index=True)
    A = Analysis("redes", tr("Análise de redes", "Network analysis"), dataset, {"src": src, "dst": dst, "weight": weight, "directed": directed}, models=["pagerank", "centralidade", "louvain"])
    A.kpi(tr("Nós", "Nodes"), num(len(G)))
    A.kpi(tr("Ligações", "Links"), num(G.number_of_edges()))
    A.kpi(tr("Densidade", "Density"), pct(nx.density(G)), tr("Ligações existentes face às possíveis.", "Existing links over possible links."))
    A.kpi(tr("Comunidades", "Communities"), str(len(com)), tr(f"Modularidade = {num(mod, 2)}; > 0,3 indica comunidades nítidas.", f"Modularity = {num(mod, 2)}; > 0.3 means clear communities."))
    A.kpi(tr("Agrupamento", "Clustering"), num(nx.average_clustering(U), 2), tr("Probabilidade de dois vizinhos de um nó também estarem ligados.", "Probability that two neighbours of a node are also linked."))
    pos = nx.spring_layout(U, seed=2, k=2.2 / np.sqrt(len(U)), iterations=120, weight="weight" if not weight else None)
    mx = T.p.max()
    lab = set(T.n[:15 if len(G) > 60 else 60])
    A.add_fig(tr("Mapa da rede", "Network map"), C.network(pos, [(u, v, x["weight"]) for u, v, x in U.edges(data=True)], {r.n: 9 + 24 * r.p / mx for r in T.itertuples()}, {n: f"{tr('Comunidade', 'Community')} {cid[n] + 1}" for n in sorted(G, key=lambda x: cid[x])}, lab, 620), tr("Cada círculo é um nó; maior = mais influente (PageRank). A cor é a comunidade detetada pelo algoritmo de Louvain. A posição é aproximada: nós ligados ficam próximos.", "Each circle is a node; larger = more influential (PageRank). Colour is the Louvain community. Position is approximate: linked nodes sit close."),
              tr(f"Há {len(com)} comunidades " + ("nítidas" if mod > .3 else "pouco separadas") + f"; a maior tem {len(com[0])} nós.", f"There are {len(com)} " + ("clear" if mod > .3 else "weakly separated") + f" communities; the largest has {len(com[0])} nodes."))
    A.add_fig(tr("Nós mais influentes (PageRank)", "Most influential nodes (PageRank)"), C.bars(T.n[:15], 100 * T.p[:15], x="PageRank (%)"), tr("Um nó é influente se estiver ligado a outros nós influentes, e não apenas por ter muitas ligações.", "A node is influential if linked to other influential nodes, not just if it has many links."), tr(f"**{T.n[0]}** é o mais influente.", f"**{T.n[0]}** is the most influential."))
    B = T.sort_values("b", ascending=False).head(12)
    A.add_fig(tr("Pontes da rede (intermediação)", "Network bridges (betweenness)"), C.bars(B.n, B.b, x=tr("Intermediação", "Betweenness")), tr("Percentagem de caminhos mais curtos entre outros nós que passam por este. Valores altos: pontes entre grupos e pontos críticos.", "Share of shortest paths between others that pass through this node. High values: bridges and critical points."), tr(f"**{B.n.iloc[0]}** é a principal ponte.", f"**{B.n.iloc[0]}** is the main bridge."))
    A.add_tab(tr("Centralidade dos nós", "Node centrality"), T.rename(columns={"n": tr("Nó", "Node"), "g": tr("Grau", "Degree"), "s": tr("Força (peso)", "Strength (weight)"), "b": tr("Intermediação", "Betweenness"), "c": tr("Proximidade", "Closeness"), "p": "PageRank", "e": tr("Vetor próprio", "Eigenvector"), "k": tr("Comunidade", "Community")}).round(4))
    A.find(tr(f"**{T.n[0]}** é o nó mais influente e **{B.n.iloc[0]}** a ponte mais importante entre grupos.", f"**{T.n[0]}** is the most influential node and **{B.n.iloc[0]}** the key bridge between groups."))
    A.find(tr(f"Detetaram-se {len(com)} comunidades (modularidade {num(mod, 2)}). A maior reúne {', '.join(sorted(com[0], key=lambda n: -pr[n])[:5])}" + (f" e mais {len(com[0]) - 5}." if len(com[0]) > 5 else "."), f"{len(com)} communities were detected (modularity {num(mod, 2)}). The largest includes {', '.join(sorted(com[0], key=lambda n: -pr[n])[:5])}" + (f" and {len(com[0]) - 5} more." if len(com[0]) > 5 else ".")))
    ap = sorted(nx.articulation_points(U), key=lambda n: -bt[n])
    if ap:
        A.find(tr(f"Pontos únicos de falha (se saírem, parte da rede fica desligada): {join(ap[:5])}.", f"Removing {join(ap[:5])} would disconnect part of the network: single points of failure."))
        A.act(tr(f"Crie ligações alternativas em torno de {join(ap[:3])} para reduzir a dependência.", f"Create alternative links around {join(ap[:3])} to reduce dependence."))
    if len(cc) > 1:
        A.warn(tr(f"A rede tem {len(cc)} partes desligadas entre si; as distâncias só são comparáveis dentro de cada parte.", f"The network has {len(cc)} disconnected parts; distances are comparable only within a part."))
    if cut:
        A.warn(tr(f"Só se analisaram os {max_nodes} nós com mais ligações.", f"Only the {max_nodes} most connected nodes were analysed."))
    A.act(tr("Compare as comunidades detetadas com a estrutura formal (equipas, regiões): as diferenças mostram como o trabalho realmente flui.", "Compare detected communities with the formal structure: differences show how work really flows."))
    A.warn(tr("A centralidade descreve a posição nos dados observados, não o desempenho das pessoas.", "Centrality describes position in the observed data, not people's performance."))
    A.extra = {"table": A.blocks[-1].df}
    return A
