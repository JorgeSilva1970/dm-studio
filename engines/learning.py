"""Aprendizagem semissupervisionada e decisão sequencial (multi-armed bandits)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import charts as C
from core.data import default_features, make_X, need, preprocessor
from core.i18n import tr
from core.result import Analysis, DataError, join, num, pct


def semi(df, target, features=None, hide=.9, dataset="", max_rows=2500) -> Analysis:
    """Se o alvo tem valores em falta, rotula-os; mede sempre o ganho escondendo rótulos conhecidos."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
    d = df if len(df) <= max_rows else df.sample(max_rows, random_state=0)
    d = d.reset_index(drop=True)
    features = [c for c in (features or default_features(d, target)) if c != target]
    kn = d[target].notna().to_numpy()
    y, cl = pd.factorize(d[target].map(lambda v: v if pd.isna(v) else str(v)))
    if not 2 <= len(cl) <= 15:
        raise DataError(tr("O alvo deve ter entre 2 e 15 classes.", "The target must have 2 to 15 classes."))
    need(d[kn], 40)
    if np.bincount(y[kn]).min() < 6:
        raise DataError(tr("Cada classe precisa de pelo menos 6 casos rotulados; agrupe as raras na página Preparação.", "Each class needs at least 6 labelled cases."))
    X = make_X(d, features)
    M = np.asarray(preprocessor(X).fit_transform(X), float)
    nn = dict(kernel="knn", n_neighbors=min(10, len(d) // 4), max_iter=1000)
    mods = {"sup": (tr("Só com rotulados (logística)", "Labelled only (logistic)"), lambda: LogisticRegression(max_iter=1000)), "self": (tr("Autotreino (self-training)", "Self-training"), lambda: SelfTrainingClassifier(LogisticRegression(max_iter=1000), threshold=.85)),
            "prop": (tr("Propagação de rótulos", "Label propagation"), lambda: LabelPropagation(**nn)), "spread": (tr("Difusão de rótulos", "Label spreading"), lambda: LabelSpreading(alpha=.2, **nn))}
    ik = np.where(kn)[0]
    a, b = train_test_split(ik, test_size=.3, random_state=0, stratify=y[ik])
    fr = [f for f in (.02, .05, .1, .2, .4, 1 - hide) if f * len(a) >= 2 * len(cl)]
    R = []
    for f in sorted(set(round(x, 3) for x in fr)):
        for s in range(5):
            r = np.random.default_rng(s)
            lab = np.concatenate([r.choice(a[y[a] == c], max(2, int(round(f * (y[a] == c).sum()))), replace=False) if (y[a] == c).sum() >= 2 else a[y[a] == c] for c in range(len(cl))])
            z = np.full(len(y), -1)
            z[lab] = y[lab]
            tr_ = np.setdiff1d(np.arange(len(y)), b)
            for k, (_, mk) in mods.items():
                try:
                    m = mk().fit(M[lab], y[lab]) if k == "sup" else mk().fit(M[tr_], z[tr_])
                    R.append((f, k, f1_score(y[b], m.predict(M[b]), average="macro")))
                except Exception:
                    continue
    R = pd.DataFrame(R, columns=["f", "k", "s"])
    P = R.groupby(["f", "k"]).s.mean().unstack()
    A = Analysis("semi", tr("Aprendizagem semissupervisionada", "Semi-supervised learning") + f": {target}", dataset, {"target": target, "features": features}, models=["selftrain", "labelspread"])
    A.kpi(tr("Rotulados", "Labelled"), num(kn.sum()))
    A.kpi(tr("Por rotular", "Unlabelled"), num((~kn).sum()))
    A.add_fig(tr("Ganho com poucos rótulos", "Gain with few labels"), C.lines(100 * P.index, {mods[k][0]: P[k] for k in mods if k in P}, tr("% de casos rotulados usados", "% of labelled cases used"), tr("F1 macro (teste)", "Macro F1 (test)"), markers=True), tr("Escondem-se rótulos conhecidos e compara-se o uso apenas dos rotulados com métodos que também aproveitam os casos por rotular. Média de 5 repetições.", "Known labels are hidden; using labelled cases only is compared with methods that also exploit unlabelled ones. Mean of 5 runs."), "")
    f0 = P.index[0]
    g = P.loc[f0].drop("sup").max() - P.loc[f0, "sup"]
    best = P.drop(columns="sup").mean().idxmax()
    A.blocks[-1].say = tr(f"Com {pct(f0, 0)} dos rótulos, o melhor método semissupervisionado {'ganha' if g > 0 else 'perde'} {num(abs(g), 3)} em F1 face a usar só os rotulados.", f"With {pct(f0, 0)} of labels, the best semi-supervised method {'gains' if g > 0 else 'loses'} {num(abs(g), 3)} in F1 versus labelled only.")
    A.find(A.blocks[-1].say, tr("Compensa usar os casos por rotular quando há muito poucos rótulos." if g > .02 else "Nestes dados, os casos por rotular não trazem vantagem clara: mais vale rotular mais alguns casos.", "Unlabelled cases are worth using when labels are very scarce." if g > .02 else "Here unlabelled cases bring no clear gain: better to label a few more cases."))
    A.add_tab(tr("F1 macro por método e percentagem de rótulos", "Macro F1 by method and label share"), P.rename(columns={k: v[0] for k, v in mods.items()}).round(3).reset_index().rename(columns={"f": tr("Fração rotulada", "Labelled fraction")}))
    if (~kn).any():
        use = "sup" if P["sup"].iloc[-1] >= P[best].iloc[-1] else best
        z = np.where(kn, y, -1)
        m = mods[use][1]()
        m = m.fit(M[kn], y[kn]) if use == "sup" else m.fit(M, z)
        pr = m.predict_proba(M[~kn])
        out = d[~kn].copy()
        out[tr("classe_sugerida", "suggested_class")], out[tr("confianca", "confidence")] = np.asarray(cl)[pr.argmax(1)], pr.max(1).round(3)
        A.extra = {"table": out}
        A.find(tr(f"{num(len(out))} casos por rotular receberam uma classe sugerida ({mods[use][0]}); {pct((pr.max(1) > .9).mean(), 0)} com confiança acima de 90%.", f"{num(len(out))} unlabelled cases received a suggested class ({mods[use][0]}); {pct((pr.max(1) > .9).mean(), 0)} above 90% confidence."))
        A.act(tr("Reveja manualmente os casos de menor confiança: são os que mais ensinam o modelo (aprendizagem ativa).", "Manually review the lowest-confidence cases: they teach the model most (active learning)."))
    else:
        A.warn(tr("Todos os casos estão rotulados: esta página mostra uma simulação com rótulos escondidos.", "All cases are labelled: this is a simulation with hidden labels."))
    A.warn(tr("Estes métodos supõem que casos próximos têm a mesma classe; se isso falhar, podem piorar o resultado.", "These methods assume nearby cases share a class; if that fails they can hurt."))
    return A


BAN = {"ab": ("Divisão igual (teste A/B/n)", "Equal split (A/B/n test)"), "eps": ("ε-greedy (ε = 0,1)", "ε-greedy (ε = 0.1)"), "ucb": ("UCB1", "UCB1"), "ts": ("Thompson sampling", "Thompson sampling")}


def bandits(rates, rounds=5000, sims=60, names=None, dataset="") -> Analysis:
    p = np.asarray(rates, float)
    if len(p) < 2 or (p < 0).any() or (p > 1).any():
        raise DataError(tr("Indique pelo menos duas taxas entre 0 e 1.", "Give at least two rates between 0 and 1."))
    K, n = len(p), int(rounds)
    names = names or [chr(65 + i) for i in range(K)]
    r = np.random.default_rng(0)
    Rg, Sh, ok = {}, {}, {}
    for k in BAN:
        N, S = np.zeros((sims, K)), np.zeros((sims, K))
        reg = np.zeros(n)
        ix = np.arange(sims)
        for t in range(n):
            if k == "ab":
                a = np.full(sims, t % K)
            elif k == "eps":
                m = np.where(N > 0, S / np.maximum(N, 1), 1.0) + 1e-9 * r.random((sims, K))
                a = np.where(r.random(sims) < .1, r.integers(0, K, sims), m.argmax(1))
            elif k == "ucb":
                a = (np.where(N > 0, S / np.maximum(N, 1) + np.sqrt(2 * np.log(t + 1) / np.maximum(N, 1)), 1e9) + 1e-9 * r.random((sims, K))).argmax(1)
            else:
                a = r.beta(1 + S, 1 + N - S).argmax(1)
            w = r.random(sims) < p[a]
            N[ix, a] += 1
            S[ix, a] += w
            reg[t] = (p.max() - p[a]).mean()
        Rg[k], Sh[k] = np.cumsum(reg), N.mean(0) / n
        ok[k] = float(((S / np.maximum(N, 1)).argmax(1) == p.argmax()).mean())
    A = Analysis("bandits", tr("Decisão sequencial (multi-armed bandits)", "Sequential decisions (multi-armed bandits)"), dataset, {"rates": p.tolist(), "rounds": n, "sims": sims}, models=["bandit"])
    b = min(Rg, key=lambda k: Rg[k][-1])
    g = np.unique(np.linspace(0, n - 1, 150).astype(int))
    A.kpi(tr("Melhor opção", "Best option"), f"{names[p.argmax()]} ({pct(p.max())})")
    A.kpi(tr("Estratégia com menor perda", "Lowest-regret strategy"), tr(*BAN[b]))
    A.kpi(tr("Conversões perdidas", "Lost conversions"), num(Rg[b][-1], 0), tr(f"Contra {num(Rg['ab'][-1], 0)} com divisão igual.", f"Versus {num(Rg['ab'][-1], 0)} with equal split."))
    A.add_fig(tr("Perda acumulada (regret)", "Cumulative regret"), C.lines(g + 1, {tr(*BAN[k]): Rg[k][g] for k in BAN}, tr("Utilizadores", "Users"), tr("Conversões perdidas", "Lost conversions")), tr("Conversões que se perdem por não mostrar sempre a melhor opção. Uma curva que achata indica que a estratégia já aprendeu.", "Conversions lost by not always showing the best option. A flattening curve means the strategy has learned."), tr(f"**{tr(*BAN[b])}** perde {num(Rg[b][-1], 0)} conversões, contra {num(Rg['ab'][-1], 0)} da divisão igual.", f"**{tr(*BAN[b])}** loses {num(Rg[b][-1], 0)} conversions versus {num(Rg['ab'][-1], 0)} for equal split."))
    A.add_fig(tr("Como cada estratégia distribui os utilizadores", "How each strategy allocates users"), C.heat(100 * np.array([Sh[k] for k in BAN]), [f"{a} ({pct(v)})" for a, v in zip(names, p)], [tr(*BAN[k]) for k in BAN], fmt=0, zmin=0, zmax=100, annotate=True), tr("Percentagem de utilizadores enviada para cada opção.", "Share of users sent to each option."), tr(f"**{tr(*BAN[b])}** envia {pct(Sh[b][p.argmax()], 0)} dos utilizadores para a melhor opção, contra {pct(1 / K, 0)} na divisão igual.", f"**{tr(*BAN[b])}** sends {pct(Sh[b][p.argmax()], 0)} of users to the best option versus {pct(1 / K, 0)} under equal split."))
    A.add_tab(tr("Resumo da simulação", "Simulation summary"), pd.DataFrame({tr("Estratégia", "Strategy"): [tr(*BAN[k]) for k in BAN], tr("Conversões perdidas", "Lost conversions"): [round(Rg[k][-1], 1) for k in BAN], tr("% para a melhor opção", "% to best option"): [pct(Sh[k][p.argmax()], 0) for k in BAN], tr("Identifica a melhor no fim", "Identifies the best at the end"): [pct(ok[k], 0) for k in BAN]}), tr(f"Média de {sims} simulações.", f"Mean of {sims} simulations."))
    A.find(tr(f"Com estas taxas, **{tr(*BAN[b])}** aprende enquanto atua e poupa {num(Rg['ab'][-1] - Rg[b][-1], 0)} conversões em {num(n)} utilizadores face ao teste A/B clássico.", f"With these rates, **{tr(*BAN[b])}** learns while acting and saves {num(Rg['ab'][-1] - Rg[b][-1], 0)} conversions over {num(n)} users versus a classic A/B test."))
    A.warn(tr("Simulação: supõe taxas constantes e resposta imediata. Se a resposta demora ou varia ao longo do tempo, o teste A/B é mais seguro.", "Simulation: assumes constant rates and immediate feedback. With delayed or time-varying response, an A/B test is safer."), tr("Os bandits minimizam a perda, não medem com precisão a diferença entre opções: para estimar efeitos use o teste A/B.", "Bandits minimise loss; they do not precisely measure differences: use an A/B test to estimate effects."))
    A.act(tr("Use bandits em decisões rápidas e reversíveis (banners, assuntos de e-mail) e testes A/B em decisões estruturais.", "Use bandits for fast, reversible decisions (banners, subject lines) and A/B tests for structural ones."))
    return A
