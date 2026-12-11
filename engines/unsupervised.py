"""Métodos não supervisionados: segmentação (clusters), redução de dimensão, deteção de anomalias e seleção de variáveis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import charts as C
from core.data import default_features, make_X, matrix, need, qbins, split_types
from core.i18n import tr
from core.result import Analysis, DataError, join, num, pct, pval

# ============================================================================= clusters
CLU = {"kmeans": ("K-Means", "K-Means"), "minibatch": ("Mini-Batch K-Means", "Mini-batch K-Means"), "bisect": ("K-Means bissetado", "Bisecting K-Means"), "kmedoids": ("K-Medoids (PAM)", "K-Medoids (PAM)"), "kproto": ("K-Prototypes (dados mistos)", "K-Prototypes (mixed data)"),
       "hier": ("Hierárquico (Ward)", "Hierarchical (Ward)"), "hier_avg": ("Hierárquico (ligação média)", "Hierarchical (average link)"), "gmm": ("Mistura gaussiana (EM)", "Gaussian mixture (EM)"), "spectral": ("Espectral", "Spectral"), "birch": ("BIRCH", "BIRCH"),
       "dbscan": ("DBSCAN", "DBSCAN"), "hdbscan": ("HDBSCAN", "HDBSCAN"), "optics": ("OPTICS", "OPTICS"), "meanshift": ("Mean Shift", "Mean shift"), "affinity": ("Propagação de afinidade", "Affinity propagation")}
NEEDS_K = {"kmeans", "minibatch", "bisect", "kmedoids", "kproto", "hier", "hier_avg", "gmm", "spectral", "birch"}


def kmedoids(M, k, seed=42, iters=30):
    """PAM simplificado (alternância atribuição / medoide) com inicialização k-means++."""
    from scipy.spatial.distance import cdist
    D = cdist(M, M)
    best = None
    for s in range(4):
        r = np.random.default_rng(seed + s)
        med = [int(r.integers(len(M)))]
        while len(med) < k:
            d = D[:, med].min(1) ** 2
            med.append(int(r.choice(len(M), p=d / d.sum())) if d.sum() > 0 else int(r.integers(len(M))))
        med = np.array(med)
        for _ in range(iters):
            lab = D[:, med].argmin(1)
            new = np.array([np.where(lab == j)[0][D[np.ix_(lab == j, lab == j)].sum(1).argmin()] if (lab == j).any() else med[j] for j in range(k)])
            if (new == med).all():
                break
            med = new
        lab = D[:, med].argmin(1)
        c = D[np.arange(len(M)), med[lab]].sum()
        if best is None or c < best[0]:
            best = (c, lab, med)
    return best[1], best[2]


def kprototypes(X: pd.DataFrame, k, seed=42, iters=40):
    """K-Prototypes (Huang, 1998): distância euclidiana nas numéricas + γ × discordâncias nas categóricas."""
    n, c = split_types(X)
    N = X[n].fillna(X[n].median()).to_numpy(float) if n else np.zeros((len(X), 1))
    N = (N - N.mean(0)) / np.where(N.std(0) > 0, N.std(0), 1)
    K = np.column_stack([pd.factorize(X[i])[0] for i in c]) if c else np.zeros((len(X), 0), int)
    g = 0.5 * N.std() if c else 0
    best = None
    for s in range(5):
        r = np.random.default_rng(seed + s)
        i = r.choice(len(X), k, replace=False)
        cn, cc = N[i].copy(), K[i].copy()
        lab = None
        for _ in range(iters):
            D = ((N[:, None] - cn[None]) ** 2).sum(2) + g * (K[:, None] != cc[None]).sum(2)
            new = D.argmin(1)
            if lab is not None and (new == lab).all():
                break
            lab = new
            for j in range(k):
                m = lab == j
                if m.any():
                    cn[j] = N[m].mean(0)
                    cc[j] = [np.bincount(K[m, q]).argmax() for q in range(K.shape[1])]
        cost = D.min(1).sum()
        if best is None or cost < best[0]:
            best = (cost, lab)
    return best[1]


def knee_eps(M, k):
    """Estimativa de ε pela curva das distâncias ao k-ésimo vizinho (ponto de maior curvatura)."""
    from sklearn.neighbors import NearestNeighbors
    d = np.sort(NearestNeighbors(n_neighbors=min(k, len(M) - 1) + 1).fit(M).kneighbors(M)[0][:, -1])
    x = np.linspace(0, 1, len(d))
    y = (d - d[0]) / ((d[-1] - d[0]) or 1)
    return float(max(d[int((x - y).argmax())], 1e-6)), d


def fit_cluster(M, algo, k=3, X=None, eps=None, min_samples=5):
    from sklearn import cluster as K
    from sklearn.mixture import GaussianMixture
    if algo == "kmeans":
        return K.KMeans(k, n_init=10, random_state=42).fit_predict(M)
    if algo == "minibatch":
        return K.MiniBatchKMeans(k, n_init=10, random_state=42).fit_predict(M)
    if algo == "bisect":
        return K.BisectingKMeans(k, n_init=5, random_state=42).fit_predict(M)
    if algo == "kmedoids":
        return kmedoids(M, k)[0]
    if algo == "kproto":
        if X is None:
            return K.KMeans(k, n_init=10, random_state=42).fit_predict(M)
        return kprototypes(X, k)
    if algo in ("hier", "hier_avg"):
        return K.AgglomerativeClustering(k, linkage="ward" if algo == "hier" else "average").fit_predict(M)
    if algo == "gmm":
        return GaussianMixture(k, covariance_type="full" if len(M) > 8 * M.shape[1] * k else "diag", n_init=3, reg_covar=1e-3, random_state=42).fit_predict(M)
    if algo == "spectral":
        return K.SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=min(15, len(M) - 1), assign_labels="cluster_qr", random_state=42).fit_predict(M)
    if algo == "birch":
        return K.Birch(n_clusters=k).fit_predict(M)
    if algo == "dbscan":
        return K.DBSCAN(eps=eps or knee_eps(M, min_samples)[0], min_samples=min_samples).fit_predict(M)
    if algo == "hdbscan":
        return K.HDBSCAN(min_cluster_size=max(5, len(M) // 40), min_samples=min_samples, copy=True).fit_predict(M)
    if algo == "optics":
        return K.OPTICS(min_samples=max(5, min_samples), min_cluster_size=0.05).fit_predict(M)
    if algo == "meanshift":
        b = K.estimate_bandwidth(M, quantile=.2, n_samples=min(500, len(M)), random_state=42)
        return K.MeanShift(bandwidth=b or None, bin_seeding=bool(b)).fit_predict(M)
    if algo == "affinity":
        return K.AffinityPropagation(random_state=42, damping=.9, preference=np.median(-((M[:300, None] - M[None, :300]) ** 2).sum(2)) * 3).fit_predict(M)
    raise KeyError(algo)


def scores(M, lab):
    from sklearn import metrics as Q
    m = lab >= 0
    k = len(np.unique(lab[m]))
    if k < 2 or k >= m.sum():
        return dict(k=k, sil=np.nan, ch=np.nan, db=np.nan, noise=float((~m).mean()))
    return dict(k=k, sil=Q.silhouette_score(M[m], lab[m], sample_size=min(2000, m.sum()), random_state=0), ch=Q.calinski_harabasz_score(M[m], lab[m]), db=Q.davies_bouldin_score(M[m], lab[m]), noise=float((~m).mean()))


def gap_stat(M, ks, B=6):
    from sklearn.cluster import KMeans
    r = np.random.default_rng(0)
    M = M[r.permutation(len(M))[:800]]
    lo, hi = M.min(0), M.max(0)
    W = lambda Z, k: np.log(KMeans(k, n_init=3, random_state=0).fit(Z).inertia_ + 1e-12)
    g, s = [], []
    refs = [r.uniform(lo, hi, M.shape) for _ in range(B)]
    for k in ks:
        ref = np.array([W(Z, k) for Z in refs])
        g.append(ref.mean() - W(M, k))
        s.append(ref.std() * np.sqrt(1 + 1 / B))
    best = next((ks[i] for i in range(len(ks) - 1) if g[i] >= g[i + 1] - s[i + 1]), ks[-1])
    return np.array(g), best


def clusters(df, features=None, algo="kmeans", k=None, kmax=8, eps=None, min_samples=5, compare=None, dataset="", max_rows=2500) -> Analysis:
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, silhouette_samples
    features = features or default_features(df)
    need(df, 20)
    M, names, d = matrix(df, features, max_rows)
    Xraw = make_X(d, features)
    A = Analysis("clusters", tr("Segmentação", "Clustering") + f": {tr(*CLU[algo])}", dataset, {"features": features, "algo": algo, "k": k, "eps": eps, "min_samples": min_samples}, models=[algo])
    ks = list(range(2, min(kmax, len(M) // 5, 12) + 1))
    auto = algo in NEEDS_K and not k
    if algo in NEEDS_K:
        S = [scores(M, fit_cluster(M, "kmeans" if algo == "kproto" else algo, q)) for q in ks]
        sil = np.array([s["sil"] for s in S])
        g, kg = gap_stat(M, [1] + ks)
        ks_best = ks[int(np.nanargmax(sil))]
        if auto:
            k = ks_best
        votes = {tr("Silhueta", "Silhouette"): ks_best, "Calinski-Harabasz": ks[int(np.nanargmax([s["ch"] for s in S]))], "Davies-Bouldin": ks[int(np.nanargmin([s["db"] for s in S]))], tr("Estatística gap", "Gap statistic"): kg}
        f = C.lines(ks, {tr("Silhueta média", "Mean silhouette"): sil}, tr("Número de segmentos (k)", "Number of clusters (k)"), tr("Silhueta média", "Mean silhouette"), markers=True, height=340)
        C.ref_line(f, x=k, label=f" k = {k}")
        A.add_fig(tr("Quantos segmentos?", "How many clusters?"), f, tr("A silhueta mede se cada caso está mais perto do seu grupo do que do grupo vizinho (−1 a 1). O pico sugere o número de segmentos.", "Silhouette measures whether each case is closer to its own cluster than to the next one (−1 to 1). The peak suggests the number of clusters."),
                  tr("Critérios: ", "Criteria: ") + "; ".join(f"{a} → {b}" for a, b in votes.items()) + ". " + (tr("Os critérios concordam.", "The criteria agree.") if len(set(votes.values())) == 1 else tr("Os critérios divergem: escolha também pela utilidade dos segmentos.", "The criteria differ: also judge by how useful the segments are.")))
        if kg == 1:
            A.warn(tr("A estatística gap sugere que pode não existir estrutura de grupos: os segmentos podem ser apenas uma divisão conveniente.", "The gap statistic suggests there may be no cluster structure: segments may be just a convenient partition."))
    elif algo == "dbscan":
        e, dist = knee_eps(M, min_samples)
        eps = eps or e
        f = C.lines(np.arange(1, len(dist) + 1), {tr("Distância", "Distance"): dist}, tr("Casos ordenados", "Sorted cases"), tr(f"Distância ao {min_samples}.º vizinho", f"Distance to neighbour {min_samples}"), height=320)
        C.ref_line(f, y=eps, label=f"ε = {num(eps, 2)}")
        A.add_fig(tr("Escolha de ε", "Choosing ε"), f, tr("O «cotovelo» da curva indica a distância a partir da qual os pontos deixam de ter vizinhança densa.", "The elbow marks the distance beyond which points no longer have a dense neighbourhood."), tr(f"Usa-se ε = {num(eps, 2)}.", f"ε = {num(eps, 2)} is used."))
    lab = np.asarray(fit_cluster(M, algo, k, Xraw, eps, min_samples))
    u = [c for c in pd.Series(lab[lab >= 0]).value_counts().index]       # do maior para o menor
    if not u:
        raise DataError(tr("O algoritmo classificou tudo como ruído. Aumente ε, diminua o mínimo de vizinhos ou experimente K-Means.", "Everything was labelled noise. Increase ε, lower the minimum neighbours or try K-Means."))
    lab = np.array([u.index(c) + 1 if c >= 0 else 0 for c in lab])
    s = scores(M, np.where(lab == 0, -1, lab))
    nz = tr("Ruído", "Noise")
    tag = np.array([f"{tr('Segmento', 'Cluster')} {c}" if c else nz for c in lab], object)
    order = [f"{tr('Segmento', 'Cluster')} {i + 1}" for i in range(len(u))] + ([nz] if (lab == 0).any() else [])
    A.kpi(tr("Segmentos", "Clusters"), str(len(u)), tr("Número de grupos encontrados.", "Number of groups found."))
    A.kpi(tr("Silhueta", "Silhouette"), num(s["sil"]), tr("> 0,5 estrutura clara; 0,25 a 0,5 moderada; < 0,25 fraca.", "> 0.5 clear; 0.25–0.5 moderate; < 0.25 weak."))
    A.kpi("Davies-Bouldin", num(s["db"]), tr("Menor é melhor.", "Lower is better."))
    if s["noise"]:
        A.kpi(nz, pct(s["noise"]), tr("Casos que não pertencem a nenhum grupo.", "Cases belonging to no group."))
    if len(u) == 1:
        A.warn(tr("Só foi encontrado um segmento: com estes parâmetros não há divisão em grupos.", "Only one cluster was found: no partition with these parameters."))
    # estabilidade
    if algo in NEEDS_K and len(u) > 1:
        r, ar = np.random.default_rng(1), []
        for _ in range(8):
            i = r.choice(len(M), int(.8 * len(M)), replace=False)
            ar.append(adjusted_rand_score(lab[i], fit_cluster(M[i], algo, k, Xraw.iloc[i].reset_index(drop=True))))
        st = float(np.mean(ar))
        A.kpi(tr("Estabilidade (ARI)", "Stability (ARI)"), num(st, 2), tr("Semelhança média dos grupos ao repetir com 80% dos dados. 1 = idênticos.", "Mean similarity when refitting on 80% of the data. 1 = identical."))
        if st < .6:
            A.warn(tr(f"Segmentos pouco estáveis (ARI = {num(st, 2)}): mudam muito com pequenas alterações na amostra. Não os use como base de decisões permanentes.", f"Unstable clusters (ARI = {num(st, 2)}): they change a lot with small sample changes."))
        else:
            A.find(tr(f"Os segmentos são estáveis: ao repetir com 80% dos dados, a concordância média é {num(st, 2)} (máximo 1).", f"Clusters are stable: refitting on 80% of the data gives a mean agreement of {num(st, 2)} (max 1)."))
    q = tr("clara", "clear") if s["sil"] > .5 else tr("moderada", "moderate") if s["sil"] > .25 else tr("fraca: os grupos sobrepõem-se", "weak: groups overlap")
    if np.isfinite(s["sil"]):
        A.find(tr(f"{tr(*CLU[algo])} encontrou **{len(u)} segmentos** com separação {q} (silhueta = {num(s['sil'], 2)}).", f"{tr(*CLU[algo])} found **{len(u)} clusters** with {q} separation (silhouette = {num(s['sil'], 2)})."))
    # mapa
    pc = PCA(min(2, M.shape[1]), random_state=0).fit(M)
    Z = pc.transform(M)
    Z = Z if Z.shape[1] == 2 else np.c_[Z, np.zeros(len(Z))]
    ev = pc.explained_variance_ratio_.sum()
    A.add_fig(tr("Mapa dos segmentos", "Cluster map"), C.scatter(Z[:, 0], Z[:, 1], tag, order=order, xl=tr("Componente principal 1", "Principal component 1"), yl=tr("Componente principal 2", "Principal component 2")),
              tr("Cada ponto é um caso; pontos próximos são parecidos. O mapa resume muitas variáveis em duas, por isso grupos que parecem sobrepostos podem estar separados noutras dimensões.", "Each point is a case; close points are similar. The map squeezes many variables into two, so groups that look overlapped may be separated in other dimensions."), tr(f"O mapa conserva {pct(ev, 0)} da variação dos dados.", f"The map keeps {pct(ev, 0)} of the variation."))
    cnt = pd.Series(tag).value_counts().reindex(order)
    A.add_fig(tr("Dimensão dos segmentos", "Cluster sizes"), C.bars(order, cnt, x=tr("Casos", "Cases"), text=[f"{num(v)} ({pct(v / len(tag), 0)})" for v in cnt], colors=[C.PAL[i] if i < min(8, len(u)) else C.MUTE for i in range(len(order))]), tr("Número e percentagem de casos por segmento.", "Number and share of cases per cluster."),
              tr(f"O maior segmento reúne {pct(cnt.iloc[0] / len(tag), 0)} dos casos; o menor, {pct(cnt.iloc[len(u) - 1] / len(tag), 0)}.", f"The largest cluster has {pct(cnt.iloc[0] / len(tag), 0)} of cases; the smallest {pct(cnt.iloc[len(u) - 1] / len(tag), 0)}."))
    # perfil
    nu, ca = split_types(Xraw)
    N = Xraw[nu]
    zs = (N - N.mean()) / N.std().replace(0, 1)
    prof = zs.groupby(tag).mean().reindex(order[: len(u)]) if nu else pd.DataFrame(index=order[: len(u)])
    if nu:
        var = prof.var().sort_values(ascending=False).index[:14] if len(u) > 1 else prof.columns[:14]
        A.add_fig(tr("Perfil dos segmentos", "Cluster profiles"), C.heat(prof[var].T, prof.index, var, diverging=True, zmax=max(1.0, float(np.nanmax(np.abs(prof[var].to_numpy()))))), tr("Diferença face à média global, em desvios-padrão. Azul = acima da média; vermelho = abaixo; cinzento = igual à média.", "Difference from the overall mean, in standard deviations. Blue = above average; red = below; grey = average."),
                  tr(f"A variável que mais distingue os segmentos é **{var[0]}**.", f"The variable that best separates clusters is **{var[0]}**."))
    tab = [{tr("Segmento", "Cluster"): o, "n": int(cnt[o]), **{c: N.loc[tag == o, c].mean() for c in nu}, **{c: f"{Xraw.loc[tag == o, c].mode().iloc[0]} ({pct((Xraw.loc[tag == o, c] == Xraw.loc[tag == o, c].mode().iloc[0]).mean(), 0)})" for c in ca}} for o in order]
    A.add_tab(tr("Médias e categorias dominantes por segmento", "Means and dominant categories by cluster"), pd.DataFrame(tab).round(2), tr("Valores na escala original. Nas categóricas, a categoria mais frequente e a sua percentagem.", "Original scale. For categorical variables, the most frequent category and its share."))
    if len(u) > 1:
        for o in order[: len(u)][:6]:
            t = []
            if nu:
                z = prof.loc[o]
                for c in z.abs().sort_values(ascending=False).index[:3]:
                    if abs(z[c]) > .35:
                        t.append(f"{c} {tr('alto', 'high') if z[c] > 0 else tr('baixo', 'low')} ({num(N.loc[tag == o, c].mean(), 1)} {tr('contra', 'vs')} {num(N[c].mean(), 1)})")
            for c in ca:
                sh, gl = Xraw.loc[tag == o, c].value_counts(normalize=True), Xraw[c].value_counts(normalize=True)
                l = (sh - gl.reindex(sh.index)).idxmax()
                if sh[l] - gl[l] > .2:
                    t.append(f"{c} = {l} ({pct(sh[l], 0)} {tr('contra', 'vs')} {pct(gl[l], 0)})")
            A.find(f"**{o}** ({pct(cnt[o] / len(tag), 0)}): " + (join(t) if t else tr("próximo da média em todas as variáveis", "close to average on all variables")) + ".")
        m = lab > 0
        ss = silhouette_samples(M[m], lab[m])
        A.add_fig(tr("Silhueta por segmento", "Silhouette by cluster"), C.box({o: ss[lab[m] == i + 1] for i, o in enumerate(order[: len(u)])}, tr("Silhueta", "Silhouette"), 340), tr("Valores negativos são casos que ficariam melhor noutro segmento.", "Negative values are cases that would fit better in another cluster."), tr(f"{pct((ss < 0).mean())} dos casos têm silhueta negativa.", f"{pct((ss < 0).mean())} of cases have negative silhouette."))
    if algo in ("hier", "hier_avg"):
        A.add_fig(*dendrogram(M, "ward" if algo == "hier" else "average", len(u)))
    if compare:
        rows = []
        for a in compare:
            try:
                l2 = np.asarray(fit_cluster(M, a, k or len(u), Xraw, None, min_samples))
                q_ = scores(M, l2)
                rows.append({tr("Algoritmo", "Algorithm"): tr(*CLU[a]), "k": q_["k"], tr("Silhueta", "Silhouette"): q_["sil"], "Calinski-Harabasz": q_["ch"], "Davies-Bouldin": q_["db"], nz + " (%)": 100 * q_["noise"], tr("Concordância com o escolhido (ARI)", "Agreement with chosen (ARI)"): adjusted_rand_score(lab, l2)})
            except Exception:
                continue
        if rows:
            T = pd.DataFrame(rows).sort_values(tr("Silhueta", "Silhouette"), ascending=False, ignore_index=True).round(3)
            A.add_tab(tr("Comparação de algoritmos", "Algorithm comparison"), T, tr("A silhueta favorece grupos compactos e redondos; métodos de densidade (DBSCAN, HDBSCAN) podem ser melhores com formas irregulares mesmo com silhueta menor.", "Silhouette favours compact round groups; density methods may be better for irregular shapes despite a lower score."))
            A.models += [a for a in compare if a not in A.models]
    if len(df) > len(d):
        A.warn(tr(f"Análise feita numa amostra de {num(len(d))} linhas.", f"Analysis run on a sample of {num(len(d))} rows."))
    A.warn(tr("Um algoritmo de clusters devolve sempre grupos, mesmo quando não existem. Valide-os com variáveis não usadas aqui e com conhecimento do negócio.", "Clustering always returns groups, even if none exist. Validate with variables not used here and with domain knowledge."))
    A.act(tr("Dê um nome de negócio a cada segmento e defina uma ação diferente para cada um; se a ação for igual, junte segmentos.", "Give each cluster a business name and a distinct action; if the action is the same, merge clusters."), tr("Descarregue a tabela com o segmento de cada caso ou use-a como variável-alvo na classificação para criar uma regra de atribuição.", "Download the table with each case's cluster, or use it as a classification target to build an assignment rule."))
    out = d.copy()
    out[tr("segmento", "cluster")] = tag
    A.extra = {"table": out}
    return A


def dendrogram(M, method, k):
    import plotly.graph_objects as go
    from scipy.cluster.hierarchy import dendrogram as dg
    from scipy.cluster.hierarchy import linkage
    Zl = linkage(M[:1500], method)
    r = dg(Zl, p=30, truncate_mode="lastp", no_plot=True)
    f = go.Figure()
    for x, y in zip(r["icoord"], r["dcoord"]):
        f.add_scatter(x=C.L(x), y=C.L(y), mode="lines", line=dict(color=C.PAL[0], width=1.5), showlegend=False, hoverinfo="skip")
    C.style(f, tr("Grupos de casos (últimas 30 fusões)", "Groups of cases (last 30 merges)"), tr("Distância de fusão", "Merge distance"), 380)
    f.update_xaxes(showticklabels=False, showgrid=False)
    h = Zl[:, 2]
    if 1 < k <= len(h):
        C.ref_line(f, y=float((h[-k] + h[-k + 1]) / 2), label=tr(f"corte para {k} grupos", f"cut for {k} groups"))
    return (tr("Dendrograma", "Dendrogram"), f, tr("Lê-se de baixo para cima: cada junção une dois grupos, e a altura é a distância entre eles. Saltos verticais grandes indicam bons pontos de corte.", "Read bottom-up: each join merges two groups; height is their distance. Large vertical jumps mark good cuts."),
            tr(f"A última fusão ocorre à distância {num(h[-1], 1)}, contra {num(h[-2], 1)} da anterior.", f"The last merge happens at distance {num(h[-1], 1)} versus {num(h[-2], 1)} for the previous one."))


# ============================================================================= redução de dimensão
DIM = {"pca": ("Componentes principais (PCA)", "Principal components (PCA)"), "fa": ("Análise fatorial (varimax)", "Factor analysis (varimax)"), "mca": ("Correspondências múltiplas (MCA)", "Multiple correspondence analysis (MCA)"), "ica": ("Componentes independentes (ICA)", "Independent components (ICA)"),
       "nmf": ("Fatorização não negativa (NMF)", "Non-negative matrix factorisation (NMF)"), "kpca": ("PCA com kernel RBF", "Kernel PCA (RBF)"), "lda_dim": ("Discriminante linear (supervisionado)", "Linear discriminant (supervised)"), "tsne": ("t-SNE", "t-SNE"), "isomap": ("Isomap", "Isomap"),
       "lle": ("Locally Linear Embedding (LLE)", "Locally linear embedding (LLE)"), "mds": ("Escalonamento multidimensional (MDS)", "Multidimensional scaling (MDS)"), "specemb": ("Mapa espectral (Laplaciano)", "Spectral (Laplacian) embedding")}
FACTORIAL = {"pca", "fa", "mca", "ica", "nmf"}


def kmo_bartlett(M):
    from scipy import stats
    R = np.corrcoef(M.T)
    n, p = M.shape
    iv = np.linalg.pinv(R)
    P = -iv / np.sqrt(np.outer(np.diag(iv), np.diag(iv)))
    o = ~np.eye(p, dtype=bool)
    kmo = (R[o] ** 2).sum() / ((R[o] ** 2).sum() + (P[o] ** 2).sum())
    sg, ld = np.linalg.slogdet(R)
    chi = -(n - 1 - (2 * p + 5) / 6) * (ld if sg > 0 else -50)
    return float(kmo), float(stats.chi2.sf(chi, p * (p - 1) / 2))


def varimax(L, it=100):
    p, k = L.shape
    R, d = np.eye(k), 0
    for _ in range(it):
        Q = L @ R
        u, s, v = np.linalg.svd(L.T @ (Q ** 3 - Q @ np.diag((Q ** 2).sum(0)) / p))
        R = u @ v
        if s.sum() < d * (1 + 1e-6):
            break
        d = s.sum()
    return L @ R


def dimension(df, features=None, method="pca", n=None, color=None, perplexity=30, dataset="", max_rows=1500) -> Analysis:
    from sklearn import decomposition as D
    from sklearn import manifold as MF
    features = [c for c in (features or default_features(df)) if c != color]
    need(df, 10)
    if method == "lda_dim" and not color:
        raise DataError(tr("O discriminante linear precisa de uma variável de grupo (cor).", "Linear discriminant needs a group variable (colour)."))
    if color is not None:
        df = df[df[color].notna()]
    if method == "mca":
        X = make_X(df, features)
        features = [c for c in features if c in X and X[c].dtype == object]
        if len(features) < 2:
            raise DataError(tr("A MCA precisa de pelo menos duas variáveis categóricas.", "MCA needs at least two categorical variables."))
    elif method in ("pca", "fa", "ica", "nmf"):
        num_f = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
        if len(num_f) >= 2:
            features = num_f
    M, names, d = matrix(df, features, max_rows if method in ("tsne", "mds", "isomap", "lle", "specemb", "kpca") else 20000, scale=method != "nmf")
    if M.shape[1] < 2:
        raise DataError(tr("São precisas pelo menos duas variáveis.", "At least two variables are needed."))
    A = Analysis("dimensao", tr("Redução de dimensão", "Dimensionality reduction") + f": {tr(*DIM[method])}", dataset, {"features": features, "method": method, "n": n, "color": color, "perplexity": perplexity}, models=[method])
    g = d[color].map(str) if color else None
    if color and pd.api.types.is_numeric_dtype(d[color]) and d[color].nunique() > 8:
        g = qbins(d[color], 4)
    Lo = None
    ax = [tr("Dimensão 1", "Dimension 1"), tr("Dimensão 2", "Dimension 2")]
    if method in ("pca", "fa"):
        km, bp = kmo_bartlett(M)
        A.kpi("KMO", num(km, 2), tr("Adequação da amostra: > 0,8 boa; 0,6 a 0,8 aceitável; < 0,5 inadequada.", "Sampling adequacy: > 0.8 good; 0.6–0.8 acceptable; < 0.5 inadequate."))
        A.kpi(tr("Bartlett", "Bartlett"), pval(bp), tr("p < 0,05 indica que há correlações a resumir.", "p < 0.05 means there are correlations to summarise."))
        if km < .5:
            A.warn(tr("KMO inferior a 0,5: as variáveis partilham pouca variação, e resumi-las em fatores não é aconselhável.", "KMO below 0.5: variables share little variance; summarising into factors is not advised."))
    if method == "pca" or method == "fa":
        ev = np.linalg.eigvalsh(np.corrcoef(M.T))[::-1].clip(0)
        r = np.random.default_rng(0)
        par = np.mean([np.linalg.eigvalsh(np.corrcoef(r.normal(size=M.shape).T))[::-1] for _ in range(20)], 0)
        kp = max(1, int((np.cumprod(ev > par)).sum()))
        kk = max(1, int((ev > 1).sum()))
        n = n or max(2, kp)
        n = min(n, M.shape[1] - (1 if method == "fa" and M.shape[1] > 2 else 0))
        cum = np.cumsum(ev) / ev.sum()
        q = min(len(ev), 20)
        f = C.lines(np.arange(1, q + 1), {tr("Dados", "Data"): ev[:q], tr("Dados aleatórios (análise paralela)", "Random data (parallel analysis)"): par[:q]}, tr("Componente", "Component"), tr("Valor próprio", "Eigenvalue"), markers=True, height=360, dash=(tr("Dados aleatórios (análise paralela)", "Random data (parallel analysis)"),))
        A.add_fig(tr("Quantos componentes reter? (scree plot)", "How many components? (scree plot)"), f, tr("Retêm-se os componentes cuja linha fica acima da obtida com dados aleatórios (análise paralela, Horn 1965). O critério de Kaiser retém valores próprios acima de 1, e costuma reter demais.", "Keep components above the line from random data (parallel analysis, Horn 1965). Kaiser's rule keeps eigenvalues above 1 and tends to keep too many."),
                  tr(f"Análise paralela: {kp}. Critério de Kaiser: {kk}. Para 80% da variação são precisos {int((cum < .8).sum()) + 1}.", f"Parallel analysis: {kp}. Kaiser: {kk}. {int((cum < .8).sum()) + 1} are needed for 80% of variance."))
        if method == "pca":
            p = D.PCA(n).fit(M)
            p.components_ = p.components_ * np.where(p.components_.sum(1) < 0, -1, 1)[:, None]      # orientação mais fácil de ler
            Z = p.transform(M)
            ex = p.explained_variance_ratio_
            Lo = p.components_.T * np.sqrt(p.explained_variance_)
            pre = "CP" if tr("x", "y") == "x" else "PC"
            ax = [f"{pre}{i + 1} ({pct(ex[i], 0)})" for i in range(min(2, n))]
            A.find(tr(f"{n} componentes resumem **{pct(ex.sum(), 0)}** da variação de {M.shape[1]} variáveis.", f"{n} components summarise **{pct(ex.sum(), 0)}** of the variation in {M.shape[1]} variables."))
            A.kpi(tr("Variância explicada", "Explained variance"), pct(ex.sum(), 0), tr(f"Com {n} componentes.", f"With {n} components."))
        else:
            fa = D.FactorAnalysis(n, random_state=0).fit(M)
            Lo = varimax(fa.components_.T) if n > 1 else fa.components_.T
            Lo = Lo * np.where(Lo.sum(0) < 0, -1, 1)
            Psi = fa.noise_variance_
            Z = M @ np.linalg.solve(Lo @ Lo.T + np.diag(Psi), Lo)
            com = (Lo ** 2).sum(1)
            ex = (Lo ** 2).sum(0) / M.shape[1]
            ax = [f"F{i + 1} ({pct(ex[i], 0)})" for i in range(min(2, n))]
            A.find(tr(f"{n} fatores latentes explicam **{pct(ex.sum(), 0)}** da variação total (após rotação varimax).", f"{n} latent factors explain **{pct(ex.sum(), 0)}** of total variance (after varimax)."))
            lowc = [names[i] for i in np.where(com < .3)[0]]
            if lowc:
                A.warn(tr(f"Comunalidade baixa (< 0,3), mal representadas pelos fatores: {join(lowc[:8])}.", f"Low communality (< 0.3), poorly represented: {join(lowc[:8])}."))
    elif method == "mca":
        G = pd.get_dummies(make_X(d, features)).astype(float)
        K, J = len(features), G.shape[1]
        P = G.to_numpy() / G.to_numpy().sum()
        rr, cc = P.sum(1), P.sum(0)
        U, s, V = np.linalg.svd((P - np.outer(rr, cc)) / np.sqrt(np.outer(rr, cc)), full_matrices=False)
        lam = s ** 2
        adj = np.where(lam > 1 / K, (K / (K - 1) * (lam - 1 / K)) ** 2, 0)           # correção de Benzécri
        ex = adj / adj.sum() if adj.sum() > 0 else lam / lam.sum()
        Z = (U * s)[:, :2] / np.sqrt(rr)[:, None]
        Gc = (V.T * s)[:, :2] / np.sqrt(cc)[:, None]
        n = 2
        A.kpi(tr("Inércia ajustada (2 eixos)", "Adjusted inertia (2 axes)"), pct(ex[:2].sum(), 0), tr("Parte da associação entre categorias visível no mapa.", "Share of category association visible on the map."))
        ax = [f"{tr('Eixo', 'Axis')} {i + 1} ({pct(ex[i], 0)})" for i in range(2)]
        var = [next(f for f in sorted(features, key=len, reverse=True) if c.startswith(f + "_")) for c in G.columns]
        f = C.scatter(Gc[:, 0], Gc[:, 1], var, text=list(G.columns), xl=ax[0], yl=ax[1], size=11)
        for t in f.data:
            t.mode, t.textposition = "markers+text", "top center"
            t.text = [C.short(i[len(t.name.rstrip("…")):].lstrip("_") or i, 18) for i in t.text]
        A.add_fig(tr("Mapa das categorias", "Category map"), f, tr("Categorias próximas tendem a ocorrer nos mesmos casos; as que estão longe do centro são as mais específicas.", "Nearby categories tend to occur in the same cases; those far from the centre are more specific."), tr(f"Os dois eixos retêm {pct(ex[:2].sum(), 0)} da inércia ajustada (Benzécri).", f"The two axes keep {pct(ex[:2].sum(), 0)} of adjusted inertia (Benzécri)."))
        o = np.argsort(-(Gc[:, 0] ** 2) * cc)[:2]
        A.find(tr(f"O primeiro eixo é definido sobretudo por **{G.columns[o[0]]}** e **{G.columns[o[1]]}**.", f"The first axis is driven mainly by **{G.columns[o[0]]}** and **{G.columns[o[1]]}**."))
    elif method in ("ica", "nmf"):
        n = min(n or 3, M.shape[1])
        if method == "ica":
            m = D.FastICA(n, whiten="unit-variance", random_state=0, max_iter=1000).fit(M)
            Z = m.transform(M)
            Lo = np.array([[np.corrcoef(M[:, j], Z[:, i])[0, 1] for i in range(n)] for j in range(M.shape[1])])
            A.find(tr(f"{n} sinais independentes extraídos; curtoses (não gaussianidade): {join([num(v, 1) for v in pd.DataFrame(Z).kurt()])}.", f"{n} independent signals extracted; kurtosis (non-Gaussianity): {join([num(v, 1) for v in pd.DataFrame(Z).kurt()])}."))
        else:
            if (M < 0).any():
                raise DataError(tr("A NMF exige valores não negativos. Escolha outras variáveis ou use PCA.", "NMF needs non-negative values. Choose other variables or use PCA."))
            S = M / np.where(M.max(0) > 0, M.max(0), 1)
            m = D.NMF(n, init="nndsvda", max_iter=1000, random_state=0)
            Z = m.fit_transform(S)
            Lo = (m.components_ / m.components_.max(1, keepdims=True)).T
            A.find(tr(f"{n} partes aditivas; erro relativo de reconstrução: {pct(m.reconstruction_err_ / np.linalg.norm(S))}.", f"{n} additive parts; relative reconstruction error: {pct(m.reconstruction_err_ / np.linalg.norm(S))}."))
    else:
        nn = min(15, len(M) - 2)
        if method == "kpca":
            Z = D.KernelPCA(2, kernel="rbf", gamma=1 / M.shape[1] / 2).fit_transform(M)
        elif method == "lda_dim":
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            yy = g.to_numpy()
            m = LinearDiscriminantAnalysis().fit(M, yy)
            Z = m.transform(M)
            A.find(tr(f"As direções discriminantes separam {len(np.unique(yy))} grupos; o primeiro eixo concentra {pct(m.explained_variance_ratio_[0], 0)} da separação.", f"Discriminant directions separate {len(np.unique(yy))} groups; the first axis holds {pct(m.explained_variance_ratio_[0], 0)} of separation."))
            A.warn(tr("Método supervisionado: usa os grupos para os afastar. A separação visível pode ser otimista.", "Supervised method: it uses the groups to pull them apart. Visible separation may be optimistic."))
        elif method == "tsne":
            Z = MF.TSNE(2, perplexity=min(perplexity, (len(M) - 1) / 3.1), init="pca", random_state=0).fit_transform(M)
            A.warn(tr("No t-SNE, as distâncias entre grupos e o tamanho dos grupos não têm significado; só a vizinhança local é fiável. Repita com outra perplexidade.", "In t-SNE, between-cluster distances and cluster sizes are not meaningful; only local neighbourhood is. Retry with another perplexity."))
        elif method == "isomap":
            Z = MF.Isomap(n_neighbors=nn, n_components=2).fit_transform(M)
        elif method == "lle":
            Z = MF.LocallyLinearEmbedding(n_neighbors=nn, n_components=2, random_state=0, eigen_solver="dense").fit_transform(M)
        elif method == "mds":
            if len(M) > 600:
                d = d.sample(600, random_state=0)
                i = df.sample(max_rows, random_state=42).sort_index().index.get_indexer(d.index) if len(df) > max_rows else df.index.get_indexer(d.index)
                M, g = M[i], (g.loc[d.index] if g is not None else None)
            # MDS clássico (Torgerson): solução exata por decomposição espectral
            D2 = ((M[:, None] - M[None]) ** 2).sum(2)
            B = -.5 * (D2 - D2.mean(0) - D2.mean(1)[:, None] + D2.mean())
            w, v = np.linalg.eigh(B)
            Z = v[:, -2:][:, ::-1] * np.sqrt(w[-2:][::-1].clip(0))
        else:
            Z = MF.SpectralEmbedding(2, n_neighbors=nn, random_state=0).fit_transform(M)
        if Z.shape[1] == 1:
            Z = np.c_[Z, np.random.default_rng(0).normal(0, .05, len(Z))]
            ax[1] = tr("(dispersão aleatória só para leitura)", "(random jitter for readability)")
    if method not in ("mca",) and len(M) <= 3000 and len(M) > 12:
        t = MF.trustworthiness(M, Z[:, :2], n_neighbors=min(10, len(M) // 2 - 1))
        A.kpi(tr("Fidelidade do mapa", "Map trustworthiness"), num(t, 2), tr("Parte das vizinhanças do mapa 2D que são reais (0 a 1). > 0,9 é boa.", "Share of 2D neighbourhoods that are real (0–1). > 0.9 is good."))
        A.find(tr(f"O mapa a duas dimensões conserva as vizinhanças reais com fidelidade {num(t, 2)}" + (" (boa)." if t > .9 else " (moderada: interprete proximidades com cuidado)."), f"The 2-D map preserves true neighbourhoods with trustworthiness {num(t, 2)}" + (" (good)." if t > .9 else " (moderate: interpret proximity with care).")))
    if Z.shape[1] >= 2:
        f = C.scatter(Z[:, 0], Z[:, 1], g, xl=ax[0], yl=ax[1], height=480)
        say = tr("Casos isolados nas margens do mapa são os mais diferentes do conjunto; zonas densas reúnem casos parecidos.", "Isolated cases at the edges differ most; dense areas gather similar cases.")
        if g is not None and g.nunique() > 1 and g.nunique() < len(g) / 3:
            from sklearn.metrics import silhouette_score
            s = silhouette_score(Z[:, :2], g)
            say = tr(f"Os grupos de «{color}» " + ("separam-se bem" if s > .4 else "separam-se parcialmente" if s > .1 else "sobrepõem-se") + f" no mapa (silhueta = {num(s, 2)}).", f"Groups of “{color}” " + ("separate well" if s > .4 else "partly separate" if s > .1 else "overlap") + f" on the map (silhouette = {num(s, 2)}).")
            A.find(say)
        A.add_fig(tr("Mapa dos casos", "Case map"), f, tr("Cada ponto é um caso; pontos próximos têm valores parecidos nas variáveis originais.", "Each point is a case; close points have similar values in the original variables."), say)
    if Lo is not None:
        cn = [f"{tr('Comp.', 'Comp.')} {i + 1}" if method != "fa" else f"F{i + 1}" for i in range(Lo.shape[1])][:8]
        o = np.argsort(-np.abs(Lo[:, :2]).max(1))[:20]
        A.add_fig(tr("Peso das variáveis (loadings)", "Variable loadings"), C.heat(Lo[o][:, :8], cn, [names[i] for i in o], diverging=method != "nmf", zmax=1 if method != "nmf" else None, zmin=0 if method == "nmf" else None), tr("Correlação entre cada variável e cada componente. Valores acima de 0,5 (em módulo) ajudam a dar nome ao componente.", "Correlation between each variable and component. Absolute values above 0.5 help to name the component."),
                  tr(f"O primeiro componente é definido sobretudo por {join([names[i] for i in np.argsort(-np.abs(Lo[:, 0]))[:3]])}.", f"The first component is mainly defined by {join([names[i] for i in np.argsort(-np.abs(Lo[:, 0]))[:3]])}."))
        for i in range(min(3, Lo.shape[1])):
            q = np.argsort(-np.abs(Lo[:, i]))[:4]
            A.find(f"**{cn[i]}**: " + join([f"{names[j]} ({'+' if Lo[j, i] > 0 else '−'}{num(abs(Lo[j, i]), 2)})" for j in q if abs(Lo[j, i]) > .25] or ["—"]) + ".")
        T = pd.DataFrame(Lo[:, :8].round(3), columns=cn)
        T.insert(0, tr("Variável", "Variable"), names)
        if method in ("pca", "fa"):
            T[tr("Comunalidade", "Communality")] = (Lo ** 2).sum(1).round(3)
        A.add_tab(tr("Tabela de pesos", "Loadings table"), T, tr("Comunalidade = parte da variação da variável explicada pelos componentes retidos.", "Communality = share of the variable's variance explained by retained components.") if method in ("pca", "fa") else "")
    A.act(tr("Use as coordenadas como novas variáveis em clusters ou modelos quando há muitas variáveis correlacionadas.", "Use the coordinates as new variables in clustering or models when many variables are correlated."))
    out = d.copy()
    for i in range(Z.shape[1]):
        out[f"dim_{i + 1}"] = Z[:, i]
    A.extra = {"table": out}
    return A


# ============================================================================= anomalias
ANO = {"z": ("Z-score", "Z-score"), "mad": ("Z-score robusto (MAD)", "Robust z-score (MAD)"), "iqr": ("Regra de Tukey (IQR)", "Tukey's rule (IQR)"), "maha": ("Mahalanobis robusta (MCD)", "Robust Mahalanobis (MCD)"), "iforest": ("Isolation Forest", "Isolation forest"), "lof": ("Local Outlier Factor (LOF)", "Local outlier factor (LOF)"),
       "ocsvm": ("One-Class SVM", "One-class SVM"), "knn_a": ("Distância aos k vizinhos", "k-NN distance"), "pca_a": ("Erro de reconstrução PCA", "PCA reconstruction error"), "hbos": ("HBOS (histogramas)", "HBOS (histograms)")}


def anomaly_scores(M, m, Xn=None):
    """Pontuação contínua: quanto maior, mais anómalo."""
    med = np.median(M, 0)
    if m == "z":
        return np.abs((M - M.mean(0)) / np.where(M.std(0) > 0, M.std(0), 1)).max(1)
    if m == "mad":
        mad = 1.4826 * np.median(np.abs(M - med), 0)
        return np.abs((M - med) / np.where(mad > 1e-9, mad, np.where(M.std(0) > 0, M.std(0), 1))).max(1)
    if m == "iqr":
        a, b = np.quantile(M, [.25, .75], 0)
        i = np.where(b - a > 1e-9, b - a, np.where(M.std(0) > 0, M.std(0), 1))
        return np.maximum((a - M) / i, (M - b) / i).max(1)
    if m == "maha":
        from sklearn.covariance import LedoitWolf, MinCovDet
        try:
            return MinCovDet(random_state=0, support_fraction=.85).fit(M + np.random.default_rng(0).normal(0, 1e-3, M.shape)).mahalanobis(M) ** .5
        except Exception:
            return LedoitWolf().fit(M).mahalanobis(M) ** .5
    if m == "iforest":
        from sklearn.ensemble import IsolationForest
        return -IsolationForest(n_estimators=200, random_state=0).fit(M).score_samples(M)
    if m == "lof":
        from sklearn.neighbors import LocalOutlierFactor
        return -LocalOutlierFactor(min(20, len(M) - 1)).fit(M).negative_outlier_factor_
    if m == "ocsvm":
        from sklearn.svm import OneClassSVM
        i = np.random.default_rng(0).permutation(len(M))[:2000]
        return -OneClassSVM(nu=.05, gamma="scale").fit(M[i]).score_samples(M)
    if m == "knn_a":
        from sklearn.neighbors import NearestNeighbors
        return NearestNeighbors(n_neighbors=min(11, len(M))).fit(M).kneighbors(M)[0][:, 1:].mean(1)
    if m == "pca_a":
        from sklearn.decomposition import PCA
        p = PCA(.8 if M.shape[1] > 2 else 1).fit(M)
        return np.linalg.norm(M - p.inverse_transform(p.transform(M)), axis=1)
    if m == "hbos":
        s = np.zeros(len(M))
        for j in range(M.shape[1]):
            h, e = np.histogram(M[:, j], bins="sqrt" if len(M) < 2500 else 50, density=True)
            s += -np.log(h[np.clip(np.digitize(M[:, j], e[1:-1]), 0, len(h) - 1)] / h.max() + 1e-6)
        return s
    raise KeyError(m)


def anomalies(df, features=None, methods=None, contamination=0.03, label=None, id_col=None, dataset="", max_rows=6000) -> Analysis:
    from sklearn.decomposition import PCA
    features = [c for c in (features or default_features(df, label)) if c != label]
    methods = methods or ["mad", "maha", "iforest", "lof", "knn_a"]
    need(df, 30)
    M, names, d = matrix(df, features, max_rows)
    n = len(M)
    k = max(1, int(round(contamination * n)))
    S, F, bad = {}, {}, []
    for m in methods:
        try:
            s = np.asarray(anomaly_scores(M, m), float)
            if not np.isfinite(s).all():
                raise ValueError("NaN")
        except Exception as e:
            bad.append(f"{tr(*ANO[m])} ({type(e).__name__}: {C.short(e, 60)})")
            continue
        S[m] = pd.Series(s).rank(pct=True).to_numpy()
        fl = np.zeros(n, bool)
        fl[np.argsort(-s, kind="stable")[:k]] = True
        F[m] = fl
    if not S:
        raise DataError(tr("Nenhum método foi aplicável a estes dados.", "No method was applicable to this data."))
    votes = np.sum(list(F.values()), 0)
    score = np.mean(list(S.values()), 0)
    need_v = max(1, int(np.ceil(len(F) / 2)))
    cons = votes >= need_v
    A = Analysis("anomalias", tr("Deteção de anomalias", "Anomaly detection"), dataset, {"features": features, "methods": list(S), "contamination": contamination, "label": label}, models=list(S))
    if bad:
        A.warn(tr("Métodos não aplicados: ", "Methods not applied: ") + "; ".join(bad))
    A.kpi(tr("Casos analisados", "Cases analysed"), num(n))
    A.kpi(tr("Anomalias por consenso", "Consensus anomalies"), num(cons.sum()), tr(f"Assinaladas por pelo menos {need_v} de {len(F)} métodos.", f"Flagged by at least {need_v} of {len(F)} methods."))
    A.kpi(tr("Unânimes", "Unanimous"), num((votes == len(F)).sum()), tr("Assinaladas por todos os métodos.", "Flagged by every method."))
    A.find(tr(f"**{cons.sum()} casos** ({pct(cons.mean())}) são atípicos para a maioria dos métodos. Assinalados por todos: {(votes == len(F)).sum()}.", f"**{cons.sum()} cases** ({pct(cons.mean())}) are atypical for most methods; {(votes == len(F)).sum()} are flagged by all."))
    p = PCA(min(2, M.shape[1])).fit(M)
    Z = p.transform(M)
    Z = Z if Z.shape[1] == 2 else np.c_[Z, np.zeros(n)]
    nm, an = tr("Normal", "Normal"), tr("Anomalia (consenso)", "Anomaly (consensus)")
    A.add_fig(tr("Mapa de anomalias", "Anomaly map"), C.scatter(Z[:, 0], Z[:, 1], np.where(cons, an, nm), order=[nm, an], xl=tr("Componente principal 1", "Principal component 1"), yl=tr("Componente principal 2", "Principal component 2")),
              tr("Projeção a duas dimensões. Uma anomalia no meio da nuvem é atípica numa combinação de variáveis que este mapa não mostra.", "Two-dimensional projection. An anomaly inside the cloud is atypical in a combination not shown here."), tr(f"O mapa retém {pct(p.explained_variance_ratio_.sum(), 0)} da variação.", f"The map keeps {pct(p.explained_variance_ratio_.sum(), 0)} of the variation."))
    vc = pd.Series(votes).value_counts().sort_index()
    vc = vc[vc.index > 0]
    A.add_fig(tr("Concordância entre métodos", "Agreement between methods"), C.bars([f"{i} {tr('método(s)', 'method(s)')}" for i in vc.index], vc, x=tr("Casos assinalados", "Flagged cases"), text=[num(v) for v in vc], highlight=[j for j, i in enumerate(vc.index) if i >= need_v]), tr("Cada método tem a sua definição de «atípico». Quantos mais concordam, mais forte é a evidência.", "Each method defines “atypical” differently. The more agree, the stronger the evidence."),
              tr(f"{num(vc.get(1, 0))} casos são assinalados por um único método: evidência fraca.", f"{num(vc.get(1, 0))} cases are flagged by a single method: weak evidence."))
    Xr = make_X(d, features)
    nu, ca = split_types(Xr)
    N = Xr[nu]
    med, mad = N.median(), (1.4826 * (N - N.median()).abs().median())
    Zr = (N - med) / mad.where(mad > 1e-9, N.std()).replace(0, 1)
    rare = {c: Xr[c].map(Xr[c].value_counts(normalize=True)) for c in ca}

    def why(i):
        r = [(abs(Zr.iloc[i][c]), f"{c} {tr('muito alto', 'very high') if Zr.iloc[i][c] > 0 else tr('muito baixo', 'very low')} ({num(N.iloc[i][c], 1)}; {tr('mediana', 'median')} {num(med[c], 1)})") for c in nu if abs(Zr.iloc[i][c]) > 2.5]
        r += [(3, f"{c} = {Xr.iloc[i][c]} ({tr('raro', 'rare')}: {pct(rare[c].iloc[i])})") for c in ca if rare[c].iloc[i] < .03]
        return "; ".join(t for _, t in sorted(r, reverse=True)[:3]) or tr("combinação invulgar de valores normais", "unusual combination of normal values")
    o = np.lexsort((-score, -votes))[:30]
    T = pd.DataFrame({tr("Caso", "Case"): [d.iloc[i][id_col] if id_col else int(d.index[i]) + 1 for i in o], tr("Métodos", "Methods"): [f"{votes[i]}/{len(F)}" for i in o], tr("Pontuação", "Score"): score[o].round(3), tr("Porque é atípico", "Why it is atypical"): [why(i) for i in o]})
    A.add_tab(tr("Casos mais atípicos", "Most atypical cases"), T, tr("Pontuação = percentil médio entre métodos (1 = mais atípico). A explicação compara cada valor com a mediana, em desvios robustos.", "Score = mean percentile across methods (1 = most atypical)."))
    if len(o):
        A.find(tr(f"O caso mais atípico é **{T.iloc[0, 0]}**: {T.iloc[0, 3]}.", f"The most atypical case is **{T.iloc[0, 0]}**: {T.iloc[0, 3]}."))
    if nu and cons.any():
        dif = ((N[cons].median() - med) / mad.where(mad > 1e-9, N.std()).replace(0, 1)).sort_values(key=abs, ascending=False)
        A.add_fig(tr("O que distingue as anomalias", "What sets anomalies apart"), C.bars(dif.index[:12], dif[:12], x=tr("Diferença da mediana, em desvios robustos", "Median difference, in robust SDs")), tr("Compara a mediana das anomalias com a mediana de todos os casos.", "Compares the median of anomalies with the overall median."), tr(f"A maior diferença está em **{dif.index[0]}**.", f"The largest difference is in **{dif.index[0]}**."))
    if label:
        from sklearn.metrics import average_precision_score, roc_auc_score
        l = d[label].astype(str)
        if l.nunique() == 2:
            pos = l.value_counts().idxmin()
            y = (l == pos).to_numpy().astype(int)
            R = [{tr("Método", "Method"): tr(*ANO[m]) if m in ANO else m, "AUC ROC": roc_auc_score(y, s), "AUC PR": average_precision_score(y, s), tr("Precisão nos assinalados", "Precision among flagged"): y[f].mean(), tr("Sensibilidade", "Recall"): y[f].sum() / y.sum()} for m, s, f in [(m, S[m], F[m]) for m in S] + [(tr("Consenso (média)", "Consensus (mean)"), score, cons)] if f.any()]
            R = pd.DataFrame(R).sort_values("AUC PR", ascending=False, ignore_index=True).round(3)
            A.add_tab(tr(f"Validação com «{label}» = {pos}", f"Validation against “{label}” = {pos}"), R, tr("O rótulo não foi usado para detetar; serve só para verificar se as anomalias coincidem com ele.", "The label was not used for detection; only to check the match."))
            from sklearn.metrics import confusion_matrix
            cmx = confusion_matrix(y, cons.astype(int), labels=[0, 1])
            neg = [x for x in l.unique() if x != pos][0]
            A.add_fig(tr("Matriz de confusão: consenso contra o rótulo", "Confusion matrix: consensus vs label"), C.heat(cmx, [nm, an], [f"{label} = {neg}", f"{label} = {pos}"], fmt=0, xl=tr("Assinalado pelos métodos", "Flagged by the methods"), yl=tr("Rótulo real", "Actual label"), height=320, annotate=True),
                      tr("Compara as anomalias assinaladas por consenso com os casos realmente confirmados. A diagonal são os acertos; o rótulo não foi usado para detetar.", "Compares consensus anomalies with confirmed cases. The diagonal holds the hits; the label was not used for detection."),
                      tr(f"Das {cmx[:, 1].sum()} anomalias assinaladas, {cmx[1, 1]} são «{pos}» ({pct(cmx[1, 1] / max(cmx[:, 1].sum(), 1), 0)}); ficam por detetar {cmx[1, 0]} de {cmx[1].sum()} casos «{pos}».", f"Of {cmx[:, 1].sum()} flagged anomalies, {cmx[1, 1]} are “{pos}” ({pct(cmx[1, 1] / max(cmx[:, 1].sum(), 1), 0)}); {cmx[1, 0]} of {cmx[1].sum()} “{pos}” cases are missed."))
            b = R.iloc[0]
            A.find(tr(f"Comparando com «{label}», o melhor método é **{b.iloc[0]}** (AUC PR = {num(b['AUC PR'], 2)}; ao acaso seria {num(y.mean(), 2)}).", f"Against “{label}”, the best method is **{b.iloc[0]}** (PR AUC = {num(b['AUC PR'], 2)}; chance is {num(y.mean(), 2)})."))
            A.act(tr("Como tem casos rotulados, experimente também a classificação supervisionada: costuma ser mais eficaz do que a deteção sem rótulos.", "Since you have labels, also try supervised classification: it is usually more effective."))
    A.warn(tr(f"A percentagem esperada de anomalias ({pct(contamination)}) é uma escolha sua: cada método assinala sempre essa proporção, mesmo que não existam anomalias reais.", f"The expected anomaly share ({pct(contamination)}) is your choice: each method always flags that proportion, even if there are no real anomalies."), tr("Atípico não significa errado nem fraudulento: cada caso deve ser verificado por uma pessoa.", "Atypical does not mean wrong or fraudulent: a person should check each case."))
    A.act(tr("Comece a revisão pelos casos unânimes e registe o resultado: esses rótulos permitem treinar um classificador.", "Start reviewing unanimous cases and record the outcome: those labels let you train a classifier."))
    out = d.copy()
    out[tr("votos_anomalia", "anomaly_votes")], out[tr("pontuacao_anomalia", "anomaly_score")] = votes, score.round(4)
    A.extra = {"table": out.sort_values(tr("pontuacao_anomalia", "anomaly_score"), ascending=False)}
    return A


# ============================================================================= seleção de variáveis
def select_features(df, target, features=None, dataset="", max_rows=3000) -> Analysis:
    from sklearn import feature_selection as FS
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    from . import supervised as S
    d = df[df[target].notna()].reset_index(drop=True)
    need(d, 40)
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=42).reset_index(drop=True)
    task = S.detect_task(d[target])
    if task == "clf" and not 2 <= d[target].nunique() <= 30:
        raise DataError(tr("O alvo deve ser numérico ou ter entre 2 e 30 classes.", "The target must be numeric or have 2 to 30 classes."))
    features = [c for c in (features or default_features(d, target)) if c != target]
    X = make_X(d, features)
    X = X[[c for c in X if X[c].nunique() > 1]]
    if X.shape[1] < 2:
        raise DataError(tr("São precisas pelo menos duas variáveis.", "At least two features are needed."))
    y = d[target].to_numpy(float) if task == "reg" else pd.factorize(d[target].astype(str))[0]
    E = X.apply(lambda s: pd.Series(pd.factorize(s)[0], index=s.index, dtype=float) if s.dtype == object else s.fillna(s.median()))
    disc = np.array([X[c].dtype == object for c in X])
    mi = (FS.mutual_info_classif if task == "clf" else FS.mutual_info_regression)(E, y, discrete_features=disc, random_state=0)
    from .statistics_ import assoc
    uni = np.array([assoc(X[c], d[target] if task == "reg" else d[target].astype(str)) for c in X])
    k = "rf_c" if task == "clf" else "rf_r"
    a, b = train_test_split(np.arange(len(X)), test_size=.3, random_state=0, stratify=y if task == "clf" and np.bincount(y).min() > 3 else None)
    p = S.pipeline(k, X.iloc[a], {"n_estimators": 120}).fit(X.iloc[a], y[a])
    im = permutation_importance(p, X.iloc[b], y[b], n_repeats=5, random_state=0, scoring="balanced_accuracy" if task == "clf" else "r2").importances_mean.clip(0)
    from sklearn.linear_model import LassoCV, LogisticRegressionCV
    from core.data import preprocessor
    pr = preprocessor(X)
    Mx = pr.fit_transform(X)
    if task == "reg":
        w = np.abs(LassoCV(cv=5, random_state=0, max_iter=5000).fit(Mx, (y - y.mean()) / y.std()).coef_)
    else:
        from sklearn.linear_model import LogisticRegression
        w = np.abs(LogisticRegression(l1_ratio=1.0, solver="saga", C=.1, max_iter=1500).fit(Mx, y).coef_).max(0)
    nm = list(pr.get_feature_names_out())
    l1 = np.array([max([w[i] for i, c in enumerate(nm) if c == v or (X[v].dtype == object and c.startswith(v + "_"))] or [0]) for v in X])
    T = pd.DataFrame({"v": X.columns, "a": uni, "mi": mi, "rf": im, "l1": l1})
    rk = T[["a", "mi", "rf", "l1"]].rank(pct=True).mean(axis=1)
    T["r"] = rk
    T = T.sort_values("r", ascending=False, ignore_index=True)
    useful = T[(T[["rf", "l1"]] > [.002, 1e-6]).any(axis=1) & (T.r >= .35)]["v"].tolist()
    A = Analysis("selecao", tr("Seleção de variáveis", "Feature selection") + f": {target}", dataset, {"target": target, "features": features}, models=["mi", "lasso", k])
    A.kpi(tr("Variáveis avaliadas", "Features assessed"), str(len(T)))
    A.kpi(tr("Com contributo demonstrado", "With demonstrated value"), str(len(useful)))
    A.add_fig(tr("Ordenação por consenso", "Consensus ranking"), C.bars(T.v[:20], T.r[:20], x=tr("Percentil médio dos quatro critérios", "Mean percentile across four criteria"), highlight=[i for i, v in enumerate(T.v[:20]) if v in useful]),
              tr("Combina quatro visões: associação individual, informação mútua (capta relações não lineares), importância numa floresta aleatória e seleção por Lasso. A cinzento, sem contributo demonstrado.", "Combines four views: individual association, mutual information (captures non-linear links), random-forest importance and lasso selection. Grey = no demonstrated value."), tr(f"As mais úteis são {join([f'**{v}**' for v in T.v[:3]])}.", f"The most useful are {join([f'**{v}**' for v in T.v[:3]])}."))
    A.add_tab(tr("Critérios por variável", "Criteria by feature"), T.rename(columns={"v": tr("Variável", "Feature"), "a": tr("Associação (0-1)", "Association (0-1)"), "mi": tr("Informação mútua", "Mutual information"), "rf": tr("Importância na floresta", "Forest importance"), "l1": tr("Peso no Lasso", "Lasso weight"), "r": tr("Consenso", "Consensus")}).round(3), tr("Peso zero no Lasso: a variável não acrescenta informação às restantes num modelo linear.", "Zero lasso weight: the feature adds nothing to the others in a linear model."))
    A.find(tr(f"{len(useful)} de {len(T)} variáveis mostram contributo para prever **{target}**: {join(useful[:8]) or '—'}.", f"{len(useful)} of {len(T)} features help predict **{target}**: {join(useful[:8]) or '—'}."))
    nu, _ = split_types(X)
    if len(nu) > 1:
        Cn = X[nu].corr(method="spearman").fillna(0)
        red = [(i, j, Cn.loc[i, j]) for x, i in enumerate(nu) for j in nu[x + 1:] if abs(Cn.loc[i, j]) > .8]
        Q = np.linalg.pinv(np.corrcoef(E[nu].to_numpy().T))
        vif = pd.Series(np.diag(Q), nu).sort_values(ascending=False)
        A.add_tab(tr("Redundância (VIF)", "Redundancy (VIF)"), pd.DataFrame({tr("Variável", "Feature"): vif.index, "VIF": vif.round(2).to_numpy()}), tr("VIF > 5 indica redundância relevante; > 10, forte. Afeta a leitura dos coeficientes, menos a qualidade da previsão.", "VIF > 5 signals relevant redundancy; > 10 strong. It affects coefficient reading more than prediction."))
        if red:
            red.sort(key=lambda t: -abs(t[2]))
            A.find(tr(f"Há {len(red)} pares quase redundantes (|ρ| > 0,8), por exemplo {red[0][0]} e {red[0][1]} (ρ = {num(red[0][2], 2)}): manter um de cada par simplifica o modelo.", f"There are {len(red)} near-redundant pairs (|ρ| > 0.8), e.g. {red[0][0]} and {red[0][1]} (ρ = {num(red[0][2], 2)}): keeping one of each simplifies the model."))
    weak = [v for v in T.v if v not in useful]
    if weak:
        A.act(tr(f"Teste o modelo sem {join(weak[:6])} e compare a validação cruzada.", f"Test the model without {join(weak[:6])} and compare cross-validation."))
    A.warn(tr("Esta seleção usa os dados todos. Para uma estimativa de desempenho honesta, confirme as variáveis escolhidas num conjunto que não tenha sido usado aqui.", "This selection uses all the data. For an honest performance estimate, confirm the chosen features on data not used here."))
    A.extra = {"useful": useful}
    return A
