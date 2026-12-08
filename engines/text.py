"""Mineração de texto: frequências, temas (NMF, LDA), sentimento por léxico, agrupamento e classificação de textos."""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from core import charts as C
from core.i18n import tr
from core.result import Analysis, DataError, join, num, pct

_PT = """a à ao aos aquela aquelas aquele aqueles aquilo as às até cada com como da das de dela dele deles demais depois do dos e é ela elas ele eles em enquanto entre era eram essa essas esse esses esta está estamos estão estar estas estava este esteve estes estou eu foi fomos for fora foram fosse fui há isso isto já lhe lhes lo mas me mesmo meu meus minha minhas muita muitas muito muitos na nas nem no nos nós nossa nossas nosso nossos num numa o os ou para pela pelas pelo pelos por porque pois qual quando que quem se seja sem sempre ser será seu seus si sido sob sobre sou sua suas também te tem têm temos tenho ter teve tinha tive toda todas todo todos tu tua tudo um uma umas uns vai vão você vocês vos foi duas dois três ainda assim então aqui ali lá tão mais menos ir vou fazer feito faz disto nisto tinham"""
_EN = """a about above after again all am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other our ours out over own same she should so some such than that the their theirs them then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours"""
STOP = {"pt": set(_PT.split()), "en": set(_EN.split())}
# léxicos compactos (radicais): servem para uma primeira leitura, não substituem um modelo treinado
POS = {"pt": "excelen ótim otim bom boa bons boas bem melhor maravilh perfeit fantást fantast incrív incriv ador gost recomend satisfeit content feliz feliz simpátic simpatic atencios rápid rapid fácil facil útil util eficien eficaz clar just agradáv agradav resolvid esclarecid impecáv impecav profissional qualidade vantag barat confort seguro confianç simples depressa desconto melhori parabéns sucesso",
       "en": "excellen good great best better amaz wonderful perfect fantastic love like enjoy recommend satisf happy pleas friendly fast quick easy useful efficient effective clear fair helpful nice professional quality cheap comfort reliab awesome smooth simple improv success"}
NEG = {"pt": "péssim pessim mau má maus más mal pior horrív horriv terrív terriv detest odei insatisfeit frustr irrit triste raiva antipátic antipatic lent demor atras difícil dificil inútil inutil ineficien confus injust desagradáv desagradav erro errad falh problem avari bloque cancel recus inaceitáv inaceitav incompet car exagerad fraud engan mentir perdeu perdi reclam queix desilu decepç grave fraca fraco imenso duas_vezes ocupada",
       "en": "terribl bad worst worse horribl awful hate dislike unsatisf unhappy disappoint frustrat annoy angry rude slow delay late difficult hard useless inefficient confus unfair unpleasant error wrong fail problem broken crash cancel refus unacceptabl incompeten expensive overpriced fraud scam lie lost complain poor waste bug"}
NEGW = {"pt": {"não", "nao", "nunca", "nem", "sem", "jamais", "ninguém", "nenhum", "nenhuma"}, "en": {"not", "no", "never", "without", "nobody", "none", "don't", "doesn't", "didn't", "isn't", "wasn't", "can't", "won't"}}


def tokens(s):
    return re.findall(r"[a-zà-öø-ÿ'’-]{2,}", str(s).lower())


def detect_lang(texts) -> str:
    w = [t for s in texts[:300] for t in tokens(s)]
    return "pt" if sum(x in STOP["pt"] for x in w) >= sum(x in STOP["en"] for x in w) else "en"


def strip_acc(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def sentiment(s, lang):
    """Saldo entre −1 e 1. Uma negação nas três palavras anteriores inverte a polaridade."""
    p, n = tuple(strip_acc(x) for x in POS[lang].split()), tuple(strip_acc(x) for x in NEG[lang].split())
    exact = {"mal", "mau", "ma", "maus", "mas", "bem", "bom", "boa", "bons", "boas", "car", "like", "lie", "late", "hard", "bug", "bad", "good"}
    hit = lambda x, L: any((x == k) if k in exact and k != "car" else (x in ("caro", "cara", "caros", "caras") if k == "car" else x.startswith(k)) for k in L)
    a = b = 0
    for part in re.split(r"[.,;:!?]+|\bmas\b|\bbut\b", str(s).lower()):      # a negação não passa de uma oração para outra
        raw = tokens(part)
        for i, x in enumerate(map(strip_acc, raw)):
            v = 1 if hit(x, p) else -1 if hit(x, n) else 0
            if v and any(q in NEGW[lang] for q in raw[max(0, i - 3):i]):
                v = -v
            a += v > 0
            b += v < 0
    return (a - b) / (a + b) if a + b else 0.0


def text_mining(df, col, n_topics=None, topic_model="nmf", target=None, group=None, lang=None, extra_stop="", dataset="", max_docs=5000) -> Analysis:
    from sklearn.decomposition import NMF, LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    d = df[df[col].notna()].reset_index(drop=True)
    d = d.sample(max_docs, random_state=0).reset_index(drop=True) if len(d) > max_docs else d
    docs = d[col].astype(str).tolist()
    if len(docs) < 20:
        raise DataError(tr("São precisos pelo menos 20 textos.", "At least 20 texts are needed."))
    lang = lang or detect_lang(docs)
    stop = sorted(STOP[lang] | {t.strip().lower() for t in extra_stop.split(",") if t.strip()})
    kw = dict(tokenizer=tokens, token_pattern=None, stop_words=stop, min_df=2 if len(docs) < 200 else 3, max_df=.7, lowercase=True)
    try:
        cv = CountVectorizer(**kw)
        X = cv.fit_transform(docs)
        tv = TfidfVectorizer(sublinear_tf=True, **kw)
        V = tv.fit_transform(docs)
    except ValueError as e:
        raise DataError(tr("Não há palavras suficientes repetidas entre textos.", "Not enough words repeated across texts.")) from e
    voc = np.array(cv.get_feature_names_out())
    if len(voc) < 8:
        raise DataError(tr("Vocabulário demasiado pequeno para analisar.", "Vocabulary too small to analyse."))
    nt = np.array([len(tokens(s)) for s in docs])
    A = Analysis("texto", tr("Mineração de texto", "Text mining") + f": {col}", dataset, {"col": col, "topic_model": topic_model, "target": target, "group": group, "lang": lang}, models=["tfidf", topic_model, "lexicon"])
    A.kpi(tr("Textos", "Texts"), num(len(docs)))
    A.kpi(tr("Palavras por texto", "Words per text"), num(nt.mean(), 1))
    A.kpi(tr("Vocabulário útil", "Useful vocabulary"), num(len(voc)))
    fr = np.asarray((X > 0).sum(0)).ravel()
    o = fr.argsort()[::-1][:20]
    A.add_fig(tr("Palavras mais frequentes", "Most frequent words"), C.bars(voc[o], 100 * fr[o] / len(docs), x=tr("% dos textos que a contêm", "% of texts containing it")), tr("Excluem-se palavras sem conteúdo (artigos, preposições…).", "Function words are excluded."), tr(f"As mais presentes são {join([f'«{w}»' for w in voc[o[:3]]])}.", f"Most present: {join([f'“{w}”' for w in voc[o[:3]]])}."))
    try:
        bg = CountVectorizer(**{**kw, "ngram_range": (2, 2)})
        B = bg.fit_transform(docs)
        bf = np.asarray((B > 0).sum(0)).ravel()
        bo = bf.argsort()[::-1][:15]
        bv = bg.get_feature_names_out()
        A.add_fig(tr("Expressões de duas palavras", "Two-word expressions"), C.bars(bv[bo], bf[bo], x=tr("Textos", "Texts")), tr("Pares de palavras seguidas (sem contar as de ligação).", "Consecutive word pairs (function words skipped)."), tr(f"A mais comum é «{bv[bo[0]]}».", f"The most common is “{bv[bo[0]]}”."))
    except ValueError:
        pass
    # ------------------------------------------------ temas
    def fit(k):
        if topic_model == "lda":
            m = LatentDirichletAllocation(k, learning_method="batch", max_iter=25, random_state=0)
            W = m.fit_transform(X)
        else:
            m = NMF(k, init="nndsvda", max_iter=500, random_state=0)
            W = m.fit_transform(V)
        return W, m.components_
    oc = (X > 0).astype(float)
    D = np.asarray((oc.T @ oc).todense())

    def coherence(H, top=8):
        """Coerência NPMI média das palavras principais de cada tema."""
        s = []
        N = len(docs)
        for h in H:
            w = h.argsort()[::-1][:top]
            for i in range(1, len(w)):
                for j in range(i):
                    pij = D[w[i], w[j]] / N
                    s.append(-1 if pij == 0 else np.log(pij / (D[w[i], w[i]] * D[w[j], w[j]] / N ** 2)) / max(-np.log(pij), 1e-9))
        return float(np.mean(s))
    ks = list(range(2, min(9, len(voc) // 4 + 2, len(docs) // 8 + 1)))
    if n_topics:
        k = int(min(n_topics, len(voc) - 1))
    else:
        co = [coherence(fit(i)[1]) for i in ks]
        k = ks[int(np.argmax(co))]
        f = C.lines(ks, {tr("Coerência", "Coherence"): co}, tr("Número de temas", "Number of topics"), tr("Coerência (NPMI)", "Coherence (NPMI)"), markers=True, height=300)
        C.ref_line(f, x=k, label=f" k = {k}")
        A.add_fig(tr("Quantos temas?", "How many topics?"), f, tr("Coerência alta: as palavras principais de cada tema aparecem mesmo juntas nos textos.", "High coherence: each topic's top words really occur together."), tr(f"O máximo é com {k} temas.", f"The maximum is at {k} topics."))
    W, H = fit(k)
    th = W.argmax(1)
    none = W.sum(1) < 1e-9
    top = [[voc[i] for i in h.argsort()[::-1][:8]] for h in H]
    lab = [f"{tr('Tema', 'Topic')} {i + 1}: {', '.join(t[:3])}" for i, t in enumerate(top)]
    cnt = np.bincount(th[~none], minlength=k)
    so = cnt.argsort()[::-1]
    A.kpi(tr("Temas", "Topics"), str(k), ("NMF" if topic_model == "nmf" else "LDA") + f" · {tr('coerência', 'coherence')} {num(coherence(H), 2)}")
    A.add_fig(tr("Peso de cada tema", "Topic share"), C.bars([lab[i] for i in so], 100 * cnt[so] / len(docs), x=tr("% dos textos", "% of texts"), text=[pct(cnt[i] / len(docs), 0) for i in so]), tr("Cada texto é atribuído ao tema dominante. O nome são as três palavras mais características.", "Each text is assigned to its dominant topic, named by its three most characteristic words."), tr(f"O tema principal é «{', '.join(top[so[0]][:3])}» ({pct(cnt[so[0]] / len(docs), 0)} dos textos).", f"The main topic is “{', '.join(top[so[0]][:3])}” ({pct(cnt[so[0]] / len(docs), 0)} of texts)."))
    # ------------------------------------------------ sentimento
    se = np.array([sentiment(s, lang) for s in docs])
    cl = np.where(se > .15, tr("Positivo", "Positive"), np.where(se < -.15, tr("Negativo", "Negative"), tr("Neutro", "Neutral")))
    A.kpi(tr("Saldo de sentimento", "Net sentiment"), pct((se > .15).mean() - (se < -.15).mean(), 0), tr("% positivos − % negativos, por léxico.", "% positive − % negative, lexicon-based."))
    ex = [docs[int(np.where(th == i, W[:, i], -1).argmax())] for i in range(k)]
    T = pd.DataFrame({tr("Tema", "Topic"): [f"{i + 1}" for i in so], tr("Palavras-chave", "Keywords"): [", ".join(top[i]) for i in so], tr("Textos", "Texts"): cnt[so], tr("Sentimento médio (−1 a 1)", "Mean sentiment (−1 to 1)"): [round(float(se[th == i].mean()), 2) if (th == i).any() else np.nan for i in so], tr("Exemplo típico", "Typical example"): [C.short(ex[i], 140) for i in so]})
    A.add_tab(tr("Temas e palavras-chave", "Topics and keywords"), T)
    xt = pd.crosstab(th, cl, normalize="index").reindex(so).reindex(columns=[tr("Negativo", "Negative"), tr("Neutro", "Neutral"), tr("Positivo", "Positive")]).fillna(0)
    f = C.grouped_bars([lab[i] for i in so][::-1], {c: 100 * xt[c].to_numpy()[::-1] for c in xt}, "%", stack=True, horizontal=True, height=max(300, 120 + 36 * k))
    for tr_, c in zip(f.data, ("#dc3c3d", "#cfd5db", C.PAL[0])):
        tr_.marker.color = c
    neg = xt.iloc[:, 0]
    wi = int(neg.idxmax())
    A.add_fig(tr("Sentimento por tema", "Sentiment by topic"), f, tr("O léxico conta palavras positivas e negativas e inverte-as após uma negação. Não entende ironia.", "The lexicon counts positive and negative words, flipping them after a negation. It does not understand irony."), tr(f"O tema com mais textos negativos é «{', '.join(top[wi][:3])}» ({pct(neg.max(), 0)}).", f"The topic with most negative texts is “{', '.join(top[wi][:3])}” ({pct(neg.max(), 0)})."))
    A.find(tr(f"Os textos organizam-se em **{k} temas**; o maior é «{', '.join(top[so[0]][:3])}».", f"Texts fall into **{k} topics**; the largest is “{', '.join(top[so[0]][:3])}”."), tr(f"{pct((se > .15).mean(), 0)} dos textos são positivos e {pct((se < -.15).mean(), 0)} negativos; a maior concentração de críticas está em «{', '.join(top[wi][:3])}» ({pct(neg.max(), 0)} negativos).", f"{pct((se > .15).mean(), 0)} of texts are positive and {pct((se < -.15).mean(), 0)} negative; most criticism is in “{', '.join(top[wi][:3])}” ({pct(neg.max(), 0)} negative)."))
    A.act(tr(f"Leia primeiro os textos negativos do tema «{', '.join(top[wi][:3])}» (tabela descarregável) e identifique a causa comum.", f"Read the negative texts in “{', '.join(top[wi][:3])}” first (downloadable table) and find the common cause."))
    # ------------------------------------------------ mapa de textos
    from sklearn.decomposition import TruncatedSVD
    if V.shape[1] > 3:
        Z = TruncatedSVD(2, random_state=0).fit_transform(NMF_norm(W)) if k > 2 else TruncatedSVD(2, random_state=0).fit_transform(V)
        r = np.random.default_rng(0)
        Z = Z + r.normal(0, .015 * Z.std(0), Z.shape)
        A.add_fig(tr("Mapa dos textos", "Text map"), C.scatter(Z[:, 0], Z[:, 1], [lab[i] for i in th], order=[lab[i] for i in so], text=[C.short(s, 90) for s in docs], xl=tr("Dimensão 1", "Dimension 1"), yl=tr("Dimensão 2", "Dimension 2")), tr("Textos próximos têm mistura de temas parecida. Passe o rato para ler.", "Nearby texts have a similar topic mix. Hover to read."), tr(f"{pct((NMF_norm(W).max(1) > .6).mean(), 0)} dos textos pertencem claramente a um só tema; os restantes misturam assuntos.", f"{pct((NMF_norm(W).max(1) > .6).mean(), 0)} of texts clearly belong to one topic; the rest mix subjects."))
    if group:
        g = d[group].astype(str)
        gt = g.value_counts().index[:10]
        ms = pd.Series(se).groupby(g).mean().reindex(gt).sort_values()
        A.add_fig(tr(f"Sentimento médio por {group}", f"Mean sentiment by {group}"), C.bars(ms.index, ms, x=tr("Sentimento médio (−1 a 1)", "Mean sentiment (−1 to 1)"), colors=[C.PAL[0] if v >= 0 else "#dc3c3d" for v in ms]), tr("Média do sentimento por grupo.", "Mean sentiment per group."), tr(f"O grupo mais crítico é **{ms.index[0]}**.", f"The most critical group is **{ms.index[0]}**."))
    if target:
        _classify(A, d, docs, target, kw, se)
    A.warn(tr("O sentimento usa um léxico compacto: é indicativo. Com rótulos próprios, o classificador de texto é mais fiável.", "Sentiment uses a compact lexicon: indicative only. With your own labels, the text classifier is more reliable."), tr("Os temas são agrupamentos estatísticos de palavras; valide o nome de cada um lendo exemplos.", "Topics are statistical word groupings; validate each name by reading examples."))
    out = d.copy()
    out[tr("tema", "topic")], out[tr("sentimento_lexico", "lexicon_sentiment")] = [lab[i] for i in th], se.round(2)
    A.extra = {**A.extra, "table": out}
    return A


def NMF_norm(W):
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def _classify(A, d, docs, target, kw, se):
    from sklearn import metrics as M
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    y = d[target].map(lambda v: str(int(v)) if isinstance(v, float) and v == int(v) else str(v))
    vc = y.value_counts()
    ok = y.isin(vc[vc >= 8].index) & (y != "nan")
    if y[ok].nunique() < 2 or y[ok].nunique() > 15:
        A.warn(tr(f"«{target}» não serve como alvo: são precisas entre 2 e 15 classes com 8 ou mais textos.", f"“{target}” is not usable as a target: 2 to 15 classes with 8+ texts are needed."))
        return
    X, yy = np.array(docs, object)[ok], y[ok].to_numpy()
    # textos iguais ficam sempre na mesma partição, para não haver fuga de informação
    g = pd.factorize(pd.Series([" ".join(tokens(s)) for s in X]))[0]
    tf = {**kw, "ngram_range": (1, 2), "stop_words": None, "max_df": .9}
    mods = {tr("Regressão logística", "Logistic regression"): LogisticRegression(max_iter=1000, class_weight="balanced", C=5), "Naive Bayes": ComplementNB(), "SVM": LinearSVC(class_weight="balanced")}
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    P = {}
    for k, m in mods.items():
        try:
            P[k] = cross_val_predict(make_pipeline(TfidfVectorizer(sublinear_tf=True, **tf), m), X, yy, cv=cv, groups=g)
        except ValueError:
            continue
    if not P:
        A.warn(tr("Não foi possível validar o classificador de texto com estes dados.", "The text classifier could not be validated with this data."))
        return
    s = {k: M.f1_score(yy, p, average="macro") for k, p in P.items()}
    b = max(s, key=s.get)
    cs = sorted(set(yy))
    cm = M.confusion_matrix(yy, P[b], labels=cs)
    acc, maj = (P[b] == yy).mean(), vc.max() / ok.sum()
    A.add_fig(tr(f"Classificação automática de «{target}»", f"Automatic classification of “{target}”"), C.heat(cm, cs, cs, fmt=0, xl=tr("Prevista", "Predicted"), yl=tr("Real", "Actual"), annotate=True), tr("Validação cruzada com 5 partições; textos repetidos ficam na mesma partição. A diagonal são os acertos.", "5-fold cross-validation; repeated texts stay in the same fold. The diagonal is correct."), tr(f"{b}: acerta {pct(acc, 0)} dos textos (prever sempre a classe maior acertaria {pct(maj, 0)}).", f"{b}: {pct(acc, 0)} of texts right (always predicting the largest class would give {pct(maj, 0)})."))
    A.add_tab(tr("Classificadores de texto", "Text classifiers"), pd.DataFrame({tr("Modelo", "Model"): list(s), "F1 macro": [round(v, 3) for v in s.values()], tr("Exatidão", "Accuracy"): [pct((P[k] == yy).mean()) for k in s]}).sort_values("F1 macro", ascending=False))
    A.find(tr(f"Um classificador treinado nestes textos acerta **{pct(acc, 0)}** das vezes em «{target}» (F1 macro = {num(s[b], 2)}).", f"A classifier trained on these texts is right **{pct(acc, 0)}** of the time on “{target}” (macro F1 = {num(s[b], 2)})."))
    if acc > .98:
        A.warn(tr("Acerto quase perfeito na classificação de texto: confirme que os textos não repetem frases-modelo (como nos dados sintéticos), porque em textos reais o resultado costuma ser inferior.", "Near-perfect text classification: check that texts do not repeat template sentences (as in synthetic data); real texts usually score lower."))
    pipe = make_pipeline(TfidfVectorizer(sublinear_tf=True, **tf), LogisticRegression(max_iter=1000, class_weight="balanced", C=5)).fit(X, yy)
    v, lr = pipe[0].get_feature_names_out(), pipe[1]
    co = lr.coef_ if len(cs) > 2 else np.vstack([-lr.coef_[0], lr.coef_[0]])
    A.add_tab(tr("Palavras que identificam cada classe", "Words that identify each class"), pd.DataFrame({target: cs, tr("Palavras", "Words"): [", ".join(v[i] for i in c.argsort()[::-1][:10]) for c in co]}))
    A.models.append("textclf")
    A.extra["textclf"] = pipe
