"""Registo dos motores: permite ao agente IA (e ao assistente de escolha) executar qualquer análise com parâmetros validados."""
from __future__ import annotations

from core.data import kinds, numeric_cols
from core.i18n import tr
from core.result import Analysis, DataError

from . import learning as Q
from . import linear as LN
from . import patterns as P
from . import statistics_ as ST
from . import supervised as S
from . import temporal as T
from . import text as X
from . import unsupervised as U

c = {"type": "string", "description": "column name"}
cs = {"type": "array", "items": {"type": "string"}, "description": "column names; omit to use all suitable columns"}


def _pre(task):
    return lambda df, **k: S.run(df, task=task, **k)


# nome: (função, propriedades, obrigatórios, descrição para o agente)
R = {
    "classification": (_pre("clf"), {"target": c, "features": cs, "models": {"type": "array", "items": {"type": "string", "enum": [k for k in S.CLF if k[:3] not in ("xgb", "lgb")]}}, "metric": {"type": "string", "enum": ["roc_auc", "average_precision", "balanced_accuracy", "accuracy", "f1_macro", "neg_log_loss"]}, "balanced": {"type": "boolean"}, "tune": {"type": "boolean"}, "cost_fp": {"type": "number"}, "cost_fn": {"type": "number"}, "split": {"type": "string", "enum": ["random", "time", "group"]}, "split_col": c, "positive": {"type": "string"}}, ["target"], "Predict a category; compares models by cross-validation and evaluates on a test set."),
    "regression": (_pre("reg"), {"target": c, "features": cs, "models": {"type": "array", "items": {"type": "string", "enum": [k for k in S.REG if k[:3] not in ("xgb", "lgb")]}}, "metric": {"type": "string", "enum": ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"]}, "tune": {"type": "boolean"}, "split": {"type": "string", "enum": ["random", "time", "group"]}, "split_col": c}, ["target"], "Predict a number."),
    "linear_regression": (LN.linear, {"target": c, "features": cs, "search": {"type": "boolean"}, "crit": {"type": "string", "enum": ["bic", "aic"]}, "curves": {"type": "boolean"}}, ["target"], "Simple or multiple linear regression: equation, which variable most influences the target (dominance analysis), best equation by stepwise selection validated by cross-validation."),
    "influence_map": (LN.influence, {"features": cs, "method": {"type": "string", "enum": ["spearman", "pearson"]}}, [], "Network of direct influences between numeric variables (partial correlations): which variable is most central, direct vs indirect links."),
    "explanatory_regression": (ST.inference, {"target": c, "features": cs, "family": {"type": "string", "enum": ["auto", "ols", "logit", "poisson", "negbin"]}}, ["target"], "Coefficients with p-values and confidence intervals."),
    "explore": (ST.explore, {"target": c}, [], "Exploratory analysis, data quality, associations."),
    "feature_selection": (U.select_features, {"target": c, "features": cs}, ["target"], "Rank features by consensus of four criteria."),
    "clustering": (U.clusters, {"features": cs, "algo": {"type": "string", "enum": list(U.CLU)}, "k": {"type": "integer"}}, [], "Discover segments."),
    "dimension_reduction": (U.dimension, {"features": cs, "method": {"type": "string", "enum": list(U.DIM)}, "n": {"type": "integer"}, "color": c}, [], "PCA, factor analysis, MCA, t-SNE and others."),
    "anomaly_detection": (U.anomalies, {"features": cs, "methods": {"type": "array", "items": {"type": "string", "enum": list(U.ANO)}}, "contamination": {"type": "number"}, "label": c, "id_col": c}, [], "Find atypical cases by consensus."),
    "association_rules": (P.association, {"tid": c, "item": c, "algo": {"type": "string", "enum": ["fpgrowth", "apriori"]}, "minsup": {"type": "number"}, "minconf": {"type": "number"}, "minlift": {"type": "number"}, "maxlen": {"type": "integer"}}, ["tid", "item"], "Market basket rules; tid is the transaction column."),
    "sequential_patterns": (P.sequences, {"cust": c, "time": c, "item": c, "minsup": {"type": "number"}, "maxlen": {"type": "integer"}}, ["cust", "time", "item"], "Ordered purchase patterns."),
    "rfm": (P.rfm, {"cust": c, "date": c, "value": c, "order": c}, ["cust", "date", "value"], "RFM segments, cohorts and Pareto."),
    "recommender": (P.recommend, {"user": c, "item": c, "rating": c, "algo": {"type": "string", "enum": list(P.REC)}, "target_user": {"type": "string"}}, ["user", "item", "rating"], "Collaborative filtering."),
    "network": (P.network, {"src": c, "dst": c, "weight": c, "directed": {"type": "boolean"}}, ["src", "dst"], "Centrality and communities."),
    "time_series": (T.series, {"date": c, "value": c, "freq": {"type": "string", "enum": list(T.FREQ)}, "agg": {"type": "string", "enum": ["sum", "mean"]}, "horizon": {"type": "integer"}}, ["date", "value"], "Decomposition, backtesting and forecast."),
    "survival": (T.survival, {"time": c, "event": c, "group": c, "covariates": cs}, ["time", "event"], "Kaplan-Meier, log-rank, Weibull, Cox."),
    "text_mining": (X.text_mining, {"col": c, "n_topics": {"type": "integer"}, "topic_model": {"type": "string", "enum": ["nmf", "lda"]}, "target": c, "group": c}, ["col"], "Topics, sentiment, text classification."),
    "hypothesis_test": (ST.hypothesis, {"a": c, "b": c, "alpha": {"type": "number"}}, ["a", "b"], "Chooses and runs the right test for two columns."),
    "causal_effect": (ST.causal, {"treatment": c, "outcome": c, "confounders": cs}, ["treatment", "outcome", "confounders"], "Adjusted treatment effect from observational data."),
    "diff_in_diff": (ST.diff_in_diff, {"outcome": c, "group": c, "post": c, "time": c, "unit": c}, ["outcome", "group", "post"], "Difference-in-differences."),
    "semi_supervised": (Q.semi, {"target": c, "features": cs}, ["target"], "Use unlabelled cases."),
}
COLKEYS = {"target", "features", "split_col", "color", "label", "id_col", "tid", "item", "cust", "time", "date", "value", "order", "user", "rating", "src", "dst", "weight", "event", "group", "covariates", "col", "a", "b", "treatment", "outcome", "confounders", "post", "unit"}


def execute(df, name: str, params: dict, dataset="") -> Analysis:
    if name not in R:
        raise DataError(tr(f"Análise desconhecida: {name}", f"Unknown analysis: {name}"))
    fn, props, req, _ = R[name]
    p = {k: v for k, v in (params or {}).items() if k in props and v not in (None, "", [])}
    for k in req:
        if k not in p:
            raise DataError(tr(f"Falta o parâmetro {k}.", f"Missing parameter {k}."))
    for k, v in p.items():
        if k in COLKEYS:
            bad = [i for i in (v if isinstance(v, list) else [v]) if i not in df.columns]
            if bad:
                raise DataError(tr(f"Colunas inexistentes: {bad}. Disponíveis: {list(df.columns)}", f"Unknown columns: {bad}. Available: {list(df.columns)}"))
    return fn(df, dataset=dataset, **p)


def suggest(df, goal: str) -> list[tuple[str, str]]:
    """Assistente de escolha sem IA: página recomendada e motivo, a partir do objetivo e da estrutura dos dados."""
    k = kinds(df)
    n = {t: [c_ for c_ in df if k[c_] == t] for t in ("num", "cat", "bin", "date", "text", "id")}
    nn, out = numeric_cols(df), []
    small = len(df) < 500
    if goal == "prever":
        if n["bin"] or n["cat"]:
            out.append(("classificacao", tr(f"Para prever uma categoria (candidatas: {', '.join((n['bin'] + n['cat'])[:4])}). " + ("Com poucos dados, comece por regressão logística, LDA e floresta aleatória." if small else "Compare regressão logística, floresta aleatória e gradient boosting."), f"To predict a category (candidates: {', '.join((n['bin'] + n['cat'])[:4])}). " + ("With little data start with logistic, LDA and random forest." if small else "Compare logistic regression, random forest and gradient boosting."))))
        if n["num"]:
            out.append(("regressao", tr(f"Para prever um número (candidatas: {', '.join(n['num'][:4])}).", f"To predict a number (candidates: {', '.join(n['num'][:4])}).")))
        if n["date"] and nn:
            out.append(("series", tr(f"Há uma data ({n['date'][0]}): para prever os próximos períodos use séries temporais.", f"There is a date ({n['date'][0]}): use time series to forecast.")))
    elif goal == "explicar":
        if n["num"]:
            out.append(("regressao-linear", tr(f"Equação linear para um valor numérico (por exemplo {n['num'][-1]}) e que variável mais o influencia.", f"Linear equation for a number (e.g. {n['num'][-1]}) and which variable most influences it.")))
        if len(nn) >= 3:
            out.append(("influencias", tr("Que variável influencia mais as restantes, separando ligações diretas e indiretas.", "Which variable most influences the others, separating direct and indirect links.")))
        out += [("regressao-explicativa", tr("Efeito de cada variável, com valor p e intervalo de confiança.", "Effect of each variable with p-value and confidence interval.")), ("testes", tr("Comparar grupos ou testar a relação entre duas variáveis.", "Compare groups or test the link between two variables.")), ("causal", tr("Se quer saber se uma ação provocou o resultado.", "If you want to know whether an action caused the result."))]
    elif goal == "grupos":
        out += [("clusters", tr("Descobrir segmentos. " + ("Há categóricas: experimente também K-Prototypes." if n["cat"] else "K-Means é um bom começo; compare com HDBSCAN."), "Discover segments. " + ("There are categorical columns: also try K-Prototypes." if n["cat"] else "K-Means is a good start; compare with HDBSCAN."))), ("dimensao", tr(f"Ver os {df.shape[1]} atributos num mapa de duas dimensões.", f"See the {df.shape[1]} attributes on a 2-D map."))]
    elif goal == "padroes":
        rep = [c_ for c_ in n["cat"] if df[c_].nunique() > 1]
        if len(rep) >= 2:
            out.append(("associacao", tr(f"Colunas repetidas como {rep[0]} e {rep[1]} podem formar transações e itens.", f"Repeated columns such as {rep[0]} and {rep[1]} may form transactions and items.")))
            out.append(("redes", tr("Se duas colunas representam uma ligação (origem e destino).", "If two columns represent a link (source and target).")))
            out.append(("recomendacao", tr("Se houver utilizador, item e avaliação.", "If there is a user, an item and a rating.")))
        if n["date"] and n["cat"] and nn:
            out.append(("rfm", tr("Há data, cliente e valor: segmente por recência, frequência e valor.", "There is date, customer and value: segment by RFM.")))
        if n["text"]:
            out.append(("texto", tr(f"{n['text'][0]} é texto livre: extraia temas e sentimento.", f"{n['text'][0]} is free text: extract topics and sentiment.")))
        if not out:
            out.append(("clusters", tr("Os dados não têm formato de transações; comece por segmentar.", "The data is not transactional; start by clustering.")))
    elif goal == "atipicos":
        out.append(("anomalias", tr("Combina vários métodos e assinala os casos em que a maioria concorda.", "Combines several methods and flags cases most agree on.")))
    elif goal == "tempo":
        if n["date"]:
            out.append(("series", tr(f"Use {n['date'][0]} como data.", f"Use {n['date'][0]} as date.")))
        out.append(("sobrevivencia", tr("Se a pergunta é «quanto tempo até…?» (cancelar, avariar, sair).", "If the question is “how long until…?”.")))
    return out
