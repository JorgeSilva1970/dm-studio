"""Classificação e regressão: comparação por validação cruzada, avaliação em teste independente, diagnóstico e explicação.

Regras de rigor aplicadas sempre:
  - imputação, normalização e codificação vivem dentro da pipeline (estimadas só no treino de cada partição);
  - o modelo é escolhido pela validação cruzada no treino; o conjunto de teste só é usado uma vez, no fim;
  - o limiar de decisão é escolhido em previsões fora da amostra do treino, nunca no teste;
  - há sempre um modelo de referência (baseline).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from core import charts as C
from core.data import default_features, kind, make_X, need, preprocessor, split_types
from core.i18n import tr
from core.result import Analysis, DataError, join, num, pct

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

# complexidade 1 (simples, transparente) a 5 (caixa negra): usada para recomendar o modelo mais simples dentro do erro
CLF = {
    "dummy_c": ("Referência (classe maioritária)", "Baseline (majority class)", 0), "logreg": ("Regressão logística", "Logistic regression", 1), "lda": ("Análise discriminante linear (LDA)", "Linear discriminant analysis (LDA)", 1),
    "qda": ("Análise discriminante quadrática (QDA)", "Quadratic discriminant analysis (QDA)", 2), "nb": ("Naive Bayes gaussiano", "Gaussian naive Bayes", 1), "knn_c": ("k vizinhos mais próximos (k-NN)", "k-nearest neighbours (k-NN)", 2),
    "tree_c": ("Árvore de decisão (CART)", "Decision tree (CART)", 1), "svm_lin": ("SVM linear", "Linear SVM", 2), "svm_rbf": ("SVM com kernel RBF", "RBF-kernel SVM", 4), "bag_c": ("Bagging de árvores", "Bagged trees", 3),
    "rf_c": ("Floresta aleatória", "Random forest", 3), "et_c": ("Extra Trees", "Extra trees", 3), "ada_c": ("AdaBoost", "AdaBoost", 3), "gb_c": ("Gradient Boosting", "Gradient boosting", 4), "hgb_c": ("Histogram Gradient Boosting", "Histogram gradient boosting", 4),
    "gp_c": ("Processo gaussiano", "Gaussian process", 4), "mlp_c": ("Rede neuronal (MLP)", "Neural network (MLP)", 5), "vote_c": ("Votação (logística + floresta + boosting)", "Voting (logistic + forest + boosting)", 5), "stack_c": ("Stacking (logística + floresta + boosting)", "Stacking (logistic + forest + boosting)", 5),
    "xgb_c": ("XGBoost", "XGBoost", 4), "lgbm_c": ("LightGBM", "LightGBM", 4),
}
REG = {
    "dummy_r": ("Referência (média)", "Baseline (mean)", 0), "ols": ("Regressão linear (OLS)", "Linear regression (OLS)", 1), "ridge": ("Ridge (L2)", "Ridge (L2)", 1), "lasso": ("Lasso (L1)", "Lasso (L1)", 1), "enet": ("Elastic Net", "Elastic net", 1),
    "bayes_r": ("Ridge bayesiana", "Bayesian ridge", 1), "huber": ("Huber (robusta)", "Huber (robust)", 1), "quant": ("Regressão quantílica (mediana)", "Quantile regression (median)", 1), "poly": ("Polinomial (grau 2) com Ridge", "Polynomial (degree 2) with ridge", 2),
    "pls": ("Mínimos quadrados parciais (PLS)", "Partial least squares (PLS)", 2), "spline": ("Aditivo com splines (tipo GAM)", "Additive splines (GAM-like)", 2), "knn_r": ("k vizinhos mais próximos (k-NN)", "k-nearest neighbours (k-NN)", 2),
    "tree_r": ("Árvore de regressão (CART)", "Regression tree (CART)", 1), "svr": ("SVR com kernel RBF", "RBF-kernel SVR", 4), "bag_r": ("Bagging de árvores", "Bagged trees", 3), "rf_r": ("Floresta aleatória", "Random forest", 3), "et_r": ("Extra Trees", "Extra trees", 3),
    "ada_r": ("AdaBoost", "AdaBoost", 3), "gb_r": ("Gradient Boosting", "Gradient boosting", 4), "hgb_r": ("Histogram Gradient Boosting", "Histogram gradient boosting", 4), "gp_r": ("Processo gaussiano", "Gaussian process", 4),
    "mlp_r": ("Rede neuronal (MLP)", "Neural network (MLP)", 5), "vote_r": ("Média de modelos (Ridge + floresta + boosting)", "Model average (ridge + forest + boosting)", 5), "stack_r": ("Stacking (Ridge + floresta + boosting)", "Stacking (ridge + forest + boosting)", 5),
    "xgb_r": ("XGBoost", "XGBoost", 4), "lgbm_r": ("LightGBM", "LightGBM", 4),
}
DEFAULT = {"clf": ["dummy_c", "logreg", "nb", "tree_c", "rf_c", "hgb_c"], "reg": ["dummy_r", "ols", "lasso", "tree_r", "rf_r", "hgb_r"]}
TARGET_SCALED = {"svr", "mlp_r", "huber", "quant", "enet"}
SLOW = {"gp_c", "gp_r", "svm_rbf", "svr", "stack_c", "stack_r", "vote_c", "vote_r", "mlp_c", "mlp_r", "quant"}

# hiperparâmetros ajustáveis na interface: nome -> (rótulo PT, EN, tipo, omissão, mín, máx)
PARAMS = {
    "logreg": {"C": ("C (inverso da regularização)", "C (inverse regularisation)", float, 1.0, 0.001, 100.0)},
    "knn_c": {"n_neighbors": ("k vizinhos", "k neighbours", int, 15, 1, 100)}, "knn_r": {"n_neighbors": ("k vizinhos", "k neighbours", int, 10, 1, 100)},
    "tree_c": {"max_depth": ("Profundidade máxima", "Max depth", int, 4, 1, 20), "min_samples_leaf": ("Mínimo por folha", "Min per leaf", int, 10, 1, 500)},
    "tree_r": {"max_depth": ("Profundidade máxima", "Max depth", int, 5, 1, 20), "min_samples_leaf": ("Mínimo por folha", "Min per leaf", int, 10, 1, 500)},
    "svm_rbf": {"C": ("C", "C", float, 1.0, 0.01, 100.0)}, "svr": {"C": ("C", "C", float, 1.0, 0.01, 100.0)},
    "rf_c": {"n_estimators": ("Número de árvores", "Number of trees", int, 150, 10, 500), "min_samples_leaf": ("Mínimo por folha", "Min per leaf", int, 3, 1, 200)},
    "rf_r": {"n_estimators": ("Número de árvores", "Number of trees", int, 150, 10, 500), "min_samples_leaf": ("Mínimo por folha", "Min per leaf", int, 3, 1, 200)},
    "gb_c": {"n_estimators": ("Número de árvores", "Number of trees", int, 100, 10, 500), "learning_rate": ("Taxa de aprendizagem", "Learning rate", float, 0.1, 0.005, 1.0), "max_depth": ("Profundidade", "Depth", int, 3, 1, 8)},
    "gb_r": {"n_estimators": ("Número de árvores", "Number of trees", int, 150, 10, 500), "learning_rate": ("Taxa de aprendizagem", "Learning rate", float, 0.1, 0.005, 1.0), "max_depth": ("Profundidade", "Depth", int, 3, 1, 8)},
    "hgb_c": {"max_iter": ("Número de árvores", "Number of trees", int, 100, 10, 500), "learning_rate": ("Taxa de aprendizagem", "Learning rate", float, 0.08, 0.005, 1.0)},
    "hgb_r": {"max_iter": ("Número de árvores", "Number of trees", int, 120, 10, 500), "learning_rate": ("Taxa de aprendizagem", "Learning rate", float, 0.08, 0.005, 1.0)},
    "ridge": {"alpha": ("α (penalização)", "α (penalty)", float, 1.0, 0.0001, 1000.0)}, "pls": {"n_components": ("Componentes", "Components", int, 3, 1, 20)},
}
GRIDS = {
    "logreg": {"C": [.01, .03, .1, .3, 1, 3, 10]}, "knn_c": {"n_neighbors": [3, 5, 9, 15, 25, 41], "weights": ["uniform", "distance"]}, "knn_r": {"n_neighbors": [3, 5, 9, 15, 25], "weights": ["uniform", "distance"]},
    "tree_c": {"max_depth": [2, 3, 4, 6, 8, None], "min_samples_leaf": [3, 10, 25, 50]}, "tree_r": {"max_depth": [3, 4, 6, 8, None], "min_samples_leaf": [3, 10, 25, 50]},
    "svm_rbf": {"C": [.1, 1, 10, 50], "gamma": ["scale", .01, .05, .2]}, "svr": {"C": [.3, 1, 10, 50], "gamma": ["scale", .01, .05, .2]},
    "rf_c": {"min_samples_leaf": [1, 3, 8, 20], "max_features": ["sqrt", .4, .8]}, "rf_r": {"min_samples_leaf": [1, 3, 8, 20], "max_features": ["sqrt", .4, .8, 1.0]}, "et_c": {"min_samples_leaf": [1, 3, 8, 20]}, "et_r": {"min_samples_leaf": [1, 3, 8, 20]},
    "gb_c": {"n_estimators": [60, 120, 250], "learning_rate": [.03, .08, .15], "max_depth": [2, 3, 4]}, "gb_r": {"n_estimators": [60, 120, 250], "learning_rate": [.03, .08, .15], "max_depth": [2, 3, 4]},
    "hgb_c": {"max_iter": [60, 120, 250], "learning_rate": [.03, .08, .15], "max_leaf_nodes": [7, 15, 31], "l2_regularization": [0, 1, 10]}, "hgb_r": {"max_iter": [60, 120, 250], "learning_rate": [.03, .08, .15], "max_leaf_nodes": [7, 15, 31], "l2_regularization": [0, 1, 10]},
    "ridge": {"alpha": [.01, .1, 1, 10, 100]}, "mlp_c": {"alpha": [.1, 1, 10], "hidden_layer_sizes": [(16,), (32,), (32, 16)]}, "mlp_r": {"alpha": [.1, 1, 10], "hidden_layer_sizes": [(16,), (32,), (32, 16)]},
}

METRICS = {
    "roc_auc": ("AUC ROC", "ROC AUC"), "average_precision": ("Precisão média (AUC PR)", "Average precision (PR AUC)"), "balanced_accuracy": ("Exatidão equilibrada", "Balanced accuracy"), "accuracy": ("Exatidão", "Accuracy"),
    "f1_macro": ("F1 macro", "Macro F1"), "neg_log_loss": ("Log loss (negativa)", "Log loss (negative)"), "r2": ("R²", "R²"), "neg_root_mean_squared_error": ("RMSE (negativo)", "RMSE (negative)"), "neg_mean_absolute_error": ("MAE (negativo)", "MAE (negative)"),
}


def name(k: str) -> str:
    d = CLF.get(k) or REG.get(k)
    return tr(d[0], d[1]) if d else k


def available(task: str) -> list[str]:
    import importlib.util as u
    d = CLF if task == "clf" else REG
    return [k for k in d if not (k.startswith("xgb") and not u.find_spec("xgboost")) and not (k.startswith("lgbm") and not u.find_spec("lightgbm"))]


def estimator(k: str, p: dict | None = None, balanced=False, n=1000, nfeat=10):
    """Devolve o estimador (sem pré-processamento)."""
    from sklearn import discriminant_analysis as DA
    from sklearn import ensemble as E
    from sklearn import linear_model as LM
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, SplineTransformer
    from sklearn.svm import SVC, SVR
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    cw = {"class_weight": "balanced"} if balanced else {}
    rs = {"random_state": 42}
    q = {a: v[3] for a, v in PARAMS.get(k, {}).items()}
    q.update(p or {})
    if "n_neighbors" in q:
        q["n_neighbors"] = min(q["n_neighbors"], max(1, int(n * 0.6)))
    if k == "pls":
        q["n_components"] = min(q["n_components"], nfeat)
    mk = {
        "dummy_c": lambda: DummyClassifier(strategy="prior"), "logreg": lambda: LM.LogisticRegression(max_iter=2000, **cw, **q), "lda": lambda: DA.LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "qda": lambda: DA.QuadraticDiscriminantAnalysis(reg_param=0.1), "nb": lambda: GaussianNB(var_smoothing=1e-3), "knn_c": lambda: KNeighborsClassifier(**q), "tree_c": lambda: DecisionTreeClassifier(**cw, **rs, **q),
        "svm_lin": lambda: CalibratedClassifierCV(SVC(kernel="linear", **cw), cv=3, ensemble=False), "svm_rbf": lambda: CalibratedClassifierCV(SVC(**cw, **q), cv=3, ensemble=False), "bag_c": lambda: E.BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=2, **cw), n_estimators=60, **rs),
        "rf_c": lambda: E.RandomForestClassifier(**cw, **rs, **q), "et_c": lambda: E.ExtraTreesClassifier(150, min_samples_leaf=3, **cw, **rs), "ada_c": lambda: E.AdaBoostClassifier(n_estimators=100, learning_rate=0.5, **rs),
        "gb_c": lambda: E.GradientBoostingClassifier(**rs, **q), "hgb_c": lambda: E.HistGradientBoostingClassifier(max_leaf_nodes=q.pop("max_leaf_nodes", 15), **cw, **rs, **q),
        "dummy_r": lambda: DummyRegressor(), "ols": lambda: LM.LinearRegression(), "ridge": lambda: LM.Ridge(**q), "lasso": lambda: LM.LassoCV(cv=5, max_iter=5000, **rs), "enet": lambda: LM.ElasticNetCV(l1_ratio=[.2, .5, .8], cv=5, max_iter=5000, **rs),
        "bayes_r": lambda: LM.BayesianRidge(), "huber": lambda: LM.HuberRegressor(max_iter=1000), "quant": lambda: LM.QuantileRegressor(alpha=0.0, solver="highs"), "poly": lambda: make_pipeline(PolynomialFeatures(2, include_bias=False), LM.RidgeCV(np.logspace(-2, 3, 8))),
        "spline": lambda: make_pipeline(SplineTransformer(n_knots=6, degree=3), LM.RidgeCV(np.logspace(-3, 3, 10))), "knn_r": lambda: KNeighborsRegressor(**q), "tree_r": lambda: DecisionTreeRegressor(**rs, **q), "svr": lambda: SVR(**q),
        "bag_r": lambda: E.BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=2), n_estimators=60, **rs), "rf_r": lambda: E.RandomForestRegressor(**rs, **q), "et_r": lambda: E.ExtraTreesRegressor(150, min_samples_leaf=3, **rs),
        "ada_r": lambda: E.AdaBoostRegressor(n_estimators=80, **rs), "gb_r": lambda: E.GradientBoostingRegressor(**rs, **q), "hgb_r": lambda: E.HistGradientBoostingRegressor(max_leaf_nodes=q.pop("max_leaf_nodes", 15), **rs, **q),
    }
    if k in mk:
        return mk[k]()
    if k in ("mlp_c", "mlp_r"):
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        kw = dict(hidden_layer_sizes=(32, 16), alpha=1.0, random_state=42, **({"solver": "lbfgs", "max_iter": 500} if n <= 3000 else {"early_stopping": True, "max_iter": 200}))
        kw.update(q)
        return (MLPClassifier if k == "mlp_c" else MLPRegressor)(**kw)
    if k == "pls":
        from sklearn.cross_decomposition import PLSRegression
        return PLSRegression(**q)
    if k in ("gp_c", "gp_r"):
        from sklearn import gaussian_process as GP
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        ker = ConstantKernel(1.0) * RBF(np.sqrt(nfeat))
        return GP.GaussianProcessClassifier(ker, **rs) if k == "gp_c" else GP.GaussianProcessRegressor(ker + WhiteKernel(0.3), normalize_y=True, **rs)
    if k in ("vote_c", "stack_c"):
        b = [("a", LM.LogisticRegression(max_iter=2000, **cw)), ("b", E.RandomForestClassifier(100, min_samples_leaf=3, **cw, **rs)), ("c", E.HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, **cw, **rs))]
        return E.VotingClassifier(b, voting="soft") if k == "vote_c" else E.StackingClassifier(b, LM.LogisticRegression(max_iter=2000, **cw), cv=3)
    if k in ("vote_r", "stack_r"):
        b = [("a", LM.Ridge()), ("b", E.RandomForestRegressor(100, min_samples_leaf=3, **rs)), ("c", E.HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15, **rs))]
        return E.VotingRegressor(b) if k == "vote_r" else E.StackingRegressor(b, LM.RidgeCV(), cv=3)
    if k.startswith("xgb"):
        import xgboost as x
        return (x.XGBClassifier if k == "xgb_c" else x.XGBRegressor)(n_estimators=150, max_depth=4, learning_rate=0.08, n_jobs=1, random_state=42)
    if k.startswith("lgbm"):
        import lightgbm as x
        return (x.LGBMClassifier if k == "lgbm_c" else x.LGBMRegressor)(n_estimators=150, num_leaves=15, learning_rate=0.08, n_jobs=1, verbose=-1, random_state=42)
    raise KeyError(k)


def pipeline(k, X, p=None, balanced=False):
    """Pré-processamento + modelo. Na regressão, SVR e MLP recebem também o alvo padronizado."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    prep = preprocessor(X)
    nf = prep.fit_transform(X.head(500)).shape[1]
    e = estimator(k, p, balanced, len(X), nf)
    if k in TARGET_SCALED:
        e = TransformedTargetRegressor(e, transformer=StandardScaler())
    return Pipeline([("prep", prep), ("model", e)])


def core_model(pipe):
    m = pipe.named_steps["model"]
    return getattr(m, "regressor_", m)


def detect_task(s: pd.Series) -> str:
    k = kind(s)
    return "reg" if k == "num" and s.nunique() > 10 else "clf"


def leakage_check(X, y, task) -> list[str]:
    """Procura variáveis que, sozinhas, quase determinam o alvo (sinal clássico de fuga de informação)."""
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    out = []
    for c in X:
        v = X[c].astype("category").cat.codes if X[c].dtype == object else X[c].fillna(X[c].median())
        m = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5) if task == "clf" else DecisionTreeRegressor(max_depth=6, min_samples_leaf=5)
        try:
            s = cross_val_score(m, v.to_numpy(float).reshape(-1, 1), y, cv=3, scoring="balanced_accuracy" if task == "clf" else "r2").mean()
        except Exception:
            continue
        if s > 0.97:
            out.append(c)
    return out


def make_split(df, X, y, task, how="random", col=None, test_size=0.25):
    """Separação treino/teste e objeto de validação cruzada coerente com a estrutura dos dados."""
    from sklearn import model_selection as MS
    n = len(X)
    if how == "time":
        if not col:
            raise DataError(tr("Escolha a coluna temporal.", "Choose the time column."))
        o = np.argsort(df[col].to_numpy(), kind="stable")
        k = int(n * (1 - test_size))
        return o[:k], o[k:], "time", None
    if how == "group":
        if not col:
            raise DataError(tr("Escolha a coluna do grupo.", "Choose the group column."))
        g = df[col].astype(str).to_numpy()
        a, b = next(MS.GroupShuffleSplit(1, test_size=test_size, random_state=42).split(X, y, g))
        return a, b, "group", g
    a, b = MS.train_test_split(np.arange(n), test_size=test_size, random_state=42, stratify=y if task == "clf" else None)
    return a, b, "random", None


def _cv(task, kind_, folds, y, groups=None):
    from sklearn import model_selection as MS
    if kind_ == "time":
        return MS.TimeSeriesSplit(folds)
    if kind_ == "group":
        return (MS.StratifiedGroupKFold if task == "clf" else MS.GroupKFold)(folds)
    if task == "clf":
        return MS.StratifiedKFold(folds, shuffle=True, random_state=42)
    return MS.KFold(folds, shuffle=True, random_state=42)


def _boot(fn, y, p, n=300):
    r = np.random.default_rng(42)
    v = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        try:
            v.append(fn(y[i], p[i]))
        except ValueError:
            pass
    v = np.array([x for x in v if np.isfinite(x)])
    return (np.quantile(v, .025), np.quantile(v, .975)) if len(v) > 20 else (np.nan, np.nan)


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def _proba(m, X):
    return np.asarray(m.predict_proba(X))


def pdp(pred, X: pd.DataFrame, col: str, grid=14):
    """Dependência parcial calculada por substituição direta do valor da variável."""
    X = X.sample(min(250, len(X)), random_state=0)
    if X[col].dtype == object:
        g = list(X[col].value_counts().index[:12])
    else:
        v = X[col].dropna()
        g = np.unique(v) if v.nunique() <= grid else np.unique(np.quantile(v, np.linspace(.03, .97, grid)))
    out = []
    for x in g:
        Z = X.copy()
        Z[col] = x
        out.append(np.mean(pred(Z)))
    return list(g), np.array(out)


def importance(pipe, X, y, scoring, n=600):
    from sklearn.inspection import permutation_importance
    i = np.random.default_rng(0).permutation(len(X))[:n]
    r = permutation_importance(pipe, X.iloc[i], y[i], scoring=scoring, n_repeats=6, random_state=0)
    return pd.DataFrame({"var": X.columns, "imp": r.importances_mean, "sd": r.importances_std}).sort_values("imp", ascending=False, ignore_index=True)


def tree_figure(model, names, classes=None, max_depth=3):
    """Desenha a árvore de decisão como linhas e caixas de texto."""
    import plotly.graph_objects as go
    t = model.tree_
    pos, txt, ed = {}, {}, []
    leaf = [0]

    def walk(i, d):
        if t.children_left[i] == -1 or d == max_depth:
            x = leaf[0]
            leaf[0] += 1
        else:
            l, r = t.children_left[i], t.children_right[i]
            x = (walk(l, d + 1) + walk(r, d + 1)) / 2
            ed.extend([(i, l, tr("sim", "yes")), (i, r, tr("não", "no"))])
        v = t.value[i][0]
        if classes is not None:
            res = f"{C.short(classes[int(np.argmax(v))], 16)} ({pct(v.max() / v.sum(), 0)})"
        else:
            res = f"ŷ = {num(v[0], 1)}"
        cond = "" if t.children_left[i] == -1 or d == max_depth else f"<b>{C.short(names[t.feature[i]], 22)} ≤ {num(t.threshold[i], 2)}</b><br>"
        pos[i], txt[i] = (x, -d), f"{cond}{res}<br>n = {t.n_node_samples[i]}"
        return x
    walk(0, 0)
    f = go.Figure()
    for a, b, lab in ed:
        f.add_scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1] - .2, pos[b][1] + .2], mode="lines", line=dict(color=C.MUTE, width=1.4), hoverinfo="skip", showlegend=False)
    if ed:
        f.add_scatter(x=[(pos[a][0] + pos[b][0]) / 2 for a, b, _ in ed], y=[(pos[a][1] + pos[b][1]) / 2 for a, b, _ in ed], text=[e[2] for e in ed], mode="text", textfont=dict(size=10, color=C.INK2), hoverinfo="skip", showlegend=False)
    f.add_scatter(x=[pos[i][0] for i in pos], y=[pos[i][1] for i in pos], text=[txt[i] for i in pos], mode="text", textfont=dict(size=11, color=C.INK), hoverinfo="skip", showlegend=False)
    C.style(f, "", "", 150 + 110 * (1 + max(-p[1] for p in pos.values())))
    f.update_xaxes(visible=False, range=[-.6, leaf[0] - .4])
    f.update_yaxes(visible=False, range=[min(p[1] for p in pos.values()) - .4, .4])
    return f


def run(df: pd.DataFrame, target: str, features: list[str] | None = None, task: str | None = None, models: list[str] | None = None, metric: str | None = None, folds: int = 5, test_size: float = 0.25,
        split: str = "random", split_col: str | None = None, balanced: bool = False, tune: bool = False, params: dict | None = None, positive: str | None = None, cost_fp: float = 1.0, cost_fn: float = 1.0,
        max_rows: int = 3000, dataset: str = "", progress=None) -> Analysis:
    from sklearn import metrics as M
    from sklearn import model_selection as MS
    d = df[df[target].notna()].reset_index(drop=True)
    need(d, 30)
    n_all = len(d)
    if len(d) > max_rows:
        d = (d.sort_values(split_col).tail(max_rows) if split == "time" and split_col else d.sample(max_rows, random_state=42)).reset_index(drop=True)
    task = task or detect_task(d[target])
    feats = [c for c in (features or default_features(d, target)) if c != target and not (split == "group" and c == split_col)]
    X = make_X(d, feats)
    X = X[[c for c in X if X[c].nunique(dropna=True) > 1]]
    if X.shape[1] == 0:
        raise DataError(tr("Nenhuma variável explicativa com variação.", "No feature with variation."))
    if task == "reg":
        if not pd.api.types.is_numeric_dtype(d[target]):
            raise DataError(tr(f"{target} não é numérica: use classificação.", f"{target} is not numeric: use classification."))
        y = d[target].to_numpy(float)
        classes = None
    else:
        lab = d[target].map(lambda v: str(int(v)) if isinstance(v, (float, np.floating)) and v == int(v) else str(v)).to_numpy(object)
        vc = pd.Series(lab).value_counts()
        if len(vc) < 2:
            raise DataError(tr("A variável-alvo só tem uma classe.", "The target has a single class."))
        if len(vc) > 20:
            raise DataError(tr(f"A variável-alvo tem {len(vc)} classes; o máximo é 20. Agrupe as raras na página Preparação ou use regressão.", f"The target has {len(vc)} classes; the maximum is 20."))
        if vc.min() < 6:
            raise DataError(tr(f"A classe «{vc.idxmin()}» só tem {vc.min()} casos; são precisos pelo menos 6. Agrupe classes raras na página Preparação.", f"Class “{vc.idxmin()}” has only {vc.min()} cases; at least 6 are needed."))
        classes = sorted(vc.index)
        if len(classes) == 2:
            yes = {"sim", "yes", "1", "true", "positivo", "positive", "fraude", "malignant"}
            positive = str(positive) if positive is not None and str(positive) in classes else next((c for c in classes if c.lower() in yes), vc.idxmin())
            classes = [c for c in classes if c != positive] + [positive]
        y = np.array([classes.index(i) for i in lab])
    binary = task == "clf" and len(classes) == 2
    models = [m for m in (models or DEFAULT[task]) if m in (CLF if task == "clf" else REG)]
    base = "dummy_c" if task == "clf" else "dummy_r"
    models = [base] + [m for m in dict.fromkeys(models) if m != base]
    if len(models) < 2:
        raise DataError(tr("Escolha pelo menos um modelo.", "Choose at least one model."))
    metric = metric or ("roc_auc" if binary else "f1_macro" if task == "clf" else "r2")
    if task == "clf" and not binary and metric in ("roc_auc", "average_precision"):
        metric = "f1_macro"
    a_, b_, how, groups = make_split(d, X, y, task, split, split_col, test_size)
    Xa, Xb, ya, yb = X.iloc[a_].reset_index(drop=True), X.iloc[b_].reset_index(drop=True), y[a_], y[b_]
    ga = groups[a_] if groups is not None else None
    if task == "clf":
        if len(np.unique(ya)) < len(classes) or len(np.unique(yb)) < 2:
            raise DataError(tr("Com esta separação, alguma classe fica ausente do treino ou do teste. Use separação aleatória ou mais dados.", "With this split some class is missing from train or test. Use a random split or more data."))
        folds = min(folds, int(np.bincount(ya).min())) if how != "time" else folds
    if ga is not None:
        folds = min(folds, len(np.unique(ga)))
    folds = max(2, folds)
    cv = _cv(task, how, folds, ya, ga)

    # ------------------------------------------------ 1. comparação por validação cruzada
    rows, failed = [], []
    for i, k in enumerate(models):
        if progress:
            progress(i / (len(models) + 2), tr(f"A treinar: {name(k)}", f"Training: {name(k)}"))
        if k in ("gp_c", "gp_r") and len(Xa) > 800:
            failed.append(name(k) + tr(" (exige até 800 linhas de treino)", " (needs at most 800 training rows)"))
            continue
        t0 = time.time()
        try:
            r = MS.cross_validate(pipeline(k, Xa, (params or {}).get(k), balanced), Xa, ya, cv=cv, scoring=metric, groups=ga, return_train_score=True, error_score="raise")
        except Exception as e:
            failed.append(f"{name(k)} ({C.short(e, 90)})")
            continue
        s = r["test_score"]
        rows.append({"k": k, "cv": s.mean(), "sd": s.std(ddof=1), "se": s.std(ddof=1) / np.sqrt(len(s)), "train": r["train_score"].mean(), "t": time.time() - t0, "cx": (CLF if task == "clf" else REG)[k][2]})
    R = pd.DataFrame(rows)
    if R.empty or (R.k != base).sum() == 0:
        raise DataError(tr("Nenhum modelo conseguiu treinar: ", "No model could be trained: ") + "; ".join(failed))
    R = R.sort_values("cv", ascending=False, ignore_index=True)
    best = R[R.k != base].iloc[0]
    baseline = R[R.k == base].iloc[0] if (R.k == base).any() else None
    simple = R[(R.k != base) & (R.cv >= best.cv - best.se)].sort_values(["cx", "cv"], ascending=[True, False]).iloc[0]
    bk = best.k

    # ------------------------------------------------ 2. afinação opcional e ajuste final
    P = dict((params or {}).get(bk) or {})
    if progress:
        progress(len(models) / (len(models) + 2), tr("A ajustar e avaliar o melhor modelo", "Fitting and evaluating the best model"))
    pipe = pipeline(bk, Xa, P, balanced)
    tuned = None
    if tune and bk in GRIDS:
        pre = "model__regressor__" if hasattr(pipe.named_steps["model"], "regressor") else "model__estimator__" if bk == "svm_rbf" else "model__"
        grid = {pre + a: v for a, v in GRIDS[bk].items()}
        nmax = int(np.prod([len(v) for v in grid.values()]))
        gs = MS.RandomizedSearchCV(pipe, grid, n_iter=min(12, nmax), cv=cv, scoring=metric, random_state=42)
        gs.fit(Xa, ya, groups=ga) if ga is not None else gs.fit(Xa, ya)
        if gs.best_score_ > best.cv:
            tuned = ({a.split("__")[-1]: v for a, v in gs.best_params_.items()}, gs.best_score_)
            pipe = gs.best_estimator_
    pipe.fit(Xa, ya)

    A = Analysis("classificacao" if task == "clf" else "regressao", tr("Classificação", "Classification") + f": {target}" if task == "clf" else tr("Regressão", "Regression") + f": {target}", dataset,
                 params={"target": target, "features": feats, "models": models, "metric": metric, "folds": folds, "test_size": test_size, "split": split, "split_col": split_col, "balanced": balanced, "tune": tune}, models=list(R.k))
    mname = tr(*METRICS[metric])
    neg = metric.startswith("neg_")
    S = (lambda v: -v) if neg else (lambda v: v)
    mshow = mname.replace(" (negativo)", "").replace(" (negativa)", "").replace(" (negative)", "") if neg else mname
    A.kpi(tr("Melhor modelo", "Best model"), name(bk), tr("Escolhido pela média da validação cruzada no treino.", "Chosen by mean cross-validation score on the training set."))
    A.kpi(f"{mshow} (CV)", num(S(tuned[1] if tuned else best.cv), 3), tr("Média das partições de validação ± desvio-padrão no gráfico.", "Mean across validation folds."))

    f = C.bars([name(k) for k in R.k], S(R.cv), x=mshow + " · " + tr("média da validação cruzada ± desvio-padrão", "cross-validation mean ± SD"), err=R.sd, highlight=[i for i, k in enumerate(R.k) if k == bk])
    if not neg and R.cv.min() > 0.3 and metric != "r2":
        f.update_xaxes(range=[max(0, min(R.cv.min() - .1, .45)), 1.02])
    if metric == "r2":
        f.update_xaxes(range=[min(-.05, max(-1, (R.cv - R.sd).min() - .05)), 1.02])
    gap = best.cv - simple.cv
    say = tr(f"**{name(bk)}** obtém o melhor resultado médio ({mshow} = {num(S(best.cv))}).", f"**{name(bk)}** has the best mean score ({mshow} = {num(S(best.cv))}).")
    if simple.k != bk:
        say += " " + tr(f"**{name(simple.k)}** é mais simples e fica a menos de um erro-padrão ({num(S(simple.cv))}): a diferença pode ser acaso.", f"**{name(simple.k)}** is simpler and within one standard error ({num(S(simple.cv))}): the gap may be chance.")
    A.add_fig(tr("Comparação de modelos", "Model comparison"), f, tr("Cada barra é o desempenho médio em dados que o modelo não viu durante o treino; a linha fina mostra a variação entre partições. Barras cujas linhas se sobrepõem muito não são claramente diferentes." + (" Menor é melhor." if neg else ""),
                                                                          "Each bar is the mean performance on data unseen in training; the thin line shows variation between folds. Heavily overlapping lines are not clearly different." + (" Lower is better." if neg else "")), say)
    T = pd.DataFrame({tr("Modelo", "Model"): [name(k) for k in R.k], f"{mshow} (CV)": S(R.cv).round(4), tr("Desvio-padrão", "SD"): R.sd.round(4), f"{mshow} ({tr('treino', 'train')})": S(R.train).round(4), tr("Sobreajuste (treino − CV)", "Overfit (train − CV)"): (R.train - R.cv).round(4),
                      tr("Complexidade (0-5)", "Complexity (0-5)"): R.cx, tr("Tempo (s)", "Time (s)"): R.t.round(2)})
    A.add_tab(tr("Resultados por modelo", "Results by model"), T, tr("Sobreajuste elevado significa que o modelo memoriza o treino. Complexidade: 1 = transparente, 5 = caixa negra.", "High overfit means the model memorises the training data. Complexity: 1 = transparent, 5 = black box."))

    if baseline is not None:
        dlt = best.cv - baseline.cv
        if dlt <= max(best.se, 0.005 * max(1, abs(baseline.cv))):
            A.find(tr(f"⚠️ Nenhum modelo supera claramente a referência ({num(S(baseline.cv))}). Com estas variáveis não há sinal preditivo demonstrado para **{target}**.", f"⚠️ No model clearly beats the baseline ({num(S(baseline.cv))}). These features show no demonstrated predictive signal for **{target}**."))
        else:
            A.find(tr(f"Há sinal preditivo: {name(bk)} obtém {mshow} = **{num(S(best.cv))}**, contra {num(S(baseline.cv))} da referência que ignora as variáveis.", f"There is predictive signal: {name(bk)} reaches {mshow} = **{num(S(best.cv))}** versus {num(S(baseline.cv))} for a baseline that ignores the features."))
    if simple.k != bk:
        A.find(tr(f"Regra de um erro-padrão: **{name(simple.k)}** é uma alternativa mais simples com desempenho estatisticamente próximo. Prefira-a se precisar de explicar decisões.", f"One-standard-error rule: **{name(simple.k)}** is a simpler alternative with statistically close performance. Prefer it if decisions must be explained."))
    if best.train - best.cv > 0.12 and not neg:
        A.warn(tr(f"{name(bk)} mostra sobreajuste (treino {num(best.train)} contra validação {num(best.cv)}). Mais dados, menos variáveis ou mais regularização podem ajudar.", f"{name(bk)} overfits (train {num(best.train)} vs validation {num(best.cv)}). More data, fewer features or stronger regularisation may help."))
    if tuned:
        A.find(tr(f"A afinação de hiperparâmetros subiu a validação de {num(S(best.cv))} para {num(S(tuned[1]))} com {tuned[0]}.", f"Tuning moved validation from {num(S(best.cv))} to {num(S(tuned[1]))} with {tuned[0]}."))
        A.warn(tr("O valor de validação após afinação é ligeiramente otimista; a referência correta é o conjunto de teste.", "The post-tuning validation score is slightly optimistic; rely on the test set."))
    if failed:
        A.warn(tr("Modelos não avaliados: ", "Models not evaluated: ") + "; ".join(failed))
    if n_all > len(d):
        A.warn(tr(f"Foram usadas {num(len(d))} de {num(n_all)} linhas para manter o tempo de resposta.", f"{num(len(d))} of {num(n_all)} rows were used to keep response time low."))
    lk = leakage_check(Xa, ya, task)
    if lk:
        A.warn(tr(f"Possível **fuga de informação**: {join(lk)} quase determina(m) o alvo sem ajuda de outras variáveis. Confirme que esse valor é conhecido antes do momento da previsão.", f"Possible **data leakage**: {join(lk)} almost determine(s) the target alone. Check the value is known before prediction time."))

    # ------------------------------------------------ 3. avaliação no teste
    if task == "clf":
        pr = _proba(pipe, Xb)
        if binary:
            _binary(A, pipe, Xa, ya, Xb, yb, pr[:, 1], classes, cv, ga, how, cost_fp, cost_fn, M, MS)
        else:
            _multi(A, yb, pr, classes, M)
        scoring = "roc_auc" if binary else "balanced_accuracy"
    else:
        _regression(A, yb, np.asarray(pipe.predict(Xb), float).ravel(), target, M, ya)
        scoring = "r2"

    # ------------------------------------------------ 4. explicação
    imp = importance(pipe, Xb, yb, scoring)
    top = imp.head(15)
    pos = [c for c, v, s in zip(imp["var"], imp.imp, imp.sd) if v > 2 * s and v > 0.001]
    A.add_fig(tr("Importância das variáveis (permutação)", "Feature importance (permutation)"), C.bars(top["var"], top.imp, x=tr("Perda de desempenho no teste ao baralhar a variável", "Test performance lost when the feature is shuffled"), err=top.sd, highlight=[i for i, c in enumerate(top["var"]) if c in pos]),
              tr("Baralham-se os valores de uma variável e mede-se quanto piora o modelo. Barras cinzentas não se distinguem de zero. Variáveis muito correlacionadas dividem a importância entre si.", "One feature is shuffled and the loss in performance measured. Grey bars are indistinguishable from zero. Highly correlated features share importance."),
              tr(f"As variáveis que mais pesam na previsão são {join([f'**{c}**' for c in pos[:3]])}." if pos else "Nenhuma variável tem importância claramente acima de zero.", f"The features that matter most are {join([f'**{c}**' for c in pos[:3]])}." if pos else "No feature is clearly above zero."))
    if pos:
        A.find(tr(f"Variáveis determinantes na previsão: {join([f'**{c}**' for c in pos[:4]])}. Importância preditiva não prova causa.", f"Key predictive features: {join([f'**{c}**' for c in pos[:4]])}. Predictive importance does not prove causation."))
    ci = len(classes) - 1 if task == "clf" else None
    if task == "clf" and not binary:
        ci = int(np.argmax(np.bincount(ya)))
    pred = (lambda Z: _proba(pipe, Z)[:, ci]) if task == "clf" else (lambda Z: np.asarray(pipe.predict(Z), float).ravel())
    yl = tr("Probabilidade média de ", "Mean probability of ") + f"«{classes[ci]}»" if task == "clf" else tr("Previsão média de ", "Mean prediction of ") + target
    for c in (pos or list(imp["var"]))[:3]:
        g, v = pdp(pred, Xb, c)
        if X[c].dtype == object:
            o = np.argsort(-v)
            fg = C.bars([g[i] for i in o], v[o], x=yl)
            s = tr(f"Mantendo o resto, a previsão é mais alta com {c} = **{g[o[0]]}** ({num(v[o[0]], 2)}) e mais baixa com **{g[o[-1]]}** ({num(v[o[-1]], 2)}).", f"Other things equal, the prediction is highest for {c} = **{g[o[0]]}** ({num(v[o[0]], 2)}) and lowest for **{g[o[-1]]}** ({num(v[o[-1]], 2)}).")
        else:
            fg = C.lines(g, {yl: v}, c, yl, markers=True, height=340)
            dv = np.diff(v)
            mono = tr("sobe", "rises") if (dv >= -1e-9).all() else tr("desce", "falls") if (dv <= 1e-9).all() else tr("varia de forma não monótona", "varies non-monotonically")
            s = tr(f"Quando {c} passa de {num(g[0], 2)} para {num(g[-1], 2)}, a previsão {mono}: de {num(v[0], 2)} para {num(v[-1], 2)}.", f"As {c} moves from {num(g[0], 2)} to {num(g[-1], 2)}, the prediction {mono}: from {num(v[0], 2)} to {num(v[-1], 2)}.")
        A.add_fig(tr(f"Efeito de {c} na previsão (dependência parcial)", f"Effect of {c} on the prediction (partial dependence)"), fg, tr("Previsão média se todos os casos tivessem esse valor, mantendo as restantes variáveis. Interprete com cuidado quando a variável está muito correlacionada com outras.", "Average prediction if every case had that value, keeping the other features. Interpret carefully when the feature is highly correlated with others."), s)

    names = list(pipe.named_steps["prep"].get_feature_names_out())
    m = core_model(pipe)
    if bk in ("tree_c", "tree_r") or "tree_c" in models or "tree_r" in models:
        tk = "tree_c" if task == "clf" else "tree_r"
        tp = {**{"max_depth": 3}, "min_samples_leaf": max(10, len(Xa) // 50)}
        from sklearn.pipeline import Pipeline
        tpipe = Pipeline([("prep", preprocessor(Xa, scale=False)), ("model", estimator(tk, tp, balanced, len(Xa)))]).fit(Xa, ya)
        tn = list(tpipe.named_steps["prep"].get_feature_names_out())
        root = tn[tpipe.named_steps["model"].tree_.feature[0]] if tpipe.named_steps["model"].tree_.node_count > 1 else "—"
        A.add_fig(tr("Árvore de decisão resumida (profundidade 3)", "Summary decision tree (depth 3)"), tree_figure(tpipe.named_steps["model"], tn, classes), tr("Leia de cima para baixo: se a condição for verdadeira siga o ramo «sim» (esquerda). Em categorias codificadas, «≤ 0,5» significa «não pertence à categoria».", "Read top-down: follow “yes” (left) if the condition holds. For encoded categories “≤ 0.5” means “not in the category”."),
                  tr(f"A primeira divisão usa **{root}**: é a pergunta que melhor separa os casos. Esta árvore é um resumo legível, não o modelo vencedor." if bk != tk else f"A primeira divisão usa **{root}**: é a pergunta que melhor separa os casos.", f"The first split uses **{root}**: the single question that best separates cases." + ("" if bk == tk else " This tree is a readable summary, not the winning model.")))
    coef = getattr(m, "coef_", None)
    if coef is not None and bk in ("logreg", "lda", "ols", "ridge", "lasso", "enet", "bayes_r", "huber", "quant") and (binary or task == "reg"):
        w = np.asarray(coef, float).ravel()
        if len(w) == len(names):
            o = np.argsort(-np.abs(w))[:15]
            A.add_fig(tr("Coeficientes padronizados", "Standardised coefficients"), C.bars([names[i] for i in o], w[o], x=tr("Coeficiente (variáveis numéricas padronizadas)", "Coefficient (numeric features standardised)"), colors=[C.PAL[0] if w[i] > 0 else C.PAL[1] for i in o]),
                      tr("Azul aumenta a previsão, laranja diminui. O valor é o efeito de +1 desvio-padrão (numéricas) ou de pertencer à categoria" + (", medido em desvios-padrão do alvo." if bk in TARGET_SCALED else "."), "Blue raises the prediction, orange lowers it. The value is the effect of +1 SD (numeric) or of belonging to the category" + (", in target SDs." if bk in TARGET_SCALED else ".")),
                      tr(f"O maior efeito é de **{names[o[0]]}** ({num(w[o[0]], 2)})." + (f" O Lasso/Elastic Net anulou {int((np.abs(w) < 1e-9).sum())} de {len(w)} coeficientes." if bk in ("lasso", "enet") else ""), f"The largest effect is **{names[o[0]]}** ({num(w[o[0]], 2)})."))

    # ------------------------------------------------ 5. curva de aprendizagem
    if bk not in SLOW and how == "random" and len(Xa) >= 120:
        try:
            sz, tr_s, te_s = MS.learning_curve(pipeline(bk, Xa, P, balanced), Xa, ya, train_sizes=[.2, .4, .6, .8, 1.0], cv=min(3, folds), scoring=metric, random_state=42, shuffle=True)
            tv, vv = S(tr_s.mean(1)), S(te_s.mean(1))
            g1 = (vv[-1] - vv[-2]) * (-1 if neg else 1)
            rel = g1 / max(abs(vv[-2]), 1e-9)
            A.add_fig(tr("Curva de aprendizagem", "Learning curve"), C.lines(sz, {tr("Treino", "Train"): tv, tr("Validação", "Validation"): vv}, tr("Casos de treino", "Training cases"), mshow, markers=True, height=340),
                      tr("Mostra como evolui o desempenho com mais dados. Se a validação ainda melhora à direita, recolher mais dados ajuda; se estabilizou, são precisas melhores variáveis ou outro modelo.", "Shows performance as data grows. If validation still improves on the right, more data helps; if flat, you need better features or another model."),
                      tr("A validação ainda está a melhorar: mais dados deverão ajudar." if rel > .01 else "A validação estabilizou: mais linhas do mesmo tipo trarão pouco ganho.", "Validation is still improving: more data should help." if rel > .01 else "Validation has plateaued: more rows of the same kind will add little."))
        except Exception:
            pass
    A.act(tr("Abra **Explicar e prever** para ver porque é que o modelo decide cada caso, simular alterações e pontuar novos dados.", "Open **Explain & predict** to see why the model decides each case, simulate changes and score new data."))
    if task == "clf" and np.bincount(ya).min() / len(ya) < 0.15 and not balanced:
        A.act(tr("As classes estão desequilibradas: compare também com «Equilibrar classes» e use a precisão média (AUC PR) como métrica.", "Classes are imbalanced: also try “Balance classes” and use average precision (PR AUC)."))
    A.act(tr("Monitorize o modelo em produção: se a distribuição das variáveis mudar, o desempenho medido aqui deixa de ser válido.", "Monitor the model in production: if feature distributions drift, the performance measured here no longer holds."))
    A.warn(tr(f"O desempenho foi medido em {num(len(yb))} casos de teste e só é válido para dados semelhantes a estes (mesma população, período e forma de recolha).", f"Performance was measured on {num(len(yb))} test cases and holds only for similar data (same population, period and collection)."))
    if split == "random" and any(pd.api.types.is_datetime64_any_dtype(d[c]) for c in d):
        A.warn(tr("Os dados têm datas. Se o objetivo é prever o futuro, use a separação temporal em vez da aleatória.", "The data has dates. If the goal is to predict the future, use the time-based split."))
    A.extra = {"pipe": pipe, "X_train": Xa, "X_test": Xb, "y_train": ya, "y_test": yb, "classes": classes, "task": task, "features": feats, "target": target, "model": bk, "threshold": A.extra.get("threshold", .5), "importance": imp, "costs": (cost_fp, cost_fn)}
    return A


def _report_table(A, yb, yp, classes, M):
    p, r, f1, s = M.precision_recall_fscore_support(yb, yp, labels=range(len(classes)), zero_division=0)
    T = pd.DataFrame({tr("Classe", "Class"): classes, tr("Precisão", "Precision"): p.round(3), tr("Sensibilidade (recall)", "Recall"): r.round(3), "F1": f1.round(3), tr("Casos no teste", "Test cases"): s})
    A.add_tab(tr("Métricas por classe (teste)", "Metrics by class (test)"), T, tr("Precisão: dos casos previstos nessa classe, quantos o são. Sensibilidade: dos casos dessa classe, quantos foram encontrados. F1: média harmónica das duas.", "Precision: of those predicted in the class, how many are. Recall: of those in the class, how many were found. F1: harmonic mean."))
    return p, r, f1


def _confusion(A, yb, yp, classes, M, extra=""):
    cm = M.confusion_matrix(yb, yp, labels=range(len(classes)))
    off = cm - np.diag(np.diag(cm))
    i, j = np.unravel_index(off.argmax(), off.shape)
    say = tr(f"O modelo acerta {num(np.trace(cm))} de {num(cm.sum())} casos ({pct(np.trace(cm) / cm.sum())}).", f"The model gets {num(np.trace(cm))} of {num(cm.sum())} cases right ({pct(np.trace(cm) / cm.sum())}).")
    if off.max() > 0:
        say += " " + tr(f"O erro mais frequente é prever «{classes[j]}» quando é «{classes[i]}» ({off.max()} casos).", f"The most frequent error is predicting “{classes[j]}” when it is “{classes[i]}” ({off.max()} cases).")
    A.add_fig(tr("Matriz de confusão (teste)", "Confusion matrix (test)") + extra, C.heat(cm, classes, classes, fmt=0, xl=tr("Classe prevista", "Predicted class"), yl=tr("Classe real", "Actual class"), height=max(320, 120 + 42 * len(classes)), annotate=True),
              tr("Linhas = realidade; colunas = previsão. A diagonal são os acertos.", "Rows = actual; columns = predicted. The diagonal holds the correct cases."), say)
    rp = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    w = int(np.argmin(np.diag(rp)))
    A.add_fig(tr("Matriz de confusão em % de cada classe real", "Confusion matrix as % of each actual class") + extra, C.heat(rp, classes, classes, fmt=0, zmin=0, zmax=100, xl=tr("Classe prevista", "Predicted class"), yl=tr("Classe real", "Actual class"), height=max(320, 120 + 42 * len(classes)), annotate=True),
              tr("Cada linha soma 100%. A diagonal é a sensibilidade de cada classe: que parte dos casos reais dessa classe o modelo reconhece. Útil quando as classes têm tamanhos muito diferentes.", "Each row sums to 100%. The diagonal is each class's recall. Useful when class sizes differ a lot."),
              tr(f"A classe mais bem reconhecida é «{classes[int(np.argmax(np.diag(rp)))]}» ({num(np.diag(rp).max(), 0)}%); a pior é «{classes[w]}» ({num(rp[w, w], 0)}%).", f"Best recognised: “{classes[int(np.argmax(np.diag(rp)))]}” ({num(np.diag(rp).max(), 0)}%); worst: “{classes[w]}” ({num(rp[w, w], 0)}%)."))
    return cm


def _binary(A, pipe, Xa, ya, Xb, yb, p, classes, cv, ga, how, cfp, cfn, M, MS):
    from sklearn.base import clone
    P = classes[1]
    auc, ap = M.roc_auc_score(yb, p), M.average_precision_score(yb, p)
    lo, hi = _boot(M.roc_auc_score, yb, p)
    A.kpi(tr("AUC ROC (teste)", "ROC AUC (test)"), num(auc), tr(f"IC 95%: {num(lo)} a {num(hi)}. 0,5 = acaso; 1 = perfeito.", f"95% CI: {num(lo)} to {num(hi)}. 0.5 = chance; 1 = perfect."))
    # limiar escolhido no treino, com previsões fora da amostra
    th = .5
    try:
        if how != "time":
            oof = MS.cross_val_predict(clone(pipe), Xa, ya, cv=cv, groups=ga, method="predict_proba")[:, 1]
            g = np.unique(np.r_[np.quantile(oof, np.linspace(0.01, .99, 99)), .5])
            cost = np.array([cfp * ((oof >= t) & (ya == 0)).sum() + cfn * ((oof < t) & (ya == 1)).sum() for t in g])
            th = float(g[cost.argmin()])
            fig = C.lines(g, {tr("Custo total no treino (fora da amostra)", "Total cost on train (out-of-fold)"): cost}, tr("Limiar de decisão", "Decision threshold"), tr("Custo total", "Total cost"), height=340)
            C.ref_line(fig, x=th, label=tr(f" ótimo {num(th, 2)}", f" best {num(th, 2)}"))
            A.add_fig(tr("Escolha do limiar por custo", "Cost-based threshold"), fig, tr("Cada limiar implica um custo: falsos positivos × custo FP + falsos negativos × custo FN. O mínimo indica a partir de que probabilidade vale a pena agir.", "Each threshold implies a cost: false positives × FP cost + false negatives × FN cost. The minimum shows the probability above which acting pays off."),
                      tr(f"Com custo FP = {num(cfp, 1)} e FN = {num(cfn, 1)}, compensa agir quando a probabilidade de «{P}» é pelo menos **{num(th, 2)}**.", f"With FP cost = {num(cfp, 1)} and FN cost = {num(cfn, 1)}, act when the probability of “{P}” is at least **{num(th, 2)}**."))
    except Exception:
        th = .5
    A.extra["threshold"] = th
    yp = (p >= th).astype(int)
    pr, rc, f1 = _report_table(A, yb, yp, classes, M)
    A.kpi(tr("Sensibilidade", "Recall"), pct(rc[1]), tr(f"Dos casos «{P}», quantos foram encontrados no limiar {num(th, 2)}.", f"Of “{P}” cases, share found at threshold {num(th, 2)}."))
    A.kpi(tr("Precisão", "Precision"), pct(pr[1]), tr(f"Dos casos assinalados como «{P}», quantos o são.", f"Of cases flagged “{P}”, share that truly are."))
    A.kpi("MCC", num(M.matthews_corrcoef(yb, yp)), tr("Coeficiente de correlação de Matthews: −1 a 1; robusto a classes desequilibradas.", "Matthews correlation: −1 to 1; robust to class imbalance."))
    _confusion(A, yb, yp, classes, M, tr(f" no limiar {num(th, 2)}", f" at threshold {num(th, 2)}"))
    prev = yb.mean()
    if rc[1] < .05:
        A.warn(tr(f"No limiar escolhido o modelo quase não assinala «{P}». Se falhar esses casos custa mais, aumente o custo do falso negativo.", f"At the chosen threshold the model hardly flags “{P}”. If missing those cases is costly, raise the false-negative cost."))
    q = tr("excelente", "excellent") if auc >= .9 else tr("boa", "good") if auc >= .8 else tr("razoável", "fair") if auc >= .7 else tr("fraca", "weak") if auc >= .6 else tr("próxima do acaso", "close to chance")
    A.find(tr(f"Em dados nunca vistos, a capacidade de distinguir «{P}» é **{q}** (AUC = {num(auc)}, IC 95% {num(lo)} a {num(hi)}).", f"On unseen data, discrimination of “{P}” is **{q}** (AUC = {num(auc)}, 95% CI {num(lo)} to {num(hi)})."),
           tr(f"No limiar {num(th, 2)}, o modelo encontra {pct(rc[1], 0)} dos casos «{P}», e {pct(pr[1], 0)} dos alertas estão certos (a taxa de base é {pct(prev, 0)}).", f"At threshold {num(th, 2)}, it finds {pct(rc[1], 0)} of “{P}” cases and {pct(pr[1], 0)} of alerts are right (base rate {pct(prev, 0)})."))
    if prev < .15:
        A.warn(tr(f"Classe «{P}» rara ({pct(prev)}): a exatidão engana, porque prever sempre «{classes[0]}» já acerta {pct(1 - prev, 0)}. Use AUC PR, sensibilidade e precisão.", f"“{P}” is rare ({pct(prev)}): accuracy misleads, since always predicting “{classes[0]}” is right {pct(1 - prev, 0)} of the time. Use PR AUC, recall and precision."))
    import plotly.graph_objects as go
    fpr, tpr, _ = M.roc_curve(yb, p)
    f = go.Figure()
    f.add_scatter(x=C.L(fpr), y=C.L(tpr), mode="lines", line=dict(color=C.PAL[0], width=2), name=tr("Modelo", "Model"))
    C.diagonal(f, 0, 1, tr("Acaso", "Chance"))
    C.style(f, tr("Taxa de falsos positivos", "False positive rate"), tr("Taxa de verdadeiros positivos", "True positive rate"), 400)
    A.add_fig(tr("Curva ROC (teste)", "ROC curve (test)"), f, tr("Quanto mais a curva se aproxima do canto superior esquerdo, melhor. A diagonal é o acaso.", "The closer to the top-left corner, the better. The diagonal is chance."), tr(f"Ao comparar um caso «{P}» com um caso «{classes[0]}» ao acaso, o modelo dá maior pontuação ao primeiro em {pct(auc, 0)} das vezes.", f"Given a random “{P}” case and a random “{classes[0]}” case, the model ranks the first higher {pct(auc, 0)} of the time."))
    a, b, _ = M.precision_recall_curve(yb, p)
    f = go.Figure()
    f.add_scatter(x=C.L(b), y=C.L(a), mode="lines", line=dict(color=C.PAL[0], width=2), name=tr("Modelo", "Model"), showlegend=False)
    C.style(f, tr("Sensibilidade (recall)", "Recall"), tr("Precisão", "Precision"), 380)
    C.ref_line(f, y=float(prev), label=tr("taxa de base", "base rate"))
    f.update_yaxes(range=[0, 1.03])
    A.add_fig(tr("Curva precisão-sensibilidade (teste)", "Precision-recall curve (test)"), f, tr("Mostra o compromisso entre encontrar mais casos e ter menos falsos alarmes. É a curva indicada quando a classe de interesse é rara.", "Shows the trade-off between finding more cases and fewer false alarms. The right curve when the class of interest is rare."), tr(f"Precisão média = {num(ap)}, contra {num(prev)} de uma seleção ao acaso.", f"Average precision = {num(ap)} versus {num(prev)} for random selection."))
    # ganhos acumulados
    o = np.argsort(-p)
    cum = np.cumsum(yb[o]) / max(1, yb.sum())
    x = np.arange(1, len(p) + 1) / len(p)
    f = go.Figure()
    f.add_scatter(x=C.L(np.r_[0, 100 * x]), y=C.L(np.r_[0, 100 * cum]), mode="lines", line=dict(color=C.PAL[0], width=2), name=tr("Modelo", "Model"))
    C.diagonal(f, 0, 100, tr("Seleção ao acaso", "Random selection"))
    C.style(f, tr("% de casos contactados, por ordem de probabilidade", "% of cases contacted, by probability"), tr(f"% dos «{P}» alcançados", f"% of “{P}” reached"), 380)
    g20 = cum[max(0, int(np.ceil(.2 * len(p))) - 1)]
    A.add_fig(tr("Ganhos acumulados (teste)", "Cumulative gains (test)"), f, tr("Responde à pergunta prática: se só puder atuar sobre uma parte dos casos, quantos dos relevantes apanha?", "Answers the practical question: if you can only act on part of the cases, how many of the relevant ones do you catch?"), tr(f"Atuando nos 20% com maior probabilidade, alcança-se {pct(g20, 0)} dos «{P}»: {num(g20 / .2, 1)} vezes mais do que ao acaso.", f"Acting on the top 20% reaches {pct(g20, 0)} of “{P}”: {num(g20 / .2, 1)} times better than random."))
    A.find(tr(f"Uso prático: atuar nos 20% de casos com maior probabilidade alcança **{pct(g20, 0)}** dos «{P}».", f"Practical use: acting on the top 20% of cases reaches **{pct(g20, 0)}** of “{P}”."))
    # calibração
    from sklearn.calibration import calibration_curve
    k = min(10, max(3, len(p) // 40))
    fr, mp = calibration_curve(yb, p, n_bins=k, strategy="quantile")
    f = go.Figure()
    f.add_scatter(x=C.L(mp), y=C.L(fr), mode="lines+markers", marker=dict(size=8), line=dict(color=C.PAL[0], width=2), name=tr("Modelo", "Model"))
    mx = float(max(mp.max(), fr.max()) * 1.05)
    C.diagonal(f, 0, mx, tr("Calibração perfeita", "Perfect calibration"))
    C.style(f, tr("Probabilidade prevista", "Predicted probability"), tr("Frequência observada", "Observed frequency"), 380)
    br, bias = M.brier_score_loss(yb, p), float(p.mean() - prev)
    e = float(np.mean(np.abs(fr - mp)))
    A.add_fig(tr("Calibração das probabilidades (teste)", "Probability calibration (test)"), f, tr("Se o modelo diz 30%, o acontecimento deve ocorrer em cerca de 30% desses casos: os pontos devem cair na diagonal. Acima dela o modelo subestima; abaixo, sobrestima.", "If the model says 30%, the event should occur in about 30% of such cases: points should lie on the diagonal. Above it the model underestimates; below, it overestimates."),
              tr(f"Desvio médio de {num(100 * e, 1)} pontos percentuais (Brier = {num(br)}): " + ("as probabilidades podem ser lidas quase literalmente." if e < .05 else "use as probabilidades sobretudo para ordenar casos, não como valores exatos."), f"Mean deviation of {num(100 * e, 1)} percentage points (Brier = {num(br)}): " + ("probabilities can be read almost literally." if e < .05 else "use probabilities mainly to rank cases, not as exact values.")))
    if abs(bias) > .08:
        A.warn(tr(f"As probabilidades estão em média {num(100 * bias, 1)} pontos percentuais {'acima' if bias > 0 else 'abaixo'} da realidade (habitual em boosting e quando se equilibram classes).", f"Probabilities are on average {num(100 * bias, 1)} pp off reality (common when classes are balanced)."))


def _multi(A, yb, pr, classes, M):
    yp = pr.argmax(1)
    acc, bal, f1m = M.accuracy_score(yb, yp), M.balanced_accuracy_score(yb, yp), M.f1_score(yb, yp, average="macro")
    lo, hi = wilson(int((yb == yp).sum()), len(yb))
    A.kpi(tr("Exatidão (teste)", "Accuracy (test)"), pct(acc), f"IC 95%: {pct(lo)} – {pct(hi)}")
    A.kpi(tr("Exatidão equilibrada", "Balanced accuracy"), pct(bal), tr("Média da sensibilidade de cada classe.", "Mean recall across classes."))
    A.kpi("F1 macro", num(f1m))
    A.kpi(tr("Kappa de Cohen", "Cohen's kappa"), num(M.cohen_kappa_score(yb, yp)), tr("Concordância corrigida pelo acaso.", "Agreement corrected for chance."))
    _confusion(A, yb, yp, classes, M)
    p, r, f1 = _report_table(A, yb, yp, classes, M)
    w = int(np.argmin(f1))
    A.find(tr(f"Em dados nunca vistos, o modelo acerta **{pct(acc)}** dos casos (IC 95% {pct(lo)} a {pct(hi)}), com {len(classes)} classes.", f"On unseen data the model is right in **{pct(acc)}** of cases (95% CI {pct(lo)} to {pct(hi)}), with {len(classes)} classes."))
    if f1[w] < .95:
        A.find(tr(f"A classe mais difícil é «{classes[w]}» (F1 = {num(f1[w], 2)}).", f"The hardest class is “{classes[w]}” (F1 = {num(f1[w], 2)})."))


def _regression(A, yb, yp, target, M, ya):
    e = yb - yp
    r2, rmse, mae = M.r2_score(yb, yp), float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))
    lo, hi = _boot(M.r2_score, yb, yp)
    A.kpi(tr("R² (teste)", "R² (test)"), num(r2), tr(f"Parte da variação explicada. IC 95%: {num(lo)} a {num(hi)}.", f"Share of variance explained. 95% CI: {num(lo)} to {num(hi)}."))
    A.kpi("MAE", num(mae, 2), tr("Erro absoluto médio, na unidade do alvo.", "Mean absolute error, in target units."))
    A.kpi("RMSE", num(rmse, 2), tr("Como o MAE, mas penaliza mais os erros grandes.", "Like MAE but penalises large errors more."))
    mape = float(np.mean(np.abs(e / yb))) if (np.abs(yb) > 1e-9).all() and (yb > 0).all() else np.nan
    if np.isfinite(mape) and mape < 5:
        A.kpi("MAPE", pct(mape), tr("Erro percentual absoluto médio.", "Mean absolute percentage error."))
    A.find(tr(f"Em dados nunca vistos, o modelo explica **{pct(max(r2, 0), 0)}** da variação de {target} (R² = {num(r2)}, IC 95% {num(lo)} a {num(hi)}) e erra em média **{num(mae, 2)}** unidades" + (f" ({pct(mape)})" if np.isfinite(mape) and mape < 5 else "") + ".",
              f"On unseen data the model explains **{pct(max(r2, 0), 0)}** of the variation in {target} (R² = {num(r2)}, 95% CI {num(lo)} to {num(hi)}) with a mean error of **{num(mae, 2)}** units" + (f" ({pct(mape)})" if np.isfinite(mape) and mape < 5 else "") + "."))
    f = C.scatter(yp, yb, xl=tr("Valor previsto", "Predicted"), yl=tr("Valor real", "Actual"), height=430)
    C.diagonal(f, min(yb.min(), yp.min()), max(yb.max(), yp.max()), tr("Previsão perfeita", "Perfect prediction"))
    f.update_layout(showlegend=False)
    q = np.quantile(yb, [.1, .9])
    bl, bh = e[yb <= q[0]].mean(), e[yb >= q[1]].mean()
    s = tr("Os pontos acompanham a diagonal." if r2 > .6 else "Os pontos estão bastante dispersos em torno da diagonal.", "Points follow the diagonal." if r2 > .6 else "Points are widely scattered around the diagonal.")
    if bh > .5 * rmse and bl < -.3 * rmse:
        s += " " + tr("O modelo sobrestima os valores baixos e subestima os altos (regressão à média).", "The model overestimates low values and underestimates high ones (shrinkage to the mean).")
    A.add_fig(tr("Real contra previsto (teste)", "Actual vs predicted (test)"), f, tr("Cada ponto é um caso do teste. Na diagonal a previsão é exata; acima, o modelo previu a menos.", "Each point is a test case. On the diagonal the prediction is exact; above it, the model predicted too low."), s)
    f = C.scatter(yp, e, xl=tr("Valor previsto", "Predicted"), yl=tr("Resíduo (real − previsto)", "Residual (actual − predicted)"), height=360)
    C.ref_line(f, y=0)
    from scipy import stats
    rho, pv = stats.spearmanr(yp, np.abs(e))
    het = pv < .01 and rho > .2
    A.add_fig(tr("Resíduos (teste)", "Residuals (test)"), f, tr("Idealmente uma nuvem sem padrão em torno de zero. Um funil indica erro que cresce com o valor; uma curva indica relação não captada.", "Ideally a patternless cloud around zero. A funnel means error grows with the value; a curve means a relationship was missed."), tr("O erro cresce com o valor previsto (heterocedasticidade): considere modelar o logaritmo do alvo." if het else "Não se vê um padrão forte de erro crescente.", "Error grows with the predicted value (heteroscedasticity): consider modelling the log of the target." if het else "No strong pattern of growing error."))
    if het:
        A.act(tr(f"Crie log_{target} na página Preparação e repita: o erro aumenta com o valor previsto.", f"Create log_{target} in Preparation and repeat: error grows with the predicted value."))
    A.add_fig(tr("Distribuição dos erros (teste)", "Error distribution (test)"), C.hist(e, tr("Resíduo", "Residual"), height=320), tr("Uma distribuição centrada em zero e simétrica indica previsões sem enviesamento.", "A distribution centred at zero and symmetric indicates unbiased predictions."), tr(f"Erro médio = {num(e.mean(), 2)}; 80% dos erros estão entre {num(np.quantile(e, .1), 2)} e {num(np.quantile(e, .9), 2)}.", f"Mean error = {num(e.mean(), 2)}; 80% of errors lie between {num(np.quantile(e, .1), 2)} and {num(np.quantile(e, .9), 2)}."))


# ------------------------------------------------------------------ explicação local e previsão
def predictor(ex: dict):
    ci = len(ex["classes"]) - 1 if ex["task"] == "clf" else None
    return (lambda Z: _proba(ex["pipe"], Z)[:, ci]) if ex["task"] == "clf" else (lambda Z: np.asarray(ex["pipe"].predict(Z), float).ravel())


def shapley(pred, bg: pd.DataFrame, x: pd.DataFrame, n_perm=40, seed=0):
    """Valores de Shapley por amostragem de permutações (Štrumbelj e Kononenko, 2014). Soma exata: f(x) − média do fundo amostrado."""
    r = np.random.default_rng(seed)
    cols = list(x.columns)
    rows, perms = [], []
    xv = x.iloc[0]
    for _ in range(n_perm):
        z = bg.iloc[int(r.integers(len(bg)))].copy()
        pm = r.permutation(len(cols))
        perms.append(pm)
        rows.append(z.copy())
        for j in pm:
            z[cols[j]] = xv[cols[j]]
            rows.append(z.copy())
    Z = pd.DataFrame(rows, columns=cols).astype(bg.dtypes.to_dict())
    v = pred(Z).reshape(n_perm, len(cols) + 1)
    phi = np.zeros((n_perm, len(cols)))
    for i, pm in enumerate(perms):
        phi[i, pm] = np.diff(v[i])
    return pd.Series(phi.mean(0), index=cols), float(v[:, 0].mean()), float(v[0, -1])


def threshold_view(ex: dict, th: float, dataset="") -> Analysis:
    """Matriz de confusão e métricas no conjunto de teste para um limiar escolhido pelo utilizador."""
    from sklearn import metrics as M
    yb, cl = ex["y_test"], ex["classes"]
    p = predictor(ex)(ex["X_test"])
    yp = (p >= th).astype(int)
    cfp, cfn = ex.get("costs", (1.0, 1.0))
    (tn, fp), (fn, tp) = M.confusion_matrix(yb, yp, labels=[0, 1])
    A = Analysis("classificacao", tr(f"Matriz de confusão no limiar {num(th, 2)}", f"Confusion matrix at threshold {num(th, 2)}"), dataset, {"threshold": th, "model": ex["model"]}, models=[ex["model"]])
    rc, pr = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    A.kpi(tr("Sensibilidade", "Recall"), pct(rc), tr(f"«{cl[1]}» encontrados", f"“{cl[1]}” found"))
    A.kpi(tr("Precisão", "Precision"), pct(pr), tr("Alertas certos", "Correct alerts"))
    A.kpi(tr("Especificidade", "Specificity"), pct(tn / max(tn + fp, 1)), tr(f"«{cl[0]}» corretamente deixados de fora", f"“{cl[0]}” correctly left out"))
    A.kpi("F1", num(2 * pr * rc / max(pr + rc, 1e-9)))
    A.kpi(tr("Custo total", "Total cost"), num(cfp * fp + cfn * fn, 1), tr(f"{fp} FP × {num(cfp, 1)} + {fn} FN × {num(cfn, 1)}", f"{fp} FP × {num(cfp, 1)} + {fn} FN × {num(cfn, 1)}"))
    lab = [[tr("Verdadeiros negativos", "True negatives"), tr("Falsos positivos", "False positives")], [tr("Falsos negativos", "False negatives"), tr("Verdadeiros positivos", "True positives")]]
    f = C.heat([[tn, fp], [fn, tp]], cl, cl, fmt=0, xl=tr("Classe prevista", "Predicted class"), yl=tr("Classe real", "Actual class"), height=340, annotate=False)
    f.data[0].text = [[f"{lab[i][j]}<br><b>{v}</b>" for j, v in enumerate(r)] for i, r in enumerate([[tn, fp], [fn, tp]])]
    f.data[0].texttemplate = "%{text}"
    say = tr(f"Com o limiar {num(th, 2)}, o modelo encontra {tp} de {tp + fn} casos «{cl[1]}» e dá {fp} falsos alarmes.", f"At threshold {num(th, 2)} the model finds {tp} of {tp + fn} “{cl[1]}” cases and raises {fp} false alarms.")
    A.add_fig(tr("Matriz de confusão (teste)", "Confusion matrix (test)"), f, tr("Baixar o limiar encontra mais casos positivos mas aumenta os falsos alarmes; subir faz o contrário.", "Lowering the threshold finds more positives but raises false alarms; raising it does the opposite."), say)
    A.find(say)
    if abs(th - ex["threshold"]) > 1e-9:
        A.find(tr(f"O limiar que minimiza o custo no treino é {num(ex['threshold'], 2)}.", f"The cost-minimising threshold on training data is {num(ex['threshold'], 2)}."))
    A.warn(tr("Escolher o limiar a olhar para o teste torna o resultado otimista: use esta vista para compreender o compromisso, e o limiar por custos para decidir.", "Picking the threshold by looking at the test set is optimistic: use this view to understand the trade-off, and the cost threshold to decide."))
    return A


def explain_case(ex: dict, x: pd.DataFrame, dataset="", label="") -> Analysis:
    phi, base, fx = shapley(predictor(ex), ex["X_train"], x)
    clf = ex["task"] == "clf"
    what = tr("probabilidade de ", "probability of ") + f"«{ex['classes'][-1]}»" if clf else ex["target"]
    o = phi.abs().sort_values(ascending=False).index[:12]
    A = Analysis("explicar", tr("Explicação de um caso", "Explanation of one case") + (f": {label}" if label else ""), dataset, {"case": {c: str(x.iloc[0][c]) for c in x}}, models=["shapley"])
    F = (lambda v: pct(v)) if clf else (lambda v: num(v, 2))
    A.kpi(tr("Previsão", "Prediction"), F(fx), what)
    A.kpi(tr("Valor médio de partida", "Average starting value"), F(base), tr("Previsão média nos casos de referência.", "Mean prediction over reference cases."))
    if clf:
        A.kpi(tr("Decisão", "Decision"), ex["classes"][-1] if (len(ex["classes"]) == 2 and fx >= ex["threshold"]) else (ex["classes"][0] if len(ex["classes"]) == 2 else ex["classes"][int(_proba(ex["pipe"], x)[0].argmax())]), tr(f"Limiar {num(ex['threshold'], 2)}", f"Threshold {num(ex['threshold'], 2)}") if len(ex["classes"]) == 2 else "")
    lab = [f"{c} = {num(x.iloc[0][c], 2) if isinstance(x.iloc[0][c], (float, int, np.number)) else x.iloc[0][c]}" for c in o]
    up, dn = [c for c in o if phi[c] > 0][:3], [c for c in o if phi[c] < 0][:3]
    A.add_fig(tr("Contribuição de cada variável (Shapley)", "Contribution of each feature (Shapley)"), C.bars(lab, phi[o], x=tr("Contribuição para a ", "Contribution to ") + what, colors=[C.PAL[0] if phi[c] > 0 else C.PAL[1] for c in o]),
              tr("Partindo da previsão média, cada barra mostra quanto o valor dessa variável empurra a previsão para cima (azul) ou para baixo (laranja). A soma explica a diferença.", "Starting from the average prediction, each bar shows how much that value pushes the prediction up (blue) or down (orange). They add up to the difference."),
              tr("Empurram para cima: ", "Push up: ") + (join(up) or "—") + ". " + tr("Empurram para baixo: ", "Push down: ") + (join(dn) or "—") + ".")
    A.find(tr(f"A previsão é **{F(fx)}**, contra uma média de {F(base)}. O fator com mais peso é **{lab[0]}** ({'+' if phi[o[0]] > 0 else ''}{num(phi[o[0]], 3)}).", f"The prediction is **{F(fx)}** against an average of {F(base)}. The strongest factor is **{lab[0]}** ({'+' if phi[o[0]] > 0 else ''}{num(phi[o[0]], 3)})."))
    A.warn(tr("Valores estimados por amostragem: pequenas contribuições podem variar. Explicam o modelo, não a causa real do fenómeno.", "Estimated by sampling: small contributions may vary. They explain the model, not the real-world cause."))
    return A


def score_new(ex: dict, df: pd.DataFrame) -> pd.DataFrame:
    miss = [c for c in ex["features"] if c not in df]
    if miss:
        raise DataError(tr(f"Faltam colunas usadas pelo modelo: {join(miss)}.", f"Columns used by the model are missing: {join(miss)}."))
    X = make_X(df, ex["features"])
    for c in ex["X_train"]:
        if c not in X:
            raise DataError(tr(f"Falta a coluna {c}.", f"Column {c} is missing."))
        if ex["X_train"][c].dtype == object and X[c].dtype != object:
            X[c] = X[c].map(lambda v: "(em falta)" if pd.isna(v) else (str(int(v)) if v == int(v) else str(v))).astype(object)
        elif ex["X_train"][c].dtype != object and X[c].dtype == object:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X[list(ex["X_train"].columns)]
    out = df.copy()
    if ex["task"] == "reg":
        out[tr("previsao", "prediction")] = np.asarray(ex["pipe"].predict(X), float).ravel()
        return out
    p = _proba(ex["pipe"], X)
    cl = np.array(ex["classes"], object)
    if len(cl) == 2:
        out[tr("probabilidade_", "probability_") + str(cl[1])] = p[:, 1].round(4)
        out[tr("previsao", "prediction")] = cl[(p[:, 1] >= ex["threshold"]).astype(int)]
    else:
        out[tr("previsao", "prediction")] = cl[p.argmax(1)]
        out[tr("probabilidade", "probability")] = p.max(1).round(4)
    return out


def group_audit(ex: dict, groups: pd.Series, dataset="") -> Analysis:
    """Desempenho por grupo no teste: deteta tratamento desigual."""
    yb, n = ex["y_test"], tr("Grupo", "Group")
    g = groups.astype(str).to_numpy()
    if ex["task"] == "clf" and len(ex["classes"]) == 2:
        p = predictor(ex)(ex["X_test"])
        yp = (p >= ex["threshold"]).astype(int)
        T = pd.DataFrame([{n: k, tr("Casos", "Cases"): int((g == k).sum()), tr("Taxa real", "Actual rate"): yb[g == k].mean(), tr("Taxa assinalada", "Flagged rate"): yp[g == k].mean(), tr("Sensibilidade", "Recall"): yp[(g == k) & (yb == 1)].mean() if ((g == k) & (yb == 1)).any() else np.nan,
                          tr("Falsos positivos", "False positives"): yp[(g == k) & (yb == 0)].mean() if ((g == k) & (yb == 0)).any() else np.nan} for k in pd.unique(g) if (g == k).sum() >= 10])
        col = tr("Sensibilidade", "Recall")
    else:
        pr = np.asarray(ex["pipe"].predict(ex["X_test"])).ravel()
        e = (pr != yb).astype(float) if ex["task"] == "clf" else np.abs(pr - yb)
        col = tr("Taxa de erro", "Error rate") if ex["task"] == "clf" else "MAE"
        T = pd.DataFrame([{n: k, tr("Casos", "Cases"): int((g == k).sum()), col: e[g == k].mean()} for k in pd.unique(g) if (g == k).sum() >= 10])
    if len(T) < 2:
        raise DataError(tr("São precisos pelo menos dois grupos com 10 ou mais casos no teste.", "At least two groups with 10+ test cases are needed."))
    A = Analysis("explicar", tr("Auditoria por grupo", "Group audit") + f": {groups.name}", dataset, {"group": groups.name})
    T = T.sort_values(col, ascending=False, ignore_index=True)
    v = T[col].dropna()
    A.add_fig(f"{col} · {groups.name}", C.bars(T[n], T[col], x=col), tr("Compara o comportamento do modelo entre grupos. Diferenças grandes com amostras razoáveis pedem investigação.", "Compares model behaviour across groups. Large gaps with reasonable samples call for investigation."), tr(f"Vai de {num(v.min(), 2)} a {num(v.max(), 2)}.", f"Ranges from {num(v.min(), 2)} to {num(v.max(), 2)}."))
    A.add_tab(tr("Desempenho por grupo", "Performance by group"), T.round(3), tr("Só grupos com 10 ou mais casos no teste.", "Only groups with 10+ test cases."))
    ratio = v.min() / v.max() if v.max() > 0 else 1
    A.find(tr(f"A razão entre o pior e o melhor grupo em «{col}» é **{num(ratio, 2)}**" + ("; abaixo de 0,8 é um sinal habitual de alerta, a confirmar com mais casos." if ratio < .8 else "; não há sinal forte de desigualdade."), f"The ratio between the lowest and highest group in “{col}” is **{num(ratio, 2)}**" + ("; below 0.8 is a common warning sign, to confirm with more cases." if ratio < .8 else "; no strong sign of disparity.")))
    A.warn(tr("Diferenças entre grupos pequenos podem ser ruído estatístico.", "Gaps between small groups may be statistical noise."))
    return A
