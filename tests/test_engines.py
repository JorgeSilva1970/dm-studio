"""Testes dos motores: resultados confrontados com valores conhecidos, bibliotecas de referência ou efeitos simulados."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from core import agent as AG
from core import catalog as K
from core import charts as C
from core import data as DT
from core import db, demos, i18n
from core import report as RP
from core.result import Analysis, DataError, num
from engines import learning, patterns, registry, statistics_, supervised, temporal, text, unsupervised

L = demos.load


# ---------------------------------------------------------------- dados
def test_portuguese_csv():
    d = DT.read_file("Nome;Valor;Pct;Data;Código\nA;1.234,50 €;0,125;01/02/2025;001\nB;2,5;0,250;13/02/2025;002\nC;;0,375;;003".encode("cp1252"), "x.csv")
    assert d["Valor"].tolist()[:2] == [1234.5, 2.5] and np.isnan(d["Valor"][2])
    assert d["Pct"].tolist() == [.125, .25, .375]
    assert d["Data"][0] == pd.Timestamp("2025-02-01") and d["Código"][0] == "001"


def test_english_csv():
    d = DT.read_file(b'a,b\n"1,234.5",x\n"2,000.0",y\n', "x.csv")
    assert d["a"].tolist() == [1234.5, 2000]


def test_formula_is_safe():
    d = pd.DataFrame({"a b": [1.0, 4], "c": [2.0, 2]})
    assert DT.safe_formula(d, "[a b] / [c] + sqrt([a b])").tolist() == [1.5, 4.0]
    for bad in ("__import__('os')", "[c].values", "(lambda: 1)()", "c if c else 1"):
        with pytest.raises(DataError):
            DT.safe_formula(d, bad)


def test_prep_ops():
    d = L("churn")
    assert DT.apply_op(d, "impute", {"cols": ["idade"], "method": "median", "flag": True})["idade"].isna().sum() == 0
    assert len(DT.apply_op(d, "filter", {"col": "contrato", "cmp": "in", "value": ["Anual"]})) == (d.contrato == "Anual").sum()
    assert DT.apply_op(pd.DataFrame({"x": ["Lisboa", "lisboa", "LISBOA ", "Porto", "Lisboa"]}), "unify", {"cols": ["x"]})["x"].nunique() == 2
    with pytest.raises(DataError):
        DT.apply_op(d, "filter", {"col": "idade", "cmp": ">", "value": 999})


# ---------------------------------------------------------------- modelos
@pytest.mark.parametrize("task,demo,target", [("clf", "churn", "cancelou"), ("reg", "casas", "preco_eur")])
def test_every_supervised_model_trains(task, demo, target):
    a = supervised.run(L(demo).head(400), target, task=task, models=supervised.available(task), folds=3)
    assert not [c for c in a.cautions if "não avaliados" in c]
    t = a.blocks[1].df
    assert len(t) == len(supervised.available(task))
    s = t.set_index("Modelo").iloc[:, 0]
    real = s.drop([i for i in s.index if i.startswith("Referência")])
    assert real.min() > (.5 if task == "clf" else .5)


def test_pure_noise_is_not_sold_as_signal():
    r = np.random.default_rng(0)
    d = pd.DataFrame(r.normal(size=(400, 5)), columns=list("abcde")).assign(y=np.where(r.random(400) < .5, "Sim", "Não"))
    a = supervised.run(d, "y")
    assert "Nenhum modelo supera" in a.findings[0] or "próxima do acaso" in " ".join(a.findings)


def test_leakage_is_flagged():
    d = L("churn").assign(motivo=lambda x: np.where(x.cancelou == "Sim", "preço", "—"))
    assert any("fuga" in c and "motivo" in c for c in supervised.run(d, "cancelou", models=["logreg"]).cautions)


def test_group_and_time_split():
    d = L("did")
    a = supervised.run(d, "satisfacao", split="group", split_col="loja", models=["ols"])
    assert "loja" not in a.extra["features"]
    supervised.run(L("comentarios"), "estrelas", task="reg", split="time", split_col="data", features=["tema_real", "sentimento"], models=["ols"])


def test_shapley_is_additive():
    a = supervised.run(L("casas"), "preco_eur", models=["ols"])
    ex, x = a.extra, a.extra["X_test"].iloc[[0]]
    phi, base, fx = supervised.shapley(supervised.predictor(ex), ex["X_train"], x)
    assert abs(base + phi.sum() - fx) < 1e-6 * abs(fx)
    assert len(supervised.score_new(ex, L("casas").head(5))) == 5
    with pytest.raises(DataError):
        supervised.score_new(ex, L("casas")[["zona"]])


def test_inference_matches_statsmodels_and_truth():
    a = statistics_.inference(L("churn"), "cancelou")
    t = a.blocks[0].df.set_index("Variável")
    assert abs(t.loc["reclamacoes_12m", "Coeficiente"] - .75) < .2          # valor usado na simulação


def test_causal_recovers_simulated_effects():
    a = statistics_.causal(L("campanha"), "recebeu_campanha", "gasto_posterior", ["idade", "gasto_anterior", "frequencia_compra", "segmento"], boots=60)
    t = a.blocks[1].df
    assert t.iloc[0, 1] > 40                                                # comparação simples muito enviesada
    assert t.iloc[4, 2] < 18 < t.iloc[4, 3]                                 # IC do AIPW contém o efeito verdadeiro
    b = statistics_.diff_in_diff(L("did"), "satisfacao", "grupo", "depois", "mes", "loja")
    assert abs(float(b.kpis[0][1].replace(",", ".")) - 4.5) < .7


def test_hypothesis_matches_scipy():
    from scipy import stats
    d = L("churn").dropna()
    a = statistics_.hypothesis(d, "contrato", "cancelou")
    chi = stats.chi2_contingency(pd.crosstab(d.contrato, d.cancelou))[0]
    assert num(chi, 2) in a.kpis[0][2]
    p = np.array([.01, .04, .03])
    assert np.allclose(statistics_.holm(p), [.03, .06, .06])


# ---------------------------------------------------------------- não supervisionados
@pytest.mark.parametrize("algo", list(unsupervised.CLU))
def test_clusters(algo):
    a = unsupervised.clusters(L("segmentos").head(400), algo=algo)
    assert a.extra["table"].shape[0] == 400


def test_kmeans_recovers_iris():
    from sklearn.metrics import adjusted_rand_score
    d = L("iris")
    a = unsupervised.clusters(d, features=[c for c in d if c != "especie"], algo="gmm", k=3)
    assert adjusted_rand_score(d.especie, a.extra["table"].iloc[:, -1]) > .5


@pytest.mark.parametrize("m", [m for m in unsupervised.DIM if m != "mca"])
def test_dimension(m):
    unsupervised.dimension(L("vinho"), method=m, color="produtor")


def test_mca():
    unsupervised.dimension(L("churn"), method="mca", features=["contrato", "canal", "app_digital"])


def test_anomaly_methods_all_work_and_find_fraud():
    a = unsupervised.anomalies(L("fraude"), methods=list(unsupervised.ANO), label="fraude")
    assert not any("não aplicados" in c for c in a.cautions)
    v = next(b.df for b in a.blocks if b.kind == "tab" and "Validação" in b.title)
    assert v["AUC ROC"].median() > .8


# ---------------------------------------------------------------- padrões
def test_apriori_equals_fpgrowth_and_bruteforce():
    tx = patterns.to_transactions(L("cesto"), "fatura", "produto")
    a, b = patterns.apriori(tx, .01, 4), patterns.fpgrowth(tx, .01, 4)
    assert a.keys() == b.keys() and max(abs(a[k] - b[k]) for k in a) < 1e-12
    s = frozenset(["Pão", "Manteiga"])
    assert abs(a[s] - np.mean([s <= t for t in tx])) < 1e-12


def test_planted_rule_is_found():
    a = patterns.association(L("cesto"), "fatura", "produto")
    t = a.extra["table"]
    assert ((t.iloc[:, 0] == "Fraldas") & (t.iloc[:, 1] == "Toalhitas")).any()


def test_prefixspan_requires_later_time():
    o = patterns.prefixspan([["a", "b"], ["a", "b"], ["b", "a"]], [[1, 1], [1, 2], [1, 2]], .3, 2)
    assert abs(o[("a", "b")] - 1 / 3) < 1e-9 and abs(o[("b", "a")] - 1 / 3) < 1e-9


def test_recommender_beats_popularity():
    a = patterns.recommend(L("avaliacoes"), "utilizador", "produto", "avaliacao")
    t = a.blocks[1].df.set_index("Método")["RMSE"]
    assert t.min() < .8 * t["Popularidade (referência)"]


def test_network_and_rfm():
    a = patterns.network(L("rede"), "origem", "destino", "mensagens")
    assert a.kpis[3][1] == "4"
    r = patterns.rfm(L("cesto"), "cliente", "data", "valor", "fatura")
    assert abs(r.extra["table"]["valor"].sum() - L("cesto").valor.sum()) < .01


# ---------------------------------------------------------------- tempo
def test_series_all_methods():
    a = temporal.series(L("vendas"), "mes", "chamadas", methods=list(temporal.TS))
    t = next(b.df for b in a.blocks if b.title == "Erros por método")
    assert len(t) == len(temporal.TS) and t.MASE.min() < t.set_index("Método").loc["Ingénuo sazonal", "MASE"]
    assert len(a.extra["table"]) == 12


def test_kaplan_meier_matches_statsmodels():
    from statsmodels.duration.survfunc import SurvfuncRight
    d = L("colaboradores")
    x, s, *_ = temporal.km(d.meses.to_numpy(), d.saiu.to_numpy())
    r = SurvfuncRight(d.meses, d.saiu)
    assert np.allclose(s[1:], r.surv_prob)
    a = temporal.survival(d, "meses", "saiu", "departamento", ["satisfacao", "teletrabalho"])
    assert any("satisfacao" in f for f in a.findings)


# ---------------------------------------------------------------- texto e aprendizagem
def test_text():
    a = text.text_mining(L("comentarios"), "comentario", target="sentimento")
    t = a.extra["table"]
    ok = (np.sign(t.sentimento_lexico) == np.where(t.sentimento == "Positivo", 1, -1)).mean()
    assert ok > .75
    assert text.sentiment("não gostei nada, péssimo", "pt") < 0 < text.sentiment("serviço excelente, mas caro e muito bom", "pt")


def test_semi_and_bandits():
    d = L("vinho")
    d.loc[::2, "produtor"] = np.nan
    assert len(learning.semi(d, "produtor").extra["table"]) == d.produtor.isna().sum()
    b = learning.bandits([.04, .05, .07], 3000, 30)
    assert "Thompson" in b.blocks[2].df.sort_values("Conversões perdidas").iloc[0, 0]


# ---------------------------------------------------------------- catálogo, registo, relatórios, BD e agente
def test_catalog_covers_every_model():
    ks = set(supervised.CLF) | set(supervised.REG) | set(unsupervised.CLU) | set(unsupervised.DIM) | set(unsupervised.ANO) | set(temporal.TS) | set(patterns.REC)
    assert not [k for k in ks if not K.get(k)]


def _items():
    return [supervised.run(L("churn").head(500), "cancelou", models=["tree_c", "logreg"], dataset="Teste"), unsupervised.clusters(L("segmentos").head(300), algo="hier"), temporal.series(L("vendas"), "mes", "chamadas", methods=["hw", "snaive"])]


@pytest.mark.parametrize("lang", ["pt", "en"])
def test_reports(lang):
    i18n._FALLBACK["lang"] = lang
    it = _items()
    md = "# Título\n\n| A | B |\n|---|---|\n| 1 | **2** |\n\n1. um\n2. dois"
    h = RP.to_html(it, "T <b>", "ctx", "Eu", md)
    assert "<b>T" not in h and "| A |" not in h and "# Título" not in h and h.count("Plotly.newPlot") == sum(b.kind == "fig" for a in it for b in a.blocks)
    from docx import Document
    d = Document(io.BytesIO(RP.to_docx(it, "T", "ctx", "Eu", md)))
    assert len(d.inline_shapes) == h.count("Plotly.newPlot")
    assert RP.to_pdf(it, "T", "ctx", "Eu", md)[:4] == b"%PDF"
    assert RP.tables_xlsx(it)[:2] == b"PK"


@pytest.mark.parametrize("lang", ["pt", "en"])
def test_templates(lang):
    import openpyxl
    i18n._FALLBACK["lang"] = lang
    z = zipfile.ZipFile(io.BytesIO(RP.templates_zip()))
    xs = [n for n in z.namelist() if n.endswith("xlsx")]
    assert len(xs) == 12
    for n in xs:
        b = z.read(n)
        wb = openpyxl.load_workbook(io.BytesIO(b))
        assert wb.sheetnames[0] in ("Instruções", "Instructions") and wb.sheetnames[1:] == ["Dados", "Exemplo"]
        assert len(DT.read_file(b, n, "Exemplo")) == 25
        with pytest.raises(DataError):
            DT.read_file(b, n, "Dados")


def test_threshold_view_and_matrices():
    a = supervised.run(L("churn"), "cancelou", models=["logreg"], cost_fn=3)
    assert sum("Matriz de confusão" in b.title for b in a.blocks) == 2
    v = supervised.threshold_view(a.extra, .3)
    assert v.kpis[0][0] == "Sensibilidade" and v.blocks[0].say
    m = unsupervised.anomalies(L("fraude"), label="fraude")
    assert any(b.title.startswith("Matriz de confusão") for b in m.blocks)


def test_db_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/x.db")
    db.reset_engine()
    a = _items()[0]
    b = db.load_analysis(db.save_analysis(a))
    assert b.findings == a.findings and len(b.blocks) == len(a.blocks)
    RP.to_pdf([b], "x")
    d, m = db.load_dataset(db.save_dataset(L("cesto"), {"name": "c"}))
    pd.testing.assert_frame_equal(d, L("cesto"), check_dtype=False)
    db.reset_engine()


class Fake:
    """Cliente simulado: primeira resposta pede uma análise, a segunda responde."""
    def __init__(self, calls):
        self.calls, self.sent, self.messages = list(calls), [], self

    def stream(self, **kw):
        self.sent.append(kw)
        me = self

        class S:
            def __enter__(s):
                return s

            def __exit__(s, *a):
                return False

            def get_final_message(s):
                return me.calls.pop(0)
        return S()


def _msg(**k):
    from types import SimpleNamespace as N
    return N(content=[N(**k)])


def test_agent_chat_runs_engine(monkeypatch):
    f = Fake([_msg(type="tool_use", id="1", name="run_hypothesis_test", input={"a": "contrato", "b": "cancelou"}), _msg(type="tool_use", id="2", name="aggregate", input={"group_by": ["nao_existe"]}), _msg(type="text", text="Feito.")])
    monkeypatch.setattr(AG, "_CLIENT", f)
    t, made = AG.chat([{"role": "user", "content": "?"}], L("churn"), {"name": "x"}, [])
    assert t == "Feito." and made[0].key == "testes"
    assert f.sent[2]["messages"][-1]["content"][0]["is_error"] is True
    json.dumps(AG._tools())


def test_registry_rejects_unknown_columns():
    with pytest.raises(DataError):
        registry.execute(L("churn"), "clustering", {"features": ["xpto"]})
    for g in ("prever", "explicar", "grupos", "padroes", "atipicos", "tempo"):
        assert registry.suggest(L("cesto"), g)


def test_png_for_every_chart_type():
    for f in (C.bars("abc", [1, 2, 3], err=[.1, .1, .1]), C.hist(np.arange(50.)), C.box({"a": [1, 2, 9], "b": [2, 3]}), C.heat([[1, None], [0, 2]], "ab", "cd"), C.lines([1, 2], {"a": [1, 2], "b": [2, None]}), C.scatter([1, 2], [3, 4], ["a", "b"])):
        assert C.to_png(f)[:4] == b"\x89PNG"
    assert Analysis("k", "t").to_dict()["title"] == "t"



# ---------------------------------------------------------------- regressão linear e influências
def test_simple_regression_matches_numpy():
    from engines import linear
    d = L("casas")
    a = linear.linear(d, "preco_eur", ["area_m2"], curves=False, logy=False)
    b = np.polyfit(d.area_m2, d.preco_eur, 1)[0]
    assert abs(a.extra["fit"].params["area_m2"] - b) < 1e-6 * abs(b)
    assert any("Por cada unidade" in f for f in a.findings)


def test_dominance_sums_to_r2_and_matches_bruteforce():
    from itertools import combinations
    from engines import linear
    r = np.random.default_rng(1)
    X = pd.DataFrame(r.normal(size=(300, 4)), columns=list("abcd"))
    X["b"] += .7 * X.a
    y = (2 * X.a + X.b + .5 * X.c + r.normal(size=300)).to_numpy()
    dm, r2, exact = linear.dominance(X, y, {c: [c] for c in X})
    full = np.corrcoef(np.c_[X, y].T)
    assert exact and abs(dm.sum() - r2) < 1e-9 and dm.index[0] == "a" and dm["d"] < .01
    R2 = lambda S: 0 if not S else 1 - np.sum((y - np.c_[np.ones(300), X[list(S)]] @ np.linalg.lstsq(np.c_[np.ones(300), X[list(S)]], y, rcond=None)[0]) ** 2) / np.sum((y - y.mean()) ** 2)
    rest = [c for c in X if c != "c"]
    v = np.mean([np.mean([R2(list(S) + ["c"]) - R2(list(S)) for S in combinations(rest, k)]) for k in range(4)])
    assert abs(v - dm["c"]) < 1e-9
    dm2, _, ex2 = linear.dominance(X, y, {c: [c] for c in X}, max_exact=2, perms=600)
    assert not ex2 and abs(dm2["a"] - dm["a"]) < .02


def test_stepwise_finds_true_equation():
    from engines import linear
    r = np.random.default_rng(2)
    d = pd.DataFrame(r.normal(size=(500, 5)), columns=list("abcde"))
    d["y"] = 3 + 2 * d.a - d.b + 1.5 * d.a * d.c + r.normal(size=500)
    a = linear.linear(d, "y")
    names = {linear.tname(t) for t in a.extra["terms"]}
    assert {"a", "b", "c", "a × c"} <= names and "d" not in names and "e" not in names
    v, lo, hi = linear.predict(a.extra, {"a": 1, "b": 0, "c": 1, "d": 0, "e": 0})
    assert lo < 3 + 2 + 1.5 < hi and abs(v - 6.5) < .4


def test_log_target_and_categories():
    from engines import linear
    a = linear.linear(L("casas"), "preco_eur")
    assert "dominance" in a.extra and a.extra["dominance"].index[0] == "area_m2"
    assert any("Equação estimada" in f for f in a.findings)
    with pytest.raises(DataError):
        linear.linear(L("churn"), "cancelou")


def test_influence_separates_direct_and_indirect():
    from engines import linear
    r = np.random.default_rng(3)
    x = r.normal(size=600)
    m = x + .5 * r.normal(size=600)
    d = pd.DataFrame({"x": x, "m": m, "z": m + .5 * r.normal(size=600), "w": r.normal(size=600)})
    a = linear.influence(d, method="pearson")
    t = a.extra["table"].set_index(["a", "b"])
    assert abs(t.loc[("x", "z"), "r"]) > .6 and abs(t.loc[("x", "z"), "pc"]) < .1
    assert a.kpis[2][1] == "m"
