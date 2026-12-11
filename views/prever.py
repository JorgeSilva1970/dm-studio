"""Prever: classificação, regressão, explicação de casos, séries temporais e sobrevivência."""
import io

import pandas as pd
import streamlit as st

from core import data as DT
from core import ui
from core.i18n import tr
from core.result import DataError, num


def _supervised(task):
    from engines import supervised as S
    clf = task == "clf"
    page = "classificacao" if clf else "regressao"
    if clf:
        ui.header("🏷️", "Classificação", "Classification", "Prevê uma **categoria** (cancela ou não, fraude ou não, tipo de cliente). Compara vários modelos por validação cruzada e avalia o melhor em dados que nunca viu.", "Predicts a **category**. Compares several models by cross-validation and evaluates the best on unseen data.")
    else:
        ui.header("📈", "Regressão", "Regression", "Prevê um **número** (preço, procura, custo). Compara vários modelos por validação cruzada e avalia o melhor em dados que nunca viu.", "Predicts a **number**. Compares several models by cross-validation and evaluates the best on unseen data.")
    ui.demo_bar(page)
    w, df = ui.Ctl(page), ui.D()
    k = DT.kinds(df)
    cand = [c for c in df if (k[c] in ("bin", "cat") or (k[c] == "num" and df[c].nunique() <= 20)) and df[c].nunique() <= 20] if clf else [c for c in df if k[c] == "num"]
    if not cand:
        st.info(tr("Não há nenhuma coluna adequada como alvo. Altere o tipo de uma coluna na página Preparação ou abra uma base de demonstração.", "No column is suitable as target. Change a column's type in Preparation or open a demo dataset."))
        return
    g = ["cancelou", "fraude", "diagnostico", "especie", "produtor", "sentimento", "converteu", "target", "alvo", "churn"] if clf else ["preco", "progressao", "valor_reclamado", "gasto_posterior", "target", "alvo"]
    c = st.columns([2, 5])
    t = w.select("t", tr("Variável-alvo (o que quer prever)", "Target (what to predict)"), cand, next((x for q in g for x in cand if q in str(x).lower()), cand[-1]), where=c[0])
    fs = [x for x in DT.default_features(df) if x != t]
    f = w.multi(f"f_{t}", tr("Variáveis explicativas", "Features"), fs, where=c[1], help=tr("Retire variáveis que só se conhecem depois do acontecimento. Identificadores e textos livres já estão excluídos.", "Remove variables only known after the event. Identifiers and free text are already excluded."))
    av = S.available(task)
    ms = w.multi("m", tr("Modelos a comparar", "Models to compare"), [m for m in av if not m.startswith("dummy")], [m for m in S.DEFAULT[task] if not m.startswith("dummy")], S.name, help=tr("A referência simples é sempre incluída. Os modelos mais lentos são: ", "The simple baseline is always included. Slowest models: ") + ", ".join(S.name(m) for m in av if m in S.SLOW))
    kw, params = {}, {}
    with st.expander(tr("⚙️ Validação, métrica e hiperparâmetros", "⚙️ Validation, metric and hyperparameters")):
        c = st.columns(3)
        binary = clf and df[t].nunique() == 2
        mt = (["roc_auc", "average_precision", "balanced_accuracy", "f1_macro", "accuracy", "neg_log_loss"] if binary else ["f1_macro", "balanced_accuracy", "accuracy", "neg_log_loss"]) if clf else ["r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"]
        kw["metric"] = w.select(f"mt{binary}", tr("Métrica para escolher o modelo", "Metric to choose the model"), mt, mt[0], lambda m: tr(*S.METRICS[m]), where=c[0])
        kw["folds"] = w.slider("fo", tr("Partições da validação cruzada", "Cross-validation folds"), 3, 10, 5, where=c[1])
        kw["test_size"] = w.slider("ts", tr("Parte reservada para teste", "Share held out for test"), .1, .4, .25, .05, where=c[2])
        o = {"random": tr("Aleatória", "Random"), "time": tr("Temporal (treina no passado, testa no futuro)", "Time-based (train on past, test on future)"), "group": tr("Por grupos (o mesmo grupo nunca está nos dois lados)", "By group (a group is never on both sides)")}
        kw["split"] = w.select("sp", tr("Separação treino/teste", "Train/test split"), o, "random", o.get, where=c[0], help=tr("Use a temporal para prever o futuro e a de grupos quando há várias linhas da mesma pessoa, loja ou máquina.", "Use time-based to predict the future, and by group when the same person, store or machine has several rows."))
        if kw["split"] != "random":
            op = [x for x in df if (k[x] in ("date", "num") if kw["split"] == "time" else k[x] in ("cat", "id", "bin", "num"))]
            kw["split_col"] = w.select("sc" + kw["split"], tr("Coluna da separação", "Split column"), op, where=c[1])
        kw["max_rows"] = w.number("mr", tr("Máximo de linhas usadas", "Maximum rows used"), 3000, 200, 50000, 500, where=c[2], help=tr("Aumente se o servidor tiver capacidade. No plano gratuito do Render, mantenha até 3000.", "Increase if the server can handle it. On Render's free plan keep up to 3000."))
        kw["tune"] = w.toggle("tu", tr("Afinar hiperparâmetros do melhor modelo", "Tune the best model's hyperparameters"), help=tr("Procura aleatória com 12 combinações; mais lento.", "Random search over 12 combinations; slower."))
        if clf:
            kw["balanced"] = w.toggle("ba", tr("Equilibrar classes (dar mais peso à classe rara)", "Balance classes (weight the rare class more)"))
        if binary:
            c = st.columns(3)
            vals = sorted({(str(int(v)) if isinstance(v, float) and v == int(v) else str(v)) for v in df[t].dropna().unique()})
            kw["positive"] = w.select(f"po{t}", tr("Classe de interesse", "Class of interest"), vals, next((v for v in vals if v.lower() in ("sim", "1", "yes", "malignant", "positivo")), vals[-1]), where=c[0])
            kw["cost_fp"] = w.number("fp", tr("Custo de um falso alarme (FP)", "Cost of a false alarm (FP)"), 1.0, 0.01, where=c[1])
            kw["cost_fn"] = w.number("fn", tr("Custo de um caso falhado (FN)", "Cost of a missed case (FN)"), 3.0, 0.01, where=c[2], help=tr("A razão entre os dois custos define a partir de que probabilidade vale a pena agir.", "The ratio between costs sets the probability above which acting pays off."))
        hp = [m for m in ms if m in S.PARAMS]
        if hp:
            st.markdown(tr("**Hiperparâmetros**", "**Hyperparameters**"))
            for m in hp:
                cc = st.columns([2, 2, 2, 2])
                cc[0].markdown(f"{S.name(m)}")
                params[m] = {}
                for j, (pn, (pt, en, ty, d, lo, hi)) in enumerate(S.PARAMS[m].items()):
                    params[m][pn] = ty(w.number(f"hp_{m}_{pn}", tr(pt, en), d, lo, hi, where=cc[j + 1], format=None if ty is int else "%.3f"))
    ui.theory_panel(page)
    a = ui.run(page, lambda p: S.run(df, t, f, task, ms, params=params, dataset=ui.name(), progress=p, **kw), tr("▶️ Treinar e comparar modelos", "▶️ Train and compare models"), progress=True, disabled=not (f and ms))
    if a is not None and "pipe" in a.extra and clf and len(a.extra["classes"]) == 2:
        _threshold(a.extra)
    if a is not None and "pipe" in a.extra:
        st.page_link(st.session_state["_pages"]["explicar"], label=tr("Seguir para Explicar e prever →", "Continue to Explain & predict →"))


def _threshold(ex):
    from core import charts as C
    from engines import supervised as S
    import numpy as np
    st.divider()
    st.subheader(tr("🎚️ Explorar o limiar de decisão", "🎚️ Explore the decision threshold"))
    st.markdown(tr(f"Mova o limiar e veja a matriz de confusão e as métricas mudarem. A partir desta probabilidade, o caso é classificado como «{ex['classes'][1]}».", f"Move the threshold and watch the confusion matrix and metrics change. Above this probability the case is labelled “{ex['classes'][1]}”."))
    k = f"thr_{st.session_state.dv}_{ex['model']}_{id(ex['pipe'])}"
    th = st.slider(tr("Limiar", "Threshold"), 0.01, 0.99, float(round(ex["threshold"], 2)), 0.01, key=k)
    a = S.threshold_view(ex, th, ui.name())
    for c, (l, v, h) in zip(st.columns(5), a.kpis):
        c.metric(l, v, help=h or None)
    l, r = st.columns([5, 5], gap="large")
    with l:
        ui.plot(a.blocks[0].fig, "thr_cm", "matriz_confusao")
    with r:
        p = S.predictor(ex)(ex["X_test"])
        y = ex["y_test"]
        cfp, cfn = ex["costs"]
        g = np.linspace(.01, .99, 99)
        f = C.lines(g, {tr("Sensibilidade", "Recall"): [((p >= t) & (y == 1)).sum() / max(y.sum(), 1) for t in g], tr("Precisão", "Precision"): [((p >= t) & (y == 1)).sum() / max((p >= t).sum(), 1) for t in g]}, tr("Limiar", "Threshold"), "", 340)
        C.ref_line(f, x=th, label=f" {th:.2f}")
        ui.plot(f, "thr_curve", "limiar")
        st.caption(a.blocks[0].say + " " + a.blocks[0].read)
    st.caption("⚠️ " + a.cautions[0])
    if st.button(tr("➕ Juntar esta matriz ao relatório", "➕ Add this matrix to the report"), key="thr_add"):
        st.session_state.basket.append(a)
        st.toast(tr("Juntado ao relatório ✅", "Added to report ✅"))


def classificacao():
    _supervised("clf")


def regressao():
    _supervised("reg")


def explicar():
    from engines import supervised as S
    ui.header("🔬", "Explicar e prever", "Explain & predict", "Veja porque é que o modelo decide cada caso, simule alterações, verifique se trata os grupos de forma semelhante e aplique-o a dados novos.", "See why the model decides each case, simulate changes, check it treats groups alike and apply it to new data.")
    R = {k: st.session_state.results[k] for k in ("classificacao", "regressao") if k in st.session_state.results and "pipe" in st.session_state.results[k].extra}
    if not R:
        st.info(tr("Treine primeiro um modelo em **Classificação** ou **Regressão**. O modelo fica disponível nesta sessão até os dados mudarem.", "First train a model in **Classification** or **Regression**. It stays available in this session until the data changes."))
        c = st.columns(3)
        c[0].page_link(st.session_state["_pages"]["classificacao"])
        c[1].page_link(st.session_state["_pages"]["regressao"])
        return
    ui.theory_panel("explicar")
    k = st.selectbox(tr("Modelo treinado", "Trained model"), list(R), format_func=lambda x: f"{R[x].title} · {S.name(R[x].extra['model'])}")
    ex = R[k].extra
    X = ex["X_test"]
    t = st.tabs([tr("🔬 Explicar um caso", "🔬 Explain a case"), tr("🎛️ Simular", "🎛️ Simulate"), tr("⚖️ Auditoria por grupo", "⚖️ Group audit"), tr("📥 Prever dados novos", "📥 Predict new data")])
    with t[0]:
        p = S.predictor(ex)(X)
        o = {"max": tr("Previsão mais alta", "Highest prediction"), "min": tr("Previsão mais baixa", "Lowest prediction"), "pick": tr("Escolher pelo número", "Choose by number")}
        c = st.columns(2)
        h = c[0].selectbox(tr("Caso do conjunto de teste", "Test set case"), list(o), format_func=o.get)
        i = int(p.argmax()) if h == "max" else int(p.argmin()) if h == "min" else c[1].number_input(tr("Número do caso", "Case number"), 1, len(X), 1) - 1
        st.dataframe(X.iloc[[i]], hide_index=True, width="stretch")
        ui.run("explicar_caso", lambda: S.explain_case(ex, X.iloc[[i]], ui.name(), f"{tr('caso', 'case')} {i + 1}"), tr("🔬 Explicar este caso", "🔬 Explain this case"))
    with t[1]:
        st.markdown(tr("Altere os valores e veja a previsão mudar. É uma simulação do modelo, não uma garantia de efeito real.", "Change the values and watch the prediction. It simulates the model, not a guaranteed real effect."))
        imp = list(ex["importance"]["var"])
        row, cs = {}, st.columns(4)
        for j, c in enumerate(imp):
            s = ex["X_train"][c]
            b = cs[j % 4]
            if s.dtype == object:
                v = list(s.value_counts().index[:60])
                row[c] = b.selectbox(c, v, key=f"sim_{k}_{c}_{st.session_state.dv}")
            else:
                row[c] = b.number_input(c, value=float(s.median()), key=f"sim_{k}_{c}_{st.session_state.dv}", help=f"{tr('Treino', 'Train')}: {num(s.min(), 2)} – {num(s.max(), 2)}")
        Z = pd.DataFrame([row])[list(X.columns)].astype(ex["X_train"].dtypes.to_dict())
        base = ex["X_train"].iloc[[0]].copy()
        for c in X:
            base[c] = ex["X_train"][c].mode().iloc[0] if X[c].dtype == object else float(ex["X_train"][c].median())
        f = S.predictor(ex)
        v, v0 = float(f(Z)[0]), float(f(base)[0])
        if ex["task"] == "clf":
            st.metric(tr("Probabilidade de ", "Probability of ") + f"«{ex['classes'][-1]}»", f"{100 * v:.1f}%", f"{100 * (v - v0):+.1f} pp {tr('face ao caso típico', 'vs typical case')}", delta_color="off")
        else:
            st.metric(ex["target"], num(v, 2), f"{v - v0:+.2f} {tr('face ao caso típico', 'vs typical case')}", delta_color="off")
        out = [c for c in X if X[c].dtype != object and not ex["X_train"][c].min() <= row[c] <= ex["X_train"][c].max()]
        if out:
            st.warning(tr(f"Fora da gama de treino (extrapolação pouco fiável): {', '.join(out)}.", f"Outside the training range (unreliable extrapolation): {', '.join(out)}."))
    with t[2]:
        g = [c for c in X if X[c].nunique() <= 8 or X[c].dtype != object]
        c = st.selectbox(tr("Comparar o desempenho por", "Compare performance by"), g)
        s = X[c]
        if s.dtype != object and s.nunique() > 8:
            s = DT.qbins(s, 3).fillna(tr("(em falta)", "(missing)"))
        ui.run("auditoria", lambda: S.group_audit(ex, s, ui.name()), tr("⚖️ Auditar", "⚖️ Audit"))
    with t[3]:
        st.markdown(tr("Carregue um ficheiro com as mesmas colunas: ", "Upload a file with the same columns: ") + ", ".join(f"`{c}`" for c in ex["features"]))
        up = st.file_uploader(tr("Dados novos", "New data"), type=["csv", "xlsx", "txt"], key="newdata")
        if up:
            try:
                r = S.score_new(ex, DT.read_file(up.getvalue(), up.name))
                st.success(tr(f"{num(len(r))} casos previstos.", f"{num(len(r))} cases predicted."))
                st.dataframe(r.head(200), width="stretch")
                from core.report import xlsx
                st.download_button(tr("⬇️ Previsões (Excel)", "⬇️ Predictions (Excel)"), lambda: xlsx({"Previsoes": r}), "previsoes.xlsx", on_click="ignore")
            except DataError as e:
                st.warning(str(e))
            except Exception as e:
                st.error(tr(f"Não foi possível prever: {e}", f"Could not predict: {e}"))
        with st.expander(tr("Descarregar o modelo treinado", "Download the trained model")):
            import sklearn

            def dump():
                import joblib
                b = io.BytesIO()
                joblib.dump({"pipeline": ex["pipe"], "features": ex["features"], "classes": ex["classes"], "threshold": ex["threshold"], "sklearn": sklearn.__version__}, b)
                return b.getvalue()
            st.caption(tr(f"Ficheiro joblib com a pipeline completa; abra-o com scikit-learn {sklearn.__version__}. Por segurança, só abra ficheiros joblib de origem conhecida.", f"Joblib file with the full pipeline; open with scikit-learn {sklearn.__version__}. For safety only open joblib files from known sources."))
            st.download_button(tr("⬇️ Modelo (.joblib)", "⬇️ Model (.joblib)"), dump, "modelo.joblib", on_click="ignore")


def series():
    from engines import temporal as T
    ui.header("📅", "Séries temporais e previsão", "Time series & forecasting", "Decompõe tendência e sazonalidade, compara métodos simulando previsões no passado e projeta os próximos períodos com intervalo.", "Decomposes trend and seasonality, compares methods by simulating past forecasts and projects the next periods with an interval.")
    ui.demo_bar("series")
    w, df = ui.Ctl("series"), ui.D()
    k = DT.kinds(df)
    da, nu = [c for c in df if k[c] == "date"], DT.numeric_cols(df)
    if not da or not nu:
        st.info(tr("São precisas uma coluna de data e uma numérica.", "A date column and a numeric column are needed."))
        return
    c = st.columns(5)
    d = w.select("d", tr("Data", "Date"), da, where=c[0])
    v = w.select("v", tr("Valor", "Value"), nu, ui.guess(df, "chamadas", "valor", "vendas", "total", "sales", among=nu), where=c[1])
    fq = w.select("f", tr("Frequência", "Frequency"), T.FREQ, None, lambda x: tr(T.FREQ[x][0], T.FREQ[x][1]), none=tr("(automático)", "(automatic)"), where=c[2], help=tr("Vazio = detetada automaticamente.", "Empty = detected automatically."))
    o = {"sum": tr("Soma", "Sum"), "mean": tr("Média", "Mean")}
    ag = w.select("a", tr("Agregar por período", "Aggregate by period"), o, "sum", o.get, where=c[3])
    h = w.number("h", tr("Períodos a prever", "Periods to forecast"), 12, 1, 120, 1, where=c[4])
    with st.expander(tr("⚙️ Métodos e validação", "⚙️ Methods and validation")):
        ms = w.multi("m", tr("Métodos", "Methods"), T.TS, ["naive", "snaive", "ses", "holt", "hw", "theta", "arima", "sarima", "linear", "comb"], lambda x: tr(*T.TS[x]))
        c = st.columns(3)
        win = w.slider("w", tr("Simulações no passado", "Past simulations"), 2, 8, 4, where=c[0])
        lv = w.slider("l", tr("Nível do intervalo", "Interval level"), .5, .98, .9, .01, where=c[1])
        se = w.number("s", tr("Períodos por ciclo (0 = automático)", "Periods per cycle (0 = auto)"), 0, 0, 366, 1, where=c[2])
    ui.theory_panel("series")
    ui.run("series", lambda p: T.series(df, d, v, fq, ag, int(h), int(se) or None, list(ms), win, lv, ui.name(), p), progress=True)


def sobrevivencia():
    from engines import temporal as T
    ui.header("⏳", "Análise de sobrevivência", "Survival analysis", "Quanto tempo até o cliente cancelar, a máquina avariar ou o colaborador sair? Usa corretamente os casos em que ainda não aconteceu.", "How long until the customer leaves, the machine fails or the employee quits? Properly uses cases where it has not happened yet.")
    ui.demo_bar("sobrevivencia")
    w, df = ui.Ctl("sobrevivencia"), ui.D()
    k = DT.kinds(df)
    nu, bi = [c for c in df if k[c] == "num"], [c for c in df if k[c] == "bin"]
    if not nu or not bi:
        st.info(tr("São precisas uma coluna de tempo (numérica) e uma de acontecimento (dois valores).", "A numeric time column and a two-valued event column are needed."))
        return
    c = st.columns(3)
    t = w.select("t", tr("Tempo de observação", "Observation time"), nu, ui.guess(df, "meses", "tempo", "dias", "duracao", "antiguidade", "time", among=nu), where=c[0])
    e = w.select("e", tr("Acontecimento (ocorreu?)", "Event (occurred?)"), bi, ui.guess(df, "saiu", "cancelou", "evento", "event", "churn", among=bi), where=c[1])
    g = w.select("g", tr("Comparar grupos (opcional)", "Compare groups (optional)"), [x for x in df if k[x] in ("cat", "bin", "num") and x not in (t, e)], ui.guess(df, "departamento", "contrato"), none=True, where=c[2])
    cv = w.multi("c", tr("Variáveis do modelo de Cox", "Cox model variables"), [x for x in DT.default_features(df) if x not in (t, e) and k[x] != "date"])
    ui.theory_panel("sobrevivencia")
    ui.run("sobrevivencia", lambda: T.survival(df, t, e, g, cv, dataset=ui.name()))


def regressao_linear():
    from engines import linear as LN
    ui.header("📐", "Regressão linear simples e múltipla", "Simple & multiple linear regression", "Equação que relaciona um valor numérico com uma ou várias variáveis. Mostra **que variável mais influencia** o resultado, procura a **equação mais eficiente** (com curvas e interações, se compensarem) e inclui uma calculadora de cenários.",
              "Equation relating a number to one or several variables. Shows **which variable most influences** the outcome, searches for the **most efficient equation** (with curves and interactions when worthwhile) and includes a scenario calculator.")
    ui.demo_bar("linear")
    w, df = ui.Ctl("linear"), ui.D()
    k = DT.kinds(df)
    ys = [c for c in df if k[c] == "num" and df[c].nunique() > 2]
    if not ys:
        st.info(tr("É precisa uma variável numérica contínua como resultado. Para sim/não use a Classificação.", "A continuous numeric outcome is needed. For yes/no use Classification."))
        return
    c = st.columns([2, 5])
    t = w.select("t", tr("Variável dependente (o resultado)", "Dependent variable (the outcome)"), ys, ui.guess(df, "preco", "progressao", "gasto_post", "valor", "premio", among=ys), where=c[0])
    fs = [x for x in DT.default_features(df) if x != t and k[x] not in ("date",)]
    f = w.multi(f"f{t}", tr("Variáveis explicativas (uma = regressão simples; várias = múltipla)", "Predictors (one = simple regression; several = multiple)"), fs, where=c[1])
    c = st.columns(3)
    sr = w.toggle("s", tr("Procurar a equação mais eficiente", "Search for the most efficient equation"), True, where=c[0], help=tr("Seleção passo a passo validada em dados novos.", "Stepwise selection validated on new data."))
    cv = w.toggle("c", tr("Considerar curvas e interações", "Consider curves and interactions"), True, where=c[1])
    o = {"bic": tr("BIC (equações mais simples)", "BIC (simpler equations)"), "aic": tr("AIC (equações mais completas)", "AIC (fuller equations)")}
    cr = w.select("k", tr("Critério de seleção", "Selection criterion"), o, "bic", o.get, where=c[2])
    ui.theory_panel("linear")
    a = ui.run("linear", lambda: LN.linear(df, t, f, sr, cr, cv, dataset=ui.name()), disabled=not f)
    if a is not None and "fit" in a.extra:
        _calculator(a.extra)


def _calculator(ex):
    from engines import linear as LN
    st.divider()
    st.subheader(tr("🧮 Calculadora de cenários", "🧮 Scenario calculator"))
    st.markdown(tr("Altere os valores e veja o resultado previsto pela equação final, com o intervalo onde deve cair um caso individual (95%).", "Change the values and see the prediction from the final equation, with the 95% range for an individual case."))
    d = ex["data"]
    row, cs = {}, st.columns(4)
    for j, c in enumerate(ex["features"]):
        s = d[c]
        key = f"calc_{st.session_state.dv}_{id(ex['fit'])}_{c}"
        if pd.api.types.is_numeric_dtype(s):
            row[c] = cs[j % 4].number_input(c, value=float(round(s.median(), 4)), key=key, help=f"{tr('Nos dados', 'In data')}: {num(s.min(), 2)} – {num(s.max(), 2)}")
        else:
            row[c] = cs[j % 4].selectbox(c, list(s.astype(str).value_counts().index), key=key)
    v, lo, hi = LN.predict(ex, row)
    st.metric(tr("Valor previsto de ", "Predicted ") + ex["target"], num(v, 2), tr(f"95% dos casos individuais entre {num(lo, 2)} e {num(hi, 2)}", f"95% of individual cases between {num(lo, 2)} and {num(hi, 2)}"), delta_color="off")
    out = [c for c in ex["features"] if pd.api.types.is_numeric_dtype(d[c]) and not d[c].min() <= row[c] <= d[c].max()]
    if out:
        st.warning(tr(f"Fora da gama observada (extrapolação pouco fiável): {', '.join(out)}.", f"Outside the observed range (unreliable extrapolation): {', '.join(out)}."))
