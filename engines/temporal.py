"""Séries temporais (decomposição, previsão, validação com origem móvel) e análise de sobrevivência."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from core import charts as C
from core.data import make_X, need, qbins, split_types
from core.i18n import tr
from core.result import Analysis, DataError, join, num, pct, pval

TS = {"naive": ("Ingénuo (último valor)", "Naive (last value)"), "snaive": ("Ingénuo sazonal", "Seasonal naive"), "drift": ("Deriva (tendência média)", "Drift"), "ma": ("Média móvel", "Moving average"), "ses": ("Alisamento exponencial simples", "Simple exponential smoothing"), "holt": ("Holt (tendência amortecida)", "Holt (damped trend)"), "hw": ("Holt-Winters (tendência e sazonalidade)", "Holt-Winters (trend and seasonality)"),
      "theta": ("Theta", "Theta"), "arima": ("ARIMA (ordem automática)", "ARIMA (auto order)"), "sarima": ("SARIMA (ordem automática)", "SARIMA (auto order)"), "linear": ("Regressão: tendência + sazonalidade", "Regression: trend + seasonality"), "ml": ("Gradient boosting com desfasamentos", "Gradient boosting with lags"), "comb": ("Combinação (mediana dos métodos)", "Combination (median of methods)")}
FREQ = {"D": ("Diária", "Daily", 7), "W": ("Semanal", "Weekly", 52), "MS": ("Mensal", "Monthly", 12), "QS": ("Trimestral", "Quarterly", 4), "YS": ("Anual", "Yearly", 1), "h": ("Horária", "Hourly", 24)}


def to_series(df, date, value, freq=None, agg="sum"):
    d = df[[date, value]].dropna()
    if not pd.api.types.is_datetime64_any_dtype(d[date]):
        raise DataError(tr(f"{date} deve ser uma data. Altere o tipo na página Preparação.", f"{date} must be a date. Change its type in Preparation."))
    if not pd.api.types.is_numeric_dtype(d[value]):
        raise DataError(tr(f"{value} deve ser numérica.", f"{value} must be numeric."))
    if not freq:
        g = d[date].drop_duplicates().sort_values().diff().median()
        h = g.total_seconds() / 3600 if pd.notna(g) else 24
        freq = "h" if h < 12 else "D" if h < 100 else "W" if h < 400 else "MS" if h < 1500 else "QS" if h < 4000 else "YS"
    s = d.set_index(date)[value].resample(freq)
    n = s.count()
    s = getattr(s, agg)()
    s = s.where(n > 0)
    miss = int(s.isna().sum())
    return s.interpolate(limit_direction="both").astype(float), freq, miss


def _auto_arima(y, m, seasonal):
    """Procura em grelha reduzida por AICc; diferenciação decidida por testes (KPSS) e força sazonal."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import kpss
    D = 1 if seasonal and m > 1 and _strength(y, m)[1] > .5 else 0
    z = y[m:] - y[:-m] if D else y
    d = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while d < 2 and len(z) > 10 and np.std(z) > 0 and kpss(z, nlags="auto")[1] < .05:
            z, d = np.diff(z), d + 1
        best = None
        S = [(0, 0), (1, 0), (0, 1)] if seasonal and m > 1 else [(0, 0)]
        for p, q in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]:
            for P, Q in S:
                try:
                    r = SARIMAX(y, order=(p, d, q), seasonal_order=(P, D, Q, m) if seasonal and m > 1 else (0, 0, 0, 0), trend="c" if d + D == 0 else None, enforce_stationarity=False, enforce_invertibility=False).fit(disp=0, maxiter=60)
                except Exception:
                    continue
                a = r.aicc
                if np.isfinite(a) and (best is None or a < best[0]):
                    best = (a, (p, d, q), (P, D, Q, m))
    return best[1:] if best else ((0, 1, 1), (0, 0, 0, m))


def _strength(y, m):
    """Força da tendência e da sazonalidade (Wang, Smith e Hyndman, 2006), com STL."""
    from statsmodels.tsa.seasonal import STL
    if m < 2 or len(y) < 2 * m + 1:
        return (np.nan, 0.0)
    r = STL(np.asarray(y), period=m, robust=True).fit()
    v = np.var(r.resid)
    return max(0, 1 - v / max(np.var(r.trend + r.resid), 1e-12)), max(0, 1 - v / max(np.var(r.seasonal + r.resid), 1e-12))


def _ml(y, h, m):
    from sklearn.ensemble import HistGradientBoostingRegressor
    L = sorted({l for l in (1, 2, 3, m, m + 1) if l < len(y) // 3}) or [1]
    k = max(L)
    s0 = m if m > 1 and len(y) > 3 * m else 1
    # modela a diferença sazonal para poder extrapolar tendência
    z = y[s0:] - y[:-s0]
    if len(z) <= k + 10:
        return np.full(h, y[-1])
    row = lambda v, t: [v[t - l] for l in L] + [np.mean(v[t - k:t]), t % m if m > 1 else 0]
    X = np.array([row(z, t) for t in range(k, len(z))])
    g = HistGradientBoostingRegressor(max_iter=80, learning_rate=.08, max_leaf_nodes=8, min_samples_leaf=max(5, len(X) // 20), random_state=0).fit(X, z[k:])
    v, o = list(z), list(y)
    for _ in range(h):
        v.append(g.predict([row(np.array(v), len(v))])[0])
        o.append(o[-s0] + v[-1])
    return np.array(o[-h:])


def forecast(y, h, method, m, orders=None, others=None):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing as ES
    y = np.asarray(y, float)
    n = len(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "naive":
            return np.full(h, y[-1])
        if method == "snaive":
            return np.resize(y[-m:], h) if m > 1 and n >= m else np.full(h, y[-1])
        if method == "drift":
            return y[-1] + np.arange(1, h + 1) * (y[-1] - y[0]) / (n - 1)
        if method == "ma":
            return np.full(h, y[-max(3, min(m, 12)):].mean())
        if method == "ses":
            return ES(y, initialization_method="estimated").fit().forecast(h)
        if method == "holt":
            return ES(y, trend="add", damped_trend=True, initialization_method="estimated").fit().forecast(h)
        if method == "hw":
            if m < 2 or n < 2 * m + 2:
                raise ValueError("season")
            c = []
            for s in (["add", "mul"] if (y > 0).all() else ["add"]):
                f = ES(y, trend="add", damped_trend=True, seasonal=s, seasonal_periods=m, initialization_method="estimated").fit()
                c.append((f.aicc, f))
            return min(c, key=lambda x: x[0])[1].forecast(h)
        if method == "theta":
            from statsmodels.tsa.forecasting.theta import ThetaModel
            return np.asarray(ThetaModel(pd.Series(y), period=m if m > 1 and n >= 2 * m else 1, deseasonalize=m > 1 and n >= 2 * m, use_test=False).fit().forecast(h))
        if method in ("arima", "sarima"):
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            if method == "sarima" and (m < 2 or n < 2 * m + 4):
                raise ValueError("season")
            o, so = (orders or {}).get(method) or _auto_arima(y, m, method == "sarima")
            return SARIMAX(y, order=o, seasonal_order=so if method == "sarima" else (0, 0, 0, 0), trend="c" if o[1] + (so[1] if method == "sarima" else 0) == 0 else None, enforce_stationarity=False, enforce_invertibility=False).fit(disp=0, maxiter=80).forecast(h)
        if method == "linear":
            t = np.arange(n + h)
            X = np.c_[np.ones(n + h), t, *([np.eye(m)[t % m][:, 1:]] if 1 < m <= 60 and n > 2 * m else [])]
            b = np.linalg.lstsq(X[:n], y, rcond=None)[0]
            return X[n:] @ b
        if method == "ml":
            return _ml(y, h, m)
    raise KeyError(method)


def series(df, date, value, freq=None, agg="sum", horizon=12, season=None, methods=None, windows=4, level=.9, dataset="", progress=None) -> Analysis:
    from statsmodels.tsa.seasonal import STL
    from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
    s, freq, miss = to_series(df, date, value, freq, agg)
    # último período possivelmente incompleto
    n = len(s)
    m = season or FREQ[freq][2]
    if n < 16:
        raise DataError(tr(f"São precisos pelo menos 16 períodos; há {n}.", f"At least 16 periods are needed; there are {n}."))
    horizon = int(min(horizon, n // 3))
    if n < 2 * m + horizon:
        m = 1
    y = s.to_numpy()
    if np.std(y) == 0:
        raise DataError(tr("A série é constante.", "The series is constant."))
    A = Analysis("series", tr("Série temporal", "Time series") + f": {value}", dataset, {"date": date, "value": value, "freq": freq, "agg": agg, "horizon": horizon, "season": m, "windows": windows})
    A.kpi(tr("Períodos", "Periods"), f"{n} ({tr(FREQ[freq][0], FREQ[freq][1]).lower()})")
    ft, fs = _strength(y, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pa, pk = adfuller(y)[1], kpss(y, nlags="auto")[1]
    if m > 1:
        r = STL(y, period=m, robust=True).fit()
        A.add_fig(tr("Série e tendência", "Series and trend"), C.lines(s.index, {value: y, tr("Tendência (STL)", "Trend (STL)"): r.trend}, "", value), tr("A linha de tendência resulta de retirar a sazonalidade e o ruído (decomposição STL).", "The trend line removes seasonality and noise (STL decomposition)."), tr(f"A tendência passa de {num(r.trend[0], 1)} para {num(r.trend[-1], 1)} ({pct(r.trend[-1] / r.trend[0] - 1, 0)})." if r.trend[0] > 0 else "", f"The trend moves from {num(r.trend[0], 1)} to {num(r.trend[-1], 1)} ({pct(r.trend[-1] / r.trend[0] - 1, 0)})." if r.trend[0] > 0 else ""))
        A.kpi(tr("Força da tendência", "Trend strength"), num(ft, 2), tr("0 a 1.", "0 to 1."))
        A.kpi(tr("Força da sazonalidade", "Seasonal strength"), num(fs, 2), tr("0 a 1; acima de 0,6 é forte.", "0 to 1; above 0.6 is strong."))
        if freq in ("MS", "D", "QS", "h") and m == FREQ[freq][2]:
            k = {"MS": s.index.month, "D": s.index.day_of_week, "QS": s.index.quarter, "h": s.index.hour}[freq]
            nm = {"MS": tr("Jan Fev Mar Abr Mai Jun Jul Ago Set Out Nov Dez", "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec").split(), "D": tr("Seg Ter Qua Qui Sex Sáb Dom", "Mon Tue Wed Thu Fri Sat Sun").split(), "QS": ["T1", "T2", "T3", "T4"], "h": [f"{i}h" for i in range(24)]}[freq]
            g = pd.Series(r.seasonal).groupby(np.asarray(k)).mean()
            lab = [nm[i - 1] if freq in ("MS", "QS") else nm[i] for i in g.index]
            hi, lo = int(g.to_numpy().argmax()), int(g.to_numpy().argmin())
            A.add_fig(tr("Padrão sazonal", "Seasonal pattern"), C.bars(lab, g, y=tr("Desvio face à tendência", "Deviation from trend"), horizontal=False, colors=[C.PAL[0] if v >= 0 else C.PAL[1] for v in g]), tr("Quanto cada período do ciclo fica, em média, acima (azul) ou abaixo (laranja) da tendência.", "How far each period sits above (blue) or below (orange) the trend."), tr(f"O pico é **{lab[hi]}** (+{num(g.iloc[hi], 1)}) e o mínimo **{lab[lo]}** ({num(g.iloc[lo], 1)}).", f"The peak is **{lab[hi]}** (+{num(g.iloc[hi], 1)}) and the low **{lab[lo]}** ({num(g.iloc[lo], 1)})."))
            if fs > .4:
                A.find(tr(f"Sazonalidade {'forte' if fs > .6 else 'moderada'}: pico em **{lab[hi]}** e mínimo em **{lab[lo]}**.", f"{'Strong' if fs > .6 else 'Moderate'} seasonality: peak in **{lab[hi]}**, low in **{lab[lo]}**."))
        mad = 1.4826 * np.median(np.abs(r.resid - np.median(r.resid)))
        ou = np.where(np.abs(r.resid) > 4 * mad)[0] if mad > 0 else []
        if 0 < len(ou) < .1 * n:
            A.find(tr(f"Períodos atípicos: {join([f'{s.index[i]:%Y-%m-%d}' for i in ou[:6]])}. Verifique se houve um acontecimento especial.", f"Unusual periods: {join([f'{s.index[i]:%Y-%m-%d}' for i in ou[:6]])}. Check for a special event."))
        A.models.append("stl")
    else:
        A.add_fig(tr("Série", "Series"), C.lines(s.index, {value: y}, "", value), tr("Evolução ao longo do tempo.", "Evolution over time."), tr(f"Passa de {num(y[0], 1)} para {num(y[-1], 1)}; máximo de {num(y.max(), 1)} em {s.idxmax():%Y-%m-%d}.", f"From {num(y[0], 1)} to {num(y[-1], 1)}; maximum of {num(y.max(), 1)} on {s.idxmax():%Y-%m-%d}."))
        A.warn(tr("A série é curta para estimar sazonalidade (são precisos pelo menos dois ciclos além do horizonte).", "The series is too short to estimate seasonality."))
    nl = min(n // 2 - 1, max(24, 2 * m), 60)
    ac = acf(y, nlags=nl)
    pc = pacf(y, nlags=min(nl, n // 2 - 2))
    b = 1.96 / np.sqrt(n)
    for t, v, rd in ((tr("Autocorrelação (ACF)", "Autocorrelation (ACF)"), ac, tr("Correlação da série com ela própria k períodos antes. Picos nos múltiplos do ciclo revelam sazonalidade; descida lenta revela tendência.", "Correlation of the series with itself k periods back. Peaks at cycle multiples reveal seasonality; slow decay reveals trend.")), (tr("Autocorrelação parcial (PACF)", "Partial autocorrelation (PACF)"), pc, tr("Efeito direto de cada desfasamento, descontando os intermédios. Ajuda a escolher a ordem AR.", "Direct effect of each lag net of intermediate ones. Helps choose the AR order."))):
        f = C.bars(range(1, len(v)), v[1:], x=tr("Desfasamento (períodos)", "Lag (periods)"), y=t.split(" (")[0], horizontal=False, height=300)
        C.ref_line(f, y=b)
        C.ref_line(f, y=-b)
        sg = [i for i in range(1, len(v)) if abs(v[i]) > b]
        A.add_fig(t, f, rd + tr(" As linhas tracejadas delimitam o que seria ruído.", " Dashed lines bound what noise would produce."), tr(f"{len(sg)} desfasamentos fora da zona de ruído; o mais forte é {1 + int(np.abs(v[1:]).argmax())}.", f"{len(sg)} lags outside the noise band; the strongest is {1 + int(np.abs(v[1:]).argmax())}."))
    stt = tr("estacionária", "stationary") if pa < .05 and pk > .05 else tr("não estacionária", "non-stationary") if pa >= .05 and pk <= .05 else tr("de estacionaridade incerta", "of unclear stationarity")
    A.add_tab(tr("Estacionaridade", "Stationarity"), pd.DataFrame([["ADF", pval(pa), tr("H₀: tem raiz unitária (não estacionária)", "H₀: unit root (non-stationary)")], ["KPSS", pval(pk), tr("H₀: é estacionária", "H₀: stationary")]], columns=[tr("Teste", "Test"), tr("Resultado", "Result"), tr("Hipótese nula", "Null hypothesis")]), tr(f"A série é {stt}. Os modelos ARIMA tratam a não estacionaridade com diferenciação.", f"The series is {stt}. ARIMA handles non-stationarity by differencing."))
    # ------------------------------------------------ validação com origem móvel
    methods = [k for k in (methods or ["naive", "snaive", "ses", "holt", "hw", "theta", "arima", "sarima", "linear", "comb"]) if not (m < 2 and k in ("snaive", "hw", "sarima"))]
    base = "snaive" if m > 1 else "naive"
    if base not in methods:
        methods.insert(0, base)
    mn = max(2 * m + 4, n // 2, 12)
    windows = int(max(1, min(windows, (n - mn) // max(1, horizon // 2))))
    step = max(1, (n - horizon - mn) // max(1, windows - 1)) if windows > 1 else 1
    step = min(step, horizon)
    org = sorted({n - horizon - i * step for i in range(windows)})
    org = [o for o in org if o >= 12]
    orders = {k: _auto_arima(y[:org[0]], m, k == "sarima") for k in ("arima", "sarima") if k in methods}
    sc = np.mean(np.abs(y[m:] - y[:-m]))
    E = {}
    for i, k in enumerate([k for k in methods if k != "comb"]):
        if progress:
            progress((i + 1) / (len(methods) + 2), tr(*TS[k]))
        try:
            F = [np.asarray(forecast(y[:o], horizon, k, m, orders), float) for o in org]
            if all(np.isfinite(f).all() for f in F):
                E[k] = F
        except Exception:
            continue
    if "comb" in methods and len(E) > 2:
        q = [k for k in E if k not in ("naive", "ma")] or list(E)
        E["comb"] = [np.median([E[k][i] for k in q], 0) for i in range(len(org))]
    act = [y[o:o + horizon] for o in org]
    rows = []
    for k, F in E.items():
        e = np.concatenate([a - f for a, f in zip(act, F)])
        rows.append((k, np.mean(np.abs(e)) / sc, np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2)), np.mean(2 * np.abs(e) / np.maximum(np.abs(np.concatenate(act)) + np.abs(np.concatenate(F)), 1e-9)), e.mean()))
    R = pd.DataFrame(rows, columns=["k", "mase", "mae", "rmse", "smape", "bias"]).sort_values("mase", ignore_index=True)
    bk = R.k[0]
    bb = R[R.k == base].iloc[0]
    A.models += list(R.k)
    A.add_fig(tr("Comparação de métodos de previsão", "Forecast method comparison"), C.bars([tr(*TS[k]) for k in R.k], R.mase, x=tr("MASE (menor é melhor)", "MASE (lower is better)"), highlight=[0], text=[num(v, 2) for v in R.mase]), tr(f"Simulou-se a previsão em {len(org)} momentos do passado e mediu-se o erro {horizon} períodos à frente. MASE = erro a dividir pelo erro médio de repetir o valor de {m} período(s) antes; abaixo de 1 é melhor do que essa regra.", f"Forecasting was simulated at {len(org)} past moments, measuring error {horizon} periods ahead. MASE = error divided by the mean error of repeating the value {m} period(s) earlier; below 1 beats that rule."),
              tr(f"**{tr(*TS[bk])}** tem o menor erro (MASE = {num(R.mase[0], 2)}).", f"**{tr(*TS[bk])}** has the lowest error (MASE = {num(R.mase[0], 2)})."))
    A.add_tab(tr("Erros por método", "Errors by method"), pd.DataFrame({tr("Método", "Method"): [tr(*TS[k]) for k in R.k], "MASE": R.mase.round(3), "MAE": R.mae.round(2), "RMSE": R.rmse.round(2), "sMAPE": R.smape.map(pct), tr("Enviesamento", "Bias"): R.bias.round(2)}), tr("Enviesamento positivo: o método prevê a menos, em média.", "Positive bias: the method under-forecasts on average."))
    # ------------------------------------------------ previsão final com intervalos empíricos
    if progress:
        progress(.95, tr("Previsão final", "Final forecast"))
    if bk == "comb":
        fin = []
        for k in [k for k in E if k not in ("comb", "naive", "ma")]:
            try:
                fin.append(np.asarray(forecast(y, horizon, k, m), float))
            except Exception:
                pass
        fc = np.median(fin, 0)
    else:
        fc = np.asarray(forecast(y, horizon, bk, m), float)
    er = np.abs(np.array([a - f for a, f in zip(act, E[bk])]))
    hh = np.arange(1, horizon + 1)
    w = np.sqrt(hh / hh.mean()) if len(org) * horizon < 60 else np.maximum.accumulate(np.maximum(er.mean(0) / er.mean(), .6))
    q = np.quantile(er / w, level)
    lo, hi = fc - q * w, fc + q * w
    if (y >= 0).all():
        lo = lo.clip(0)
    ix = pd.date_range(s.index[-1], periods=horizon + 1, freq=freq)[1:]
    nn = min(n, max(5 * m, 60))
    f = C.lines(s.index[-nn:], {tr("Histórico", "History"): y[-nn:]}, "", value, 430)
    C.band(f, ix, lo, hi, tr(f"Intervalo de {pct(level, 0)}", f"{pct(level, 0)} interval"), "rgba(244,114,48,0.18)")
    f.add_scatter(x=C.L(ix), y=C.L(fc), mode="lines+markers", marker=dict(size=6), line=dict(color=C.PAL[1], width=2), name=tr("Previsão", "Forecast"))
    C.style(f, "", value, 430, hovermode="x unified")
    py = y[-horizon:].sum() if horizon < m or m == 1 else y[-m:].sum() * horizon / m
    A.add_fig(tr("Previsão", "Forecast"), f, tr(f"A faixa mostra onde se espera que caiam cerca de {pct(level, 0)} dos valores, com base nos erros que o método cometeu nas simulações do passado.", f"The band shows where about {pct(level, 0)} of values are expected, based on the method's errors in past simulations."), tr(f"Previsão para {ix[0]:%Y-%m-%d}: **{num(fc[0], 1)}** (entre {num(lo[0], 1)} e {num(hi[0], 1)}).", f"Forecast for {ix[0]:%Y-%m-%d}: **{num(fc[0], 1)}** (between {num(lo[0], 1)} and {num(hi[0], 1)})."))
    P = pd.DataFrame({tr("Período", "Period"): ix.strftime("%Y-%m-%d %H:%M" if freq == "h" else "%Y-%m-%d"), tr("Previsão", "Forecast"): fc.round(2), tr("Limite inferior", "Lower bound"): lo.round(2), tr("Limite superior", "Upper bound"): hi.round(2)})
    A.add_tab(tr("Valores previstos", "Forecast values"), P)
    A.kpi(tr("Melhor método", "Best method"), tr(*TS[bk]))
    A.kpi("MASE", num(R.mase[0], 2), tr(f"Referência: {num(bb.mase, 2)}.", f"Baseline: {num(bb.mase, 2)}."))
    g = 1 - R.mase[0] / bb.mase
    A.find(tr(f"**{tr(*TS[bk])}** é o método mais fiável nas simulações, com erro percentual médio de {pct(R.smape[0])}; " + (f"reduz o erro em {pct(g, 0)} face à referência «{tr(*TS[base]).lower()}»." if g > .02 else "não supera de forma relevante a referência simples."), f"**{tr(*TS[bk])}** is the most reliable in simulations, with mean percentage error of {pct(R.smape[0])}; " + (f"it cuts error by {pct(g, 0)} versus the “{tr(*TS[base]).lower()}” baseline." if g > .02 else "it does not meaningfully beat the simple baseline.")),
           tr(f"Para os próximos {horizon} períodos preveem-se, no total, **{num(fc.sum(), 0)}**" if agg == "sum" else f"Para os próximos {horizon} períodos prevê-se uma média de **{num(fc.mean(), 1)}**", f"Over the next {horizon} periods the forecast total is **{num(fc.sum(), 0)}**" if agg == "sum" else f"Over the next {horizon} periods the mean forecast is **{num(fc.mean(), 1)}**") + (tr(f" ({pct(fc.sum() / py - 1)} face a igual período anterior).", f" ({pct(fc.sum() / py - 1)} vs the same previous period).") if py > 0 and agg == "sum" and (m == 1 or horizon % m == 0) else "."))
    if miss:
        A.warn(tr(f"{miss} períodos sem dados foram preenchidos por interpolação.", f"{miss} periods without data were interpolated."))
    if len(org) < 3:
        A.warn(tr("Há poucos momentos de simulação: a escolha do melhor método é incerta.", "Few simulation origins: the choice of best method is uncertain."))
    A.warn(tr("A previsão supõe que o futuro se comporta como o passado. Campanhas, alterações de preço ou choques externos não estão incluídos.", "The forecast assumes the future behaves like the past. Campaigns, price changes or shocks are not included."))
    A.act(tr("Planeie capacidade com o limite superior quando a falta custa mais do que o excesso, e com a previsão central nos restantes casos.", "Plan capacity with the upper bound when shortage costs more than excess, otherwise with the central forecast."), tr("Atualize a previsão sempre que houver um novo período e compare com o real.", "Update the forecast each period and compare with actuals."))
    A.extra = {"table": P}
    return A


# ============================================================================= sobrevivência
def km(t, e):
    """Kaplan-Meier com intervalo log-log."""
    u = np.unique(t[e == 1])
    n = np.array([(t >= x).sum() for x in u])
    d = np.array([((t == x) & (e == 1)).sum() for x in u])
    S = np.cumprod(1 - d / n)
    with np.errstate(all="ignore"):
        v = np.cumsum(d / (n * (n - d)))
        se = 1.96 * np.sqrt(v) / np.abs(np.log(S))
        lo, hi = S ** np.exp(se), S ** np.exp(-se)
    return np.r_[0, u], np.r_[1, S], np.r_[1, np.nan_to_num(lo, nan=0)], np.r_[1, np.nan_to_num(hi, nan=S[-1] if len(S) else 1)]


def _step(x, y, end=None):
    xs = np.repeat(x, 2)[1:]
    ys = np.repeat(y, 2)[:-1]
    return (np.r_[xs, end], np.r_[ys, y[-1]]) if end is not None else (xs, ys)


def c_index(t, e, r):
    ok = tot = 0.0
    for i in np.where(e == 1)[0]:
        m = t > t[i]
        tot += m.sum()
        ok += (r[i] > r[m]).sum() + .5 * (r[i] == r[m]).sum()
    return ok / tot if tot else np.nan


def survival(df, time, event, group=None, covariates=None, event_value=None, dataset="") -> Analysis:
    import plotly.graph_objects as go
    from scipy import optimize
    cs = [c for c in (covariates or []) if c not in (time, event)]
    d = df[list(dict.fromkeys([time, event] + ([group] if group else []) + cs))].dropna().reset_index(drop=True)
    need(d, 20)
    if not pd.api.types.is_numeric_dtype(d[time]):
        raise DataError(tr("O tempo deve ser numérico.", "Time must be numeric."))
    if d[event].nunique() > 2:
        raise DataError(tr("O acontecimento deve ter dois valores (ocorreu / não ocorreu).", "The event must have two values."))
    ev = d[event].map(lambda v: str(int(v)) if isinstance(v, (int, float, np.number)) else str(v))
    ks = sorted(ev.unique())
    event_value = str(event_value) if event_value is not None and str(event_value) in ks else next((k for k in ks if k.lower() in ("1", "sim", "yes", "true")), ks[-1])
    e, t = (ev == event_value).to_numpy().astype(int), d[time].to_numpy(float)
    k = t > 0
    d, e, t = d[k].reset_index(drop=True), e[k], t[k]
    if e.sum() < 5:
        raise DataError(tr("São precisos pelo menos 5 acontecimentos.", "At least 5 events are needed."))
    A = Analysis("sobrevivencia", tr("Análise de sobrevivência", "Survival analysis") + f": {time}", dataset, {"time": time, "event": event, "group": group, "covariates": cs}, models=["km"])
    x, S, lo, hi = km(t, e)
    med = x[np.argmax(S <= .5)] if (S <= .5).any() else np.nan
    A.kpi(tr("Casos", "Cases"), num(len(t)))
    A.kpi(tr("Acontecimentos", "Events"), f"{num(e.sum())} ({pct(e.mean(), 0)})", tr("Os restantes são censurados: ainda não tinha ocorrido no fim da observação.", "The rest are censored: not yet occurred at the end of observation."))
    A.kpi(tr("Tempo mediano", "Median time"), num(med, 1) if np.isfinite(med) else tr("não atingido", "not reached"), tr("Tempo até metade dos casos ter o acontecimento.", "Time until half the cases have the event."))
    f = go.Figure()
    a, l_ = _step(x, 100 * lo, t.max())
    _, h_ = _step(x, 100 * hi, t.max())
    C.band(f, a, l_, h_, "IC 95%")
    a, s_ = _step(x, 100 * S, t.max())
    f.add_scatter(x=C.L(a), y=C.L(s_), mode="lines", line=dict(color=C.PAL[0], width=2), name="Kaplan-Meier")
    C.style(f, time, tr("% sem o acontecimento", "% event-free"), 400)
    f.update_yaxes(range=[0, 102])
    qs = np.quantile(t, [.25, .5])
    s50 = float(S[np.searchsorted(x, qs[1], "right") - 1])
    A.add_fig(tr("Curva de sobrevivência", "Survival curve"), f, tr("Percentagem de casos em que o acontecimento ainda não ocorreu, ao longo do tempo. A estimativa usa corretamente os casos censurados.", "Share of cases where the event has not yet occurred over time. Censored cases are properly used."), tr(f"Ao fim de {num(qs[1], 0)} unidades de tempo, {pct(s50, 0)} ainda não tiveram o acontecimento.", f"After {num(qs[1], 0)} time units, {pct(s50, 0)} are still event-free."))
    A.find(tr(f"Metade dos casos tem o acontecimento até **{num(med, 1)}** ({time})." if np.isfinite(med) else f"No período observado, menos de metade dos casos teve o acontecimento ({pct(1 - S[-1], 0)}).", f"Half the cases have the event by **{num(med, 1)}** ({time})." if np.isfinite(med) else f"Fewer than half had the event in the observed period ({pct(1 - S[-1], 0)})."))
    if group:
        g = d[group].astype(str)
        if d[group].nunique() > 8 and pd.api.types.is_numeric_dtype(d[group]):
            g = qbins(d[group], 3)
        gs = [i for i in g.value_counts().index if (g == i).sum() >= 8][:8]
        if len(gs) < 2:
            raise DataError(tr("São precisos pelo menos dois grupos com 8 ou mais casos.", "At least two groups with 8+ cases are needed."))
        from statsmodels.duration.survfunc import survdiff
        m = g.isin(gs).to_numpy()
        chi, p = survdiff(t[m], e[m], g[m].to_numpy())
        f, rows = go.Figure(), []
        for i, q in enumerate(gs):
            z = (g == q).to_numpy()
            x1, S1, *_ = km(t[z], e[z])
            a, b = _step(x1, 100 * S1, t[z].max())
            f.add_scatter(x=C.L(a), y=C.L(b), mode="lines", line=dict(color=C.PAL[i], width=2), name=C.short(q, 24))
            rows.append((q, int(z.sum()), int(e[z].sum()), x1[np.argmax(S1 <= .5)] if (S1 <= .5).any() else np.nan, float(S1[np.searchsorted(x1, qs[1], "right") - 1])))
        C.style(f, time, tr("% sem o acontecimento", "% event-free"), 420)
        f.update_yaxes(range=[0, 102])
        T = pd.DataFrame(rows, columns=[group, "n", tr("Acontecimentos", "Events"), tr("Tempo mediano", "Median time"), "s"]).sort_values("s", ignore_index=True)
        A.add_fig(tr(f"Curvas por {group}", f"Curves by {group}"), f, tr("Curva mais baixa = o acontecimento ocorre mais cedo nesse grupo.", "Lower curve = the event occurs earlier in that group."), tr(f"O acontecimento ocorre mais cedo em **{T[group][0]}** e mais tarde em **{T[group].iloc[-1]}** (log-rank, {pval(p)}).", f"The event occurs earliest in **{T[group][0]}** and latest in **{T[group].iloc[-1]}** (log-rank, {pval(p)})."))
        A.add_tab(tr("Resumo por grupo", "Summary by group"), T.assign(s=T.s.map(lambda v: pct(v, 0))).rename(columns={"s": tr(f"% sem acontecimento em {num(qs[1], 0)}", f"% event-free at {num(qs[1], 0)}")}).round(2))
        A.find(tr(f"As curvas de {group} {'diferem' if p < .05 else 'não diferem'} significativamente (teste log-rank, {pval(p)}); o maior risco está em **{T[group][0]}**.", f"Curves by {group} {'differ' if p < .05 else 'do not differ'} significantly (log-rank, {pval(p)}); highest risk in **{T[group][0]}**."))
        A.models.append("logrank")
    # Weibull por máxima verosimilhança
    nll = lambda q: -(e * (q[0] - q[1] * np.exp(q[0]) + (np.exp(q[0]) - 1) * np.log(t))).sum() + (np.exp(np.exp(q[0]) * (np.log(t) - q[1]))).sum()
    o = optimize.minimize(nll, [0, np.log(t.mean())], method="Nelder-Mead", options={"maxiter": 4000})
    sh, sc = np.exp(o.x)
    A.models.append("weibull")
    gr = np.linspace(0, t.max(), 80)
    f = go.Figure()
    a, s_ = _step(x, 100 * S, t.max())
    f.add_scatter(x=C.L(a), y=C.L(s_), mode="lines", line=dict(color=C.PAL[0], width=2), name="Kaplan-Meier")
    f.add_scatter(x=C.L(gr), y=C.L(100 * np.exp(-(gr / sc) ** sh)), mode="lines", line=dict(color=C.PAL[1], width=2, dash="dash"), name="Weibull")
    C.style(f, time, tr("% sem o acontecimento", "% event-free"), 360)
    w = tr("o risco aumenta com o tempo (desgaste)", "risk rises over time (wear-out)") if sh > 1.1 else tr("o risco diminui com o tempo (os primeiros períodos são os críticos)", "risk falls over time (early periods are critical)") if sh < .9 else tr("o risco é aproximadamente constante", "risk is roughly constant")
    A.add_fig(tr("Modelo de Weibull", "Weibull model"), f, tr("Modelo paramétrico que permite projetar. O parâmetro de forma indica se o risco sobe (> 1), desce (< 1) ou é constante (= 1).", "Parametric model that allows projection. Shape tells if risk rises (> 1), falls (< 1) or is constant (= 1)."), tr(f"Forma = {num(sh, 2)}: {w}.", f"Shape = {num(sh, 2)}: {w}."))
    A.find(tr(f"Parâmetro de forma Weibull = {num(sh, 2)}: {w}.", f"Weibull shape = {num(sh, 2)}: {w}."))
    if cs:
        from statsmodels.duration.hazard_regression import PHReg
        X = make_X(d, cs)
        nu, ca = split_types(X)
        X = pd.get_dummies(X.drop(columns=[c for c in ca if X[c].nunique() > 15]), columns=[c for c in ca if X[c].nunique() <= 15], drop_first=True, dtype=float)
        X = X[[c for c in X if X[c].std() > 0]]
        if e.sum() < 5 * X.shape[1]:
            A.warn(tr(f"Só há {e.sum()} acontecimentos para {X.shape[1]} coeficientes: recomenda-se pelo menos 10 por coeficiente.", f"Only {e.sum()} events for {X.shape[1]} coefficients: at least 10 per coefficient is advised."))
        try:
            m = PHReg(t, X.to_numpy(float), status=e, ties="efron").fit()
        except Exception as er:
            raise DataError(tr("O modelo de Cox não convergiu: retire variáveis redundantes.", "The Cox model did not converge: remove redundant variables.")) from er
        ci = m.conf_int()
        P = pd.DataFrame({"v": X.columns, "hr": np.exp(m.params), "lo": np.exp(ci[:, 0]), "hi": np.exp(ci[:, 1]), "p": m.pvalues})
        c = c_index(t, e, X.to_numpy() @ m.params)
        A.models.append("cox")
        A.kpi(tr("Concordância (C)", "Concordance (C)"), num(c, 2), tr("Na amostra. 0,5 = acaso; 1 = ordena perfeitamente quem tem o acontecimento primeiro.", "In-sample. 0.5 = chance; 1 = perfect ordering."))
        # proporcionalidade: correlação dos resíduos de Schoenfeld com a ordem do tempo
        from scipy.stats import pearsonr, rankdata
        Xv, wt = X.to_numpy(float), np.exp((X.to_numpy(float) - X.to_numpy(float).mean(0)) @ m.params)
        ie = np.where(e == 1)[0]
        sr = np.array([Xv[i] - np.average(Xv[t >= t[i]], axis=0, weights=wt[t >= t[i]]) for i in ie])
        ph = [pearsonr(rankdata(t[ie]), sr[:, j])[1] for j in range(sr.shape[1])]
        P["ph"] = ph
        A.add_tab(tr("Regressão de Cox", "Cox regression"), P.rename(columns={"v": tr("Variável", "Variable"), "hr": tr("Razão de risco (HR)", "Hazard ratio (HR)"), "lo": tr("IC 95% inf.", "95% CI low"), "hi": tr("IC 95% sup.", "95% CI high"), "p": tr("Valor p", "p-value"), "ph": tr("Teste de proporcionalidade (p)", "Proportionality test (p)")}).round(4), tr("HR > 1: aumenta o risco do acontecimento; HR < 1: protege. O teste de proporcionalidade é aproximado (resíduos de Schoenfeld): p < 0,05 sugere que o efeito muda com o tempo.", "HR > 1 raises the risk; HR < 1 protects. The proportionality test is approximate (Schoenfeld residuals): p < 0.05 suggests the effect changes over time."))
        sd = X.std().to_numpy()
        z = P.assign(w=np.abs(np.log(P.hr)) * sd)[P.p < .05].sort_values("w", ascending=False)
        for r in z.head(4).itertuples():
            who = tr(f"cada unidade adicional de **{r.v}**", f"each extra unit of **{r.v}**") if r.v in nu else tr(f"pertencer a «{r.v}»", f"being “{r.v}”")
            A.find(tr(f"Mantendo o resto constante, {who} multiplica o risco por **{num(r.hr, 2)}** ({pval(r.p)}).", f"Other things equal, {who} multiplies the risk by **{num(r.hr, 2)}** ({pval(r.p)})."))
        Q = P.reindex(np.log(P.hr).abs().sort_values().index).tail(15)
        f = go.Figure()
        for flag, col, lab in ((True, C.PAL[0], tr("Significativo", "Significant")), (False, C.MUTE, tr("Não significativo", "Not significant"))):
            zz = Q[(Q.p < .05) == flag]
            if len(zz):
                f.add_scatter(x=C.L(zz.hr), y=[C.short(i) for i in zz.v], mode="markers", marker=dict(size=10, color=col), name=lab)
                for r in zz.itertuples():
                    f.add_scatter(x=[r.lo, r.hi], y=[C.short(r.v)] * 2, mode="lines", line=dict(color=col, width=2), showlegend=False, hoverinfo="skip")
        C.style(f, tr("Razão de risco (escala logarítmica)", "Hazard ratio (log scale)"), "", max(280, 110 + 30 * len(Q)), legend=True)
        f.update_xaxes(type="log")
        f.update_yaxes(type="category", categoryorder="array", categoryarray=[C.short(i) for i in Q.v])
        f.add_shape(type="line", x0=1, x1=1, y0=0, y1=1, yref="paper", line=dict(color=C.INK2, width=1.5, dash="dash"))
        A.add_fig(tr("Razões de risco (Cox)", "Hazard ratios (Cox)"), f, tr("À direita de 1 aumenta o risco; à esquerda reduz. Se a linha cruza 1, o efeito não está demonstrado.", "Right of 1 raises risk; left lowers it. If the line crosses 1 the effect is not demonstrated."), tr(f"O efeito mais forte é o de **{Q.v.iloc[-1]}** (HR = {num(Q.hr.iloc[-1], 2)}).", f"The strongest effect is **{Q.v.iloc[-1]}** (HR = {num(Q.hr.iloc[-1], 2)})."))
        bad = P[P.ph < .05].v.tolist()
        if bad:
            A.warn(tr(f"O efeito de {join(bad[:4])} pode mudar ao longo do tempo (riscos não proporcionais).", f"The effect of {join(bad[:4])} may change over time (non-proportional hazards)."))
    A.warn(tr("A análise supõe que a censura não depende do risco: quem saiu da observação não era diferente de quem ficou.", "Assumes censoring is unrelated to risk."))
    A.act(tr("Atue antes do tempo em que a curva desce mais depressa, começando pelos grupos de maior risco.", "Act before the curve falls fastest, starting with the highest-risk groups."))
    return A
