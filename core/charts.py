"""Construtores de gráficos Plotly com uma linguagem visual única, e conversão para PNG sem browser (relatórios Word e PDF)."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .i18n import get_lang, tr

# paleta categórica de ordem fixa, validada para daltonismo; nunca repetida em ciclo
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, MUTE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b5bcc4"
SEQ = [[0, "#eef5fe"], [0.25, "#b6d5f8"], [0.5, "#6aabf1"], [0.75, "#2370cd"], [1, "#0e3d7e"]]
DIV = [[0, "#b7312f"], [0.25, "#f0a3a0"], [0.5, "#efefef"], [0.75, "#84b9f3"], [1, "#0f4a96"]]
MAX_GROUPS = 8


def L(x):
    """Lista Python simples (JSON estável entre versões do Plotly)."""
    if x is None:
        return None
    out = []
    for v in (x.tolist() if hasattr(x, "tolist") else list(x)):
        if isinstance(v, (pd.Timestamp, np.datetime64)):
            v = pd.Timestamp(v).isoformat()
        elif isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and not np.isfinite(v):
            v = None
        out.append(v)
    return out


def short(s, n=34) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def style(fig, x="", y="", height=400, legend=None, **kw):
    n = sum(1 for t in fig.data if t.showlegend is not False and t.name)
    show = legend if legend is not None else n >= 2
    fig.update_layout(template="none", height=height, paper_bgcolor="white", plot_bgcolor="white", font=dict(family="Arial, sans-serif", size=13, color=INK),
                      margin=dict(l=10, r=20, t=40 if show else 16, b=10), showlegend=show, separators=", " if get_lang() == "pt" else ".,",
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, font=dict(color=INK2, size=12)),
                      hoverlabel=dict(bgcolor="white", font=dict(color=INK)), bargap=0.25, **kw)
    ax = dict(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=INK2, size=12), automargin=True)
    fig.update_xaxes(title=dict(text=x, font=dict(color=INK2, size=12)), **ax)
    fig.update_yaxes(title=dict(text=y, font=dict(color=INK2, size=12)), **ax)
    return fig


def bars(labels, values, x="", y="", horizontal=True, err=None, highlight=None, text=None, height=None, colors=None):
    """Barras de uma série. highlight = índices a destacar (os restantes ficam a cinzento)."""
    labels, values = [short(v) for v in labels], L(values)
    seen = {}
    for i, l in enumerate(labels):          # rótulos repetidos seriam somados pelo Plotly
        seen[l] = seen.get(l, 0) + 1
        if seen[l] > 1:
            labels[i] = f"{l} ({seen[l]})"
    col = colors or ([PAL[0] if highlight is None or i in highlight else MUTE for i in range(len(labels))])
    e = dict(type="data", array=L(err), color=INK2, thickness=1.2, width=3) if err is not None else None
    f = go.Figure()
    if horizontal:
        f.add_bar(y=labels[::-1], x=values[::-1], orientation="h", marker=dict(color=col[::-1]), text=text[::-1] if text else None, textposition="outside" if text else None,
                  error_x=dict(e, array=e["array"][::-1]) if e else None, cliponaxis=False)
        style(f, x, y, height or max(240, 70 + 27 * len(labels)))
        f.update_yaxes(showgrid=False, type="category")
        v = [i for i in values if i is not None]
        if text and v and min(v) >= 0 and max(v) > 0:
            f.update_xaxes(range=[0, max(v) * (1.04 + 0.018 * max(len(str(i)) for i in text))])      # espaço para o rótulo
    else:
        f.add_bar(x=labels, y=values, marker=dict(color=col), text=text, textposition="outside" if text else None, error_y=e, cliponaxis=False)
        style(f, x, y, height or 380)
        f.update_xaxes(showgrid=False, type="category")
    return f


def grouped_bars(labels, series: dict, x="", y="", stack=False, horizontal=False, height=400):
    f = go.Figure()
    for i, (n, v) in enumerate(series.items()):
        kw = dict(y=[short(l) for l in labels], x=L(v), orientation="h") if horizontal else dict(x=[short(l) for l in labels], y=L(v))
        f.add_bar(name=str(n), marker=dict(color=PAL[i % 8], line=dict(color="white", width=1)), **kw)
    style(f, x, y, height, barmode="stack" if stack else "group")
    (f.update_yaxes if horizontal else f.update_xaxes)(type="category", showgrid=False)
    return f


def hist(values, x="", bins=30, groups=None, height=360):
    """Histograma pré-calculado. Com grupos, mostra densidades sobrepostas em linha para permitir comparação."""
    v = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce"), float)
    ok = np.isfinite(v)
    f = go.Figure()
    if not ok.any():
        return style(f, x)
    edges = np.histogram_bin_edges(v[ok], bins=min(bins, max(5, len(np.unique(v[ok])))))
    mid = (edges[:-1] + edges[1:]) / 2
    if groups is None:
        h, _ = np.histogram(v[ok], edges)
        f.add_bar(x=L(mid), y=L(h), width=L(np.diff(edges) * 0.94), marker=dict(color=PAL[0]), showlegend=False)
        return style(f, x, tr("Frequência", "Count"), height)
    g = pd.Series(groups).astype(str).to_numpy()
    for i, k in enumerate(pd.Series(g).value_counts().index[:MAX_GROUPS]):
        h, _ = np.histogram(v[ok & (g == k)], edges)
        f.add_scatter(x=L(mid), y=L(100 * h / max(h.sum(), 1)), mode="lines", line=dict(color=PAL[i], width=2, shape="hvh"), name=short(k, 24))
    return style(f, x, tr("% do grupo", "% of group"), height)


def box(groups: dict, y="", height=380):
    f = go.Figure()
    for i, (k, v) in enumerate(list(groups.items())[:20]):
        f.add_box(y=L(v), name=short(k, 22), marker=dict(color=PAL[0], size=4), line=dict(width=1.5), showlegend=False)
    style(f, "", y, height)
    f.update_xaxes(showgrid=False, type="category")
    return f


def lines(x, series: dict, xl="", yl="", height=400, dash=(), markers=False, colors=None):
    f = go.Figure()
    for i, (n, v) in enumerate(series.items()):
        f.add_scatter(x=L(x), y=L(v), mode="lines+markers" if markers else "lines", name=str(n), marker=dict(size=8),
                      line=dict(color=(colors or {}).get(n, PAL[i % 8]), width=2, dash="dash" if n in dash else "solid"))
    return style(f, xl, yl, height, hovermode="x unified")


def band(f, x, lo, hi, name, color="rgba(37,125,224,0.16)"):
    f.add_scatter(x=L(x) + L(x)[::-1], y=L(hi) + L(lo)[::-1], fill="toself", fillcolor=color, line=dict(width=0, color=color), mode="lines", name=name, hoverinfo="skip")
    return f


def scatter(x, y, groups=None, text=None, xl="", yl="", height=440, size=7, opacity=0.75, order=None):
    """Dispersão; com mais de 8 grupos, os mais pequenos juntam-se em 'Outros'."""
    f = go.Figure()
    x, y = np.asarray(x), np.asarray(y)
    t = np.asarray([str(i) for i in text]) if text is not None else None
    mk = lambda c: dict(size=size, color=c, opacity=opacity, line=dict(width=0.8, color="white"))
    if groups is None:
        f.add_scatter(x=L(x), y=L(y), mode="markers", marker=mk(PAL[0]), text=L(t) if t is not None else None, showlegend=False)
        return style(f, xl, yl, height)
    g = np.asarray([str(i) for i in groups], dtype=object)
    ks = list(order) if order else list(pd.Series(g).value_counts().index)
    ks = [str(k) for k in ks]
    if len(ks) > MAX_GROUPS:
        keep = ks[: MAX_GROUPS - 1]
        other = tr("Outros", "Other")
        g = np.asarray([k if k in keep else other for k in g], dtype=object)
        ks = keep + [other]
    for i, k in enumerate(ks):
        m = g == k
        f.add_scatter(x=L(x[m]), y=L(y[m]), mode="markers", name=short(k, 26), marker=mk(PAL[i] if i < 8 else MUTE), text=L(t[m]) if t is not None else None)
    return style(f, xl, yl, height)


def heat(z, xs, ys, diverging=False, fmt=2, height=None, zmin=None, zmax=None, xl="", yl="", annotate=None):
    z = np.asarray(z, float)
    if diverging:
        m = np.nanmax(np.abs(z)) if zmax is None else zmax
        zmin, zmax = -m, m
    ann = annotate if annotate is not None else z.size <= 260
    dec = "," if get_lang() == "pt" else "."
    txt = [[("" if not np.isfinite(v) else f"{v:.{fmt}f}".replace(".", dec)) for v in r] for r in z] if ann else None
    f = go.Figure(go.Heatmap(z=[L(r) for r in z], x=[short(c, 26) for c in xs], y=[short(c, 26) for c in ys], colorscale=DIV if diverging else SEQ, zmin=zmin, zmax=zmax, xgap=2, ygap=2,
                             text=txt, texttemplate="%{text}" if ann else None, textfont=dict(size=11), colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=INK2)), showlegend=False))
    style(f, xl, yl, height or max(300, 110 + 30 * len(ys)))
    f.update_yaxes(autorange="reversed", showgrid=False, type="category")
    f.update_xaxes(showgrid=False, type="category")
    return f


def ref_line(f, x=None, y=None, label="", color=INK2):
    """Linha de referência tracejada, vertical (x) ou horizontal (y)."""
    if x is not None:
        f.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color=color, width=1.5, dash="dash"))
        f.add_annotation(x=x, y=1, yref="paper", text=label, showarrow=False, xanchor="left", yanchor="top", font=dict(size=11, color=INK2))
    if y is not None:
        f.add_shape(type="line", y0=y, y1=y, x0=0, x1=1, xref="paper", line=dict(color=color, width=1.5, dash="dash"))
        f.add_annotation(y=y, x=1, xref="paper", text=label, showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=11, color=INK2))
    return f


def diagonal(f, lo, hi, name=None):
    f.add_scatter(x=[float(lo), float(hi)], y=[float(lo), float(hi)], mode="lines", line=dict(color=INK2, width=1.5, dash="dash"), name=name or tr("Referência", "Reference"))
    return f


def network(pos: dict, edges, sizes: dict, groups: dict | None = None, labels=None, height=560, directed=False):
    """Rede desenhada como linhas + marcadores. edges = [(u, v, peso)]."""
    f = go.Figure()
    w = np.array([e[2] for e in edges], float) if edges else np.array([1.0])
    q = np.quantile(w, [0.5, 0.85]) if len(w) > 2 else [w.max(), w.max()]
    for k, (lo, hi, width, col) in enumerate([(-np.inf, q[0], 1.0, "#c3cad1"), (q[0], q[1], 2.0, "#9aa5af"), (q[1], np.inf, 3.2, "#6b7782")]):
        xs, ys = [], []
        for u, v, p in edges:
            if lo < p <= hi or (k == 0 and p <= lo):
                xs += [float(pos[u][0]), float(pos[v][0]), None]
                ys += [float(pos[u][1]), float(pos[v][1]), None]
        if xs:
            f.add_scatter(x=xs, y=ys, mode="lines", line=dict(width=width, color=col), hoverinfo="skip", showlegend=False)
    labels = set(pos) if labels is None else set(labels)
    ks = list(dict.fromkeys((groups or {}).values())) or [None]
    for i, g in enumerate(ks[:MAX_GROUPS] + ([None] if len(ks) > MAX_GROUPS else [])):
        ns = [n for n in pos if groups is None or groups.get(n) == g or (g is None and groups.get(n) in ks[MAX_GROUPS:])]
        if not ns:
            continue
        f.add_scatter(x=[float(pos[n][0]) for n in ns], y=[float(pos[n][1]) for n in ns], mode="markers+text", text=[short(n, 18) if n in labels else "" for n in ns], textposition="top center",
                      textfont=dict(size=11, color=INK), marker=dict(size=[float(sizes.get(n, 10)) for n in ns], color=PAL[i] if g is not None or groups is None else MUTE, line=dict(width=1.5, color="white")),
                      name=str(g) if g is not None else tr("Outros", "Other"), hovertext=[str(n) for n in ns], hoverinfo="text", showlegend=groups is not None)
    style(f, "", "", height)
    f.update_xaxes(visible=False)
    f.update_yaxes(visible=False)
    return f


# ------------------------------------------------------------------------- PNG estático (sem browser)
def to_png(fig, width=9.0, dpi=170) -> bytes:
    """Redesenha em Matplotlib os tipos de traço usados nesta aplicação. Evita depender do Chrome/Kaleido no servidor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    def col(c, d=PAL[0]):
        if isinstance(c, (list, tuple)):
            return [col(i) for i in c]
        if not isinstance(c, str):
            return d
        if c.startswith("rgba"):
            p = [float(i) for i in c[5:-1].split(",")]
            return (p[0] / 255, p[1] / 255, p[2] / 255, p[3])
        return c

    def clean(a):
        a = list(a) if a is not None else []
        if a and any(isinstance(i, str) and len(i) >= 10 and i[4:5] == "-" and i[7:8] == "-" for i in a[:5]):
            try:
                return list(pd.to_datetime(pd.Series(a)))
            except Exception:
                return a
        return [np.nan if i is None else i for i in a]

    h = width * (fig.layout.height or 400) / 900
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2}):
        f, ax = plt.subplots(figsize=(width, max(2.8, min(h, 10))), dpi=dpi)
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID, lw=0.7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        barmode = fig.layout.barmode or "group"
        nb = [t for t in fig.data if t.type == "bar"]
        stack, boxes, k = {}, [], 0
        for t in fig.data:
            lab = t.name if t.showlegend is not False and t.name else None
            if t.type == "scatter":
                x, y = clean(t.x), clean(t.y)
                mode = t.mode or "lines"
                if t.fill == "toself":
                    ax.fill(x, y, color=col(t.fillcolor), lw=0, label=lab)
                    continue
                if "lines" in mode:
                    kw = {"drawstyle": "steps-mid"} if t.line.shape == "hvh" else {}
                    ax.plot(x, y, color=col(t.line.color), lw=(t.line.width or 2) * 0.8, ls="--" if t.line.dash in ("dash", "dot") else "-", label=lab, **kw)
                    lab = None
                if "markers" in mode:
                    sz = t.marker.size
                    s = np.array([i or 4 for i in sz], float) if isinstance(sz, (tuple, list)) else (sz or 7)
                    ax.scatter(x, y, s=(s * 0.72) ** 2, color=col(t.marker.color), alpha=t.marker.opacity or 1, edgecolors="white", linewidths=0.5, label=lab, zorder=3)
                if "text" in mode and t.text is not None:
                    for xi, yi, ti in zip(x, y, t.text):
                        if ti:
                            ax.annotate(str(ti).replace("<br>", "\n").replace("<b>", "").replace("</b>", ""), (xi, yi), fontsize=6.6 if "markers" not in mode else 7.4, ha="center", va="center" if "top" not in (t.textposition or "") else "bottom",
                                        xytext=(0, 0 if "top" not in (t.textposition or "") else 6), textcoords="offset points", zorder=4)
            elif t.type == "bar":
                hz = t.orientation == "h"
                cats, vals = clean(t.y if hz else t.x), np.array(clean(t.x if hz else t.y), float)
                numeric = all(isinstance(c, (int, float)) for c in cats) and (fig.layout.yaxis if hz else fig.layout.xaxis).type != "category"
                pos = np.array(cats, float) if numeric else np.arange(len(cats), dtype=float)
                w = np.array(t.width) if t.width is not None else (np.min(np.diff(np.sort(pos))) * 0.8 if numeric and len(pos) > 1 else 0.75)
                base = np.zeros(len(vals))
                if len(nb) > 1 and barmode == "stack":
                    base = stack.get("b", base)
                    stack["b"] = base + np.nan_to_num(vals)
                elif len(nb) > 1:
                    w = 0.8 / len(nb)
                    pos = pos + (k - (len(nb) - 1) / 2) * w
                k += 1
                e = (t.error_x if hz else t.error_y).array
                e = np.array([0 if i is None else i for i in e], float) if e is not None else None
                c = col(t.marker.color)
                if hz:
                    b = ax.barh(pos, vals, height=w, left=base, color=c, xerr=e, ecolor=INK2, label=lab)
                    if not numeric:
                        ax.set_yticks(range(len(cats)), [str(i) for i in cats])
                    ax.grid(False, axis="y")
                else:
                    b = ax.bar(pos, vals, width=w, bottom=base, color=c, yerr=e, ecolor=INK2, label=lab)
                    if not numeric:
                        ax.set_xticks(range(len(cats)), [str(i) for i in cats], rotation=0 if sum(len(str(i)) for i in cats) < 90 else 40, ha="center" if sum(len(str(i)) for i in cats) < 90 else "right")
                    ax.grid(False, axis="x")
                if t.text is not None:
                    ax.bar_label(b, labels=[str(i or "") for i in t.text], fontsize=7.5, padding=3)
                    ax.margins(x=0.12 if hz else 0.02, y=0.02 if hz else 0.12)
            elif t.type == "box":
                boxes.append((t.name, [v for v in clean(t.y) if v == v]))
            elif t.type == "heatmap":
                z = np.array([[np.nan if v is None else v for v in r] for r in t.z], float)
                cs = [(float(p), to_rgb(c)) for p, c in t.colorscale]
                im = ax.imshow(z, cmap=LinearSegmentedColormap.from_list("c", cs), vmin=t.zmin, vmax=t.zmax, aspect="auto")
                ax.grid(False)
                lx = max(len(str(i)) for i in t.x)
                ax.set_xticks(range(len(t.x)), [str(i) for i in t.x], rotation=40 if lx * len(t.x) > 80 else 0, ha="right" if lx * len(t.x) > 80 else "center")
                ax.set_yticks(range(len(t.y)), [str(i) for i in t.y])
                f.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
                if t.text is not None:
                    for i, r in enumerate(t.text):
                        for j, v in enumerate(r):
                            if v:
                                lum = np.dot(im.cmap(im.norm(z[i, j]))[:3], [0.3, 0.59, 0.11])
                                ax.text(j, i, v, ha="center", va="center", fontsize=7.5, color="white" if lum < 0.55 else INK)
        if boxes:
            ax.boxplot([b[1] for b in boxes], tick_labels=[b[0] for b in boxes], widths=0.5, patch_artist=True, boxprops=dict(facecolor="#cce3fd", edgecolor=PAL[0]), medianprops=dict(color="#0f4a96", lw=1.6),
                       whiskerprops=dict(color=PAL[0]), capprops=dict(color=PAL[0]), flierprops=dict(marker="o", ms=3, mec=PAL[0], mfc="none"))
            ax.grid(False, axis="x")
            if sum(len(str(b[0])) for b in boxes) > 90:
                plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        for s in fig.layout.shapes or ():
            if s.yref == "paper":
                ax.axvline(pd.Timestamp(s.x0) if isinstance(s.x0, str) else s.x0, color=INK2, ls="--", lw=1.1)
            elif s.xref == "paper":
                ax.axhline(s.y0, color=INK2, ls="--", lw=1.1)
        for an in fig.layout.annotations or ():
            if an.yref == "paper" and an.text:
                ax.annotate(an.text, (pd.Timestamp(an.x) if isinstance(an.x, str) else an.x, 1), xycoords=("data", "axes fraction"), fontsize=7.5, color=INK2, va="top", xytext=(3, -2), textcoords="offset points")
            elif an.xref == "paper" and an.text:
                ax.annotate(an.text, (1, an.y), xycoords=("axes fraction", "data"), fontsize=7.5, color=INK2, ha="right", xytext=(0, 3), textcoords="offset points")
        la = fig.layout
        ax.set_xlabel(la.xaxis.title.text or "")
        ax.set_ylabel(la.yaxis.title.text or "")
        if la.xaxis.visible is False:
            ax.axis("off")
        for a_, setl, sets in ((la.xaxis, ax.set_xlim, ax.set_xscale), (la.yaxis, ax.set_ylim, ax.set_yscale)):
            if a_.type == "log":
                sets("log")
            elif a_.range is not None and not isinstance(a_.range[0], str):
                setl(*a_.range)
        if la.showlegend:
            hs, ls = ax.get_legend_handles_labels()
            if hs:
                ax.legend(hs, ls, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=min(4, len(hs)), frameon=False, fontsize=8)
        buf = io.BytesIO()
        f.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
        plt.close(f)
    return buf.getvalue()
