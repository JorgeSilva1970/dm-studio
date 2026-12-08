"""Contrato único de resultados.

Todos os motores (pasta engines/) devolvem um objeto Analysis. A interface, os relatórios (HTML, Word, PDF),
a base de dados e o agente IA consomem sempre este mesmo objeto, por isso um modelo novo só precisa de um motor.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from .i18n import get_lang, tr


class DataError(ValueError):
    """Erro de dados com mensagem destinada ao utilizador."""


# ------------------------------------------------------------------ formatação
def num(x, d: int = 3) -> str:
    """Número legível, com vírgula decimal em português."""
    if x is None:
        return "—"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "—"
    if math.isinf(x):
        return "∞" if x > 0 else "−∞"
    if x == int(x) and abs(x) < 1e15:
        s = f"{int(x):,}"
    elif abs(x) >= 1000:
        s = f"{x:,.0f}"
    elif abs(x) >= 100:
        s = f"{x:,.{min(d, 1)}f}"
    elif x != 0 and abs(x) < 10 ** (-d):
        s = f"{x:.1e}"
    else:
        s = f"{x:.{d}f}"
    if get_lang() == "pt":
        s = s.replace(",", " ").replace(".", ",")
    return s.replace("-", "−") if s.startswith("-") else s


def pct(x, d: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    s = f"{100 * float(x):.{d}f}%"
    return s.replace(".", ",") if get_lang() == "pt" else s


def pval(p) -> str:
    if p is None or math.isnan(p):
        return "p = —"
    return ("p < 0,001" if get_lang() == "pt" else "p < 0.001") if p < 0.001 else "p = " + num(p, 3)


def join(items, last=None) -> str:
    items = [str(i) for i in items]
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {last or tr('e', 'and')} " + items[-1]


# ------------------------------------------------------------------ blocos
@dataclass
class Fig:
    title: str
    fig: object
    read: str = ""   # como se lê o gráfico
    say: str = ""    # o que este gráfico mostra nestes dados
    kind: str = "fig"


@dataclass
class Tab:
    title: str
    df: pd.DataFrame
    note: str = ""
    kind: str = "tab"


@dataclass
class Analysis:
    key: str
    title: str
    dataset: str = ""
    params: dict = field(default_factory=dict)
    kpis: list = field(default_factory=list)        # (rótulo, valor, legenda)
    findings: list = field(default_factory=list)    # conclusões interpretadas
    cautions: list = field(default_factory=list)    # limitações e avisos
    actions: list = field(default_factory=list)     # próximos passos
    blocks: list = field(default_factory=list)
    models: list = field(default_factory=list)      # chaves do catálogo teórico
    ai_text: str = ""
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))
    extra: dict = field(default_factory=dict)       # objetos em memória (modelo treinado, tabelas completas)

    def kpi(self, label, value, help_=""):
        self.kpis.append((label, value, help_))

    def add_fig(self, title, fig, read="", say=""):
        self.blocks.append(Fig(title, fig, read, say))

    def add_tab(self, title, df, note=""):
        self.blocks.append(Tab(title, df, note))

    def find(self, *t):
        self.findings += [x for x in t if x]

    def warn(self, *t):
        self.cautions += [x for x in t if x and x not in self.cautions]

    def act(self, *t):
        self.actions += [x for x in t if x]

    # -------------------------------------------------------------- serialização
    def to_dict(self, max_rows: int = 200) -> dict:
        d = {k: getattr(self, k) for k in ("key", "title", "dataset", "params", "kpis", "findings", "cautions",
                                           "actions", "models", "ai_text", "created")}
        d["blocks"] = []
        for b in self.blocks:
            if b.kind == "fig":
                d["blocks"].append({"kind": "fig", "title": b.title, "read": b.read, "say": b.say, "fig": b.fig.to_json()})
            else:
                d["blocks"].append({"kind": "tab", "title": b.title, "note": b.note,
                                    "df": json.loads(b.df.head(max_rows).to_json(orient="split", date_format="iso", default_handler=str))})
        return json.loads(json.dumps(d, default=_json, ensure_ascii=False).replace("NaN", "null").replace("-Infinity", "null").replace("Infinity", "null"))

    @classmethod
    def from_dict(cls, d: dict) -> "Analysis":
        import plotly.graph_objects as go
        a = cls(**{k: d.get(k) for k in ("key", "title", "dataset", "params", "findings", "cautions", "actions", "models", "ai_text", "created")})
        a.kpis = [tuple(k) for k in d.get("kpis", [])]
        for b in d.get("blocks", []):
            if b["kind"] == "fig":
                a.add_fig(b["title"], go.Figure(json.loads(b["fig"])), b.get("read", ""), b.get("say", ""))
            else:
                t = b["df"]
                a.add_tab(b["title"], pd.DataFrame(t["data"], columns=t["columns"]), b.get("note", ""))
        return a

    def as_text(self, max_rows: int = 25, max_chars: int = 30000) -> str:
        """Versão textual para o agente IA (resultados e tabelas resumidas, nunca a base de dados completa)."""
        out = [f"# {self.title} [{self.key}]", f"dataset: {self.dataset}", "params: " + json.dumps(self.params, default=_json, ensure_ascii=False)]
        out += ["KPIs: " + "; ".join(f"{k[0]} = {k[1]}" for k in self.kpis)]
        out += ["Findings:"] + [f"- {f}" for f in self.findings]
        if self.cautions:
            out += ["Cautions:"] + [f"- {f}" for f in self.cautions]
        for b in self.blocks:
            if b.kind == "tab":
                out += [f"Table: {b.title}", b.df.head(max_rows).to_csv(index=False)]
            elif b.say:
                out += [f"Chart: {b.title} -> {b.say}"]
        return "\n".join(out)[:max_chars]


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
