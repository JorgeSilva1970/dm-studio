"""Relatórios a partir de objetos Analysis: HTML interativo, Word e PDF (com gráficos), Excel com tabelas e templates em branco."""
from __future__ import annotations

import html
import io
import re
import zipfile
from datetime import datetime

import pandas as pd

from . import catalog as K
from .charts import to_png
from .i18n import tr
from .result import Analysis, num

NAVY, BLUE, LIGHT = "#1F3B57", "#1F5F8B", "#EEF3F6"


# ------------------------------------------------------------------ Markdown mínimo, comum aos três formatos
def md_blocks(txt: str) -> list[tuple]:
    """Divide Markdown em blocos: ('h', nível, texto), ('p', texto), ('ul'|'ol', [itens]), ('t', [linhas])."""
    out, ls, i = [], (txt or "").replace("\r", "").split("\n"), 0
    while i < len(ls):
        s = ls[i].strip()
        if not s or re.fullmatch(r"[-*_]{3,}", s):
            i += 1
            continue
        m = re.match(r"(#{1,6})\s+(.*)", s)
        if m:
            out.append(("h", len(m.group(1)), m.group(2).strip("# ")))
            i += 1
        elif s.startswith("|"):
            rows = []
            while i < len(ls) and ls[i].strip().startswith("|"):
                c = [x.strip() for x in ls[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", x) for x in c):
                    rows.append(c)
                i += 1
            if rows:
                w = max(map(len, rows))
                out.append(("t", [r + [""] * (w - len(r)) for r in rows]))
        elif re.match(r"([-*•]|\d+[.)])\s+", s):
            k = "ol" if s[0].isdigit() else "ul"
            it = []
            while i < len(ls) and re.match(r"\s*([-*•]|\d+[.)])\s+", ls[i]):
                it.append(re.sub(r"^\s*([-*•]|\d+[.)])\s+", "", ls[i]).strip())
                i += 1
            out.append((k, it))
        else:
            p = []
            while i < len(ls) and ls[i].strip() and not re.match(r"\s*(#{1,6}\s|\||[-*•]\s|\d+[.)]\s)", ls[i]):
                p.append(ls[i].strip())
                i += 1
            if p:
                out.append(("p", " ".join(p)))
            else:
                i += 1
    return out


def spans(s: str) -> list[tuple[str, bool, bool]]:
    """[(texto, negrito, itálico)]"""
    out = []
    for p in re.split(r"(\*\*.+?\*\*|(?<!\*)\*[^*\s][^*]*\*(?!\*)|`[^`]+`)", s):
        if p.startswith("**") and p.endswith("**") and len(p) > 4:
            out.append((p[2:-2], True, False))
        elif p.startswith("*") and p.endswith("*") and len(p) > 2:
            out.append((p[1:-1], False, True))
        elif p.startswith("`") and p.endswith("`") and len(p) > 2:
            out.append((p[1:-1], False, False))
        elif p:
            out.append((p, False, False))
    return out


def inl(s: str, t=("strong", "em")) -> str:
    return "".join(f"<{t[0]}>{html.escape(x)}</{t[0]}>" if b else f"<{t[1]}>{html.escape(x)}</{t[1]}>" if i else html.escape(x) for x, b, i in spans(str(s)))


def md_html(txt: str) -> str:
    o = []
    for b in md_blocks(txt):
        if b[0] == "h":
            o.append(f"<h{min(6, b[1] + 2)}>{inl(b[2])}</h{min(6, b[1] + 2)}>")
        elif b[0] == "p":
            o.append(f"<p>{inl(b[1])}</p>")
        elif b[0] in ("ul", "ol"):
            o.append(f"<{b[0]}>" + "".join(f"<li>{inl(x)}</li>" for x in b[1]) + f"</{b[0]}>")
        else:
            o.append("<table class='t'><tr>" + "".join(f"<th>{inl(c)}</th>" for c in b[1][0]) + "</tr>" + "".join("<tr>" + "".join(f"<td>{inl(c)}</td>" for c in r) + "</tr>" for r in b[1][1:]) + "</table>")
    return "\n".join(o)


def cell(v) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return num(v, 3)
    return str(v)


def titles():
    return {"find": tr("Conclusões", "Conclusions"), "warn": tr("Limitações e avisos", "Limitations and warnings"), "act": tr("Próximos passos", "Next steps"), "read": tr("Como se lê", "How to read"), "say": tr("O que mostra", "What it shows"), "ai": tr("Análise do agente IA", "AI agent analysis"),
            "theory": tr("Métodos usados", "Methods used"), "params": tr("Parâmetros", "Parameters"), "exec": tr("Sumário executivo", "Executive summary"), "index": tr("Índice", "Contents")}


def theory(a: Analysis) -> list[dict]:
    seen, out = set(), []
    for m in a.models:
        g = K.get(m, a.key)
        if g and g["name"] not in seen and not g["key"].startswith("dummy"):
            seen.add(g["name"])
            out.append(g)
    return out


def summary(items: list[Analysis]) -> list[tuple[str, list[str]]]:
    return [(a.title, a.findings[:3]) for a in items]


# ------------------------------------------------------------------ HTML
CSS = f"""
body{{font-family:Georgia,'Times New Roman',serif;color:#1D2733;max-width:1000px;margin:32px auto;padding:0 20px;line-height:1.55}}
h1{{font-size:2rem;margin-bottom:.2rem;color:{NAVY}}}h2{{font-size:1.45rem;color:{NAVY};border-bottom:2px solid {BLUE};padding-bottom:4px;margin-top:2.6rem}}
h3{{font-size:1.1rem;margin:1.6rem 0 .3rem}}.meta{{color:#566573;font-size:.92rem}}
.scroll{{overflow-x:auto}}table.t{{border-collapse:collapse;width:100%;font-size:.84rem;font-family:Arial,sans-serif;margin:.5rem 0}}
table.t th{{background:{BLUE};color:#fff;text-align:left;padding:6px}}table.t td{{border-bottom:1px solid #D5DBDB;padding:5px 6px;vertical-align:top}}
.kpi{{display:flex;flex-wrap:wrap;gap:10px 30px;margin:14px 0;font-family:Arial,sans-serif;font-size:.85rem;color:#566573}}.kpi b{{display:block;font-size:1.3rem;color:#1D2733}}.kpi small{{display:block;max-width:210px}}
.note{{font-size:.9rem;color:#566573;margin:.2rem 0}}.say{{margin:.2rem 0 1rem}}.box{{background:{LIGHT};padding:10px 18px;margin:12px 0;border-radius:6px}}.warn{{background:#FDF6E9}}
nav a{{color:{BLUE}}}@media print{{body{{margin:0;max-width:none}}h2{{break-before:page}}.fig,table{{break-inside:avoid}}}}
"""


def to_html(items: list[Analysis], title: str, context: str = "", author: str = "", ai: str = "", offline=False) -> str:
    from plotly.offline import get_plotlyjs, get_plotlyjs_version
    t = titles()
    js = f"<script>{get_plotlyjs()}</script>" if offline else f"<script src='https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js' charset='utf-8'></script>"
    o = [f"<!doctype html><html lang='{tr('pt', 'en')}'><head><meta charset='utf-8'><title>{html.escape(title)}</title><meta name='viewport' content='width=device-width,initial-scale=1'>{js}<style>{CSS}</style></head><body>",
         f"<h1>{html.escape(title)}</h1><p class='meta'>{tr('Relatório gerado pelo DM Studio em', 'Report generated by DM Studio on')} {datetime.now():%Y-%m-%d %H:%M}" + (f" · {html.escape(author)}" if author else "") + "</p>"]
    if context:
        o.append(md_html(context))
    if ai:
        o.append(f"<h2>{t['ai']}</h2><div class='box'>{md_html(ai)}</div>")
    if len(items) > 1:
        o.append(f"<h2>{t['exec']}</h2>" + "".join(f"<p><a href='#a{i}'><strong>{html.escape(n)}</strong></a></p><ul>" + "".join(f"<li>{inl(x)}</li>" for x in f) + "</ul>" for i, (n, f) in enumerate(summary(items))))
    k = 0
    for i, a in enumerate(items):
        o.append(f"<h2 id='a{i}'>{html.escape(a.title)}</h2><p class='meta'>{tr('Dados', 'Data')}: {html.escape(a.dataset or '—')} · {a.created}</p>")
        if a.kpis:
            o.append("<div class='kpi'>" + "".join(f"<div>{html.escape(str(l))}<b>{html.escape(str(v))}</b><small>{inl(h)}</small></div>" for l, v, h in a.kpis) + "</div>")
        for cls, key, L in (("box", "find", a.findings), ("box warn", "warn", a.cautions), ("box", "act", a.actions)):
            if L:
                o.append(f"<div class='{cls}'><h3>{t[key]}</h3><ul>" + "".join(f"<li>{inl(x)}</li>" for x in L) + "</ul></div>")
        if a.ai_text:
            o.append(f"<div class='box'><h3>{t['ai']}</h3>{md_html(a.ai_text)}</div>")
        for b in a.blocks:
            o.append(f"<div class='fig'><h3>{html.escape(b.title)}</h3>")
            if b.kind == "fig":
                o.append(b.fig.to_html(full_html=False, include_plotlyjs=False, div_id=f"fig{k}", config={"displaylogo": False, "responsive": True}))
                k += 1
                if b.say:
                    o.append(f"<p class='say'><strong>{t['say']}:</strong> {inl(b.say)}</p>")
                if b.read:
                    o.append(f"<p class='note'><strong>{t['read']}:</strong> {inl(b.read)}</p>")
            else:
                o.append("<div class='scroll'><table class='t'><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in b.df.columns) + "</tr>" + "".join("<tr>" + "".join(f"<td>{html.escape(cell(v))}</td>" for v in r) + "</tr>" for r in b.df.head(60).itertuples(index=False, name=None)) + "</table></div>")
                if b.note:
                    o.append(f"<p class='note'>{inl(b.note)}</p>")
            o.append("</div>")
        th = theory(a)
        if th:
            o.append(f"<h3>{t['theory']}</h3><ul>" + "".join(f"<li><strong>{html.escape(g['name'])}.</strong> {html.escape(g['what'])} <em>{html.escape(g['care'])}</em> ({html.escape(g['ref'])})</li>" for g in th) + "</ul>")
    o.append("</body></html>")
    return "\n".join(o)


# ------------------------------------------------------------------ Word
def to_docx(items: list[Analysis], title: str, context: str = "", author: str = "", ai: str = "") -> bytes:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    t = titles()
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2)
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Arial", Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    st.paragraph_format.space_after = Pt(6)
    for n, z, c in (("Title", 24, NAVY), ("Heading 1", 17, NAVY), ("Heading 2", 13, BLUE), ("Heading 3", 11.5, "#1D2733")):
        h = d.styles[n]
        h.font.name, h.font.size, h.font.bold, h.font.color.rgb = "Arial", Pt(z), True, RGBColor.from_string(c[1:])
        rf = h.element.get_or_add_rPr().get_or_add_rFonts()
        for at in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(at)) is not None:
                del rf.attrib[qn(at)]

    def para(x, style=None, size=None, color=None, pre=None):
        p = d.add_paragraph(style=style)
        for tx, b, i in ([(pre + ": ", True, False)] if pre else []) + spans(str(x)):
            r = p.add_run(tx)
            r.bold, r.italic = b, i
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = RGBColor.from_string(color[1:])
        return p

    def shade(c, color):
        e = OxmlElement("w:shd")
        for a_, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", color[1:])):
            e.set(qn(a_), v)
        c._tc.get_or_add_tcPr().append(e)

    def table(head, rows, size=8.5):
        T = d.add_table(rows=1, cols=len(head))
        T.style, T.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
        h = OxmlElement("w:tblHeader")
        h.set(qn("w:val"), "true")
        T.rows[0]._tr.get_or_add_trPr().append(h)
        for c, x in zip(T.rows[0].cells, head):
            shade(c, BLUE)
            r = c.paragraphs[0].add_run(re.sub(r"\*\*", "", str(x)))
            r.bold, r.font.size, r.font.color.rgb = True, Pt(size), RGBColor(255, 255, 255)
        for i, row in enumerate(rows):
            cs = T.add_row().cells
            for c, x in zip(cs, row):
                if i % 2:
                    shade(c, "#F4F7F9")
                for tx, b, it in spans(cell(x)) or [("", False, False)]:
                    r = c.paragraphs[0].add_run(tx)
                    r.font.size, r.bold = Pt(size), b
        for row in T.rows:
            for c in row.cells:
                c.paragraphs[0].paragraph_format.space_after = Pt(1)
        d.add_paragraph().paragraph_format.space_after = Pt(2)

    def md(x):
        for b in md_blocks(x):
            if b[0] == "h":
                d.add_heading(re.sub(r"\*\*", "", b[2]), 3 if b[1] > 1 else 2)
            elif b[0] == "p":
                para(b[1])
            elif b[0] in ("ul", "ol"):
                for j in b[1]:
                    para(j, "List Bullet" if b[0] == "ul" else "List Number")
            else:
                table(b[1][0], b[1][1:])
    d.core_properties.title, d.core_properties.author = title, author or "DM Studio"
    d.add_paragraph(title, style="Title")
    para(f"{tr('Relatório gerado pelo DM Studio em', 'Report generated by DM Studio on')} {datetime.now():%Y-%m-%d %H:%M}" + (f" · {author}" if author else ""), size=9.5, color="#566573")
    if context:
        md(context)
    if ai:
        d.add_heading(t["ai"], 1)
        md(ai)
    if len(items) > 1:
        d.add_heading(t["exec"], 1)
        for n, f in summary(items):
            para(f"**{n}**")
            for x in f:
                para(x, "List Bullet")
    for a in items:
        h = d.add_heading(a.title, 1)
        h.paragraph_format.page_break_before = len(items) > 1 or bool(ai)
        para(f"{tr('Dados', 'Data')}: {a.dataset or '—'} · {a.created}", size=9.5, color="#566573")
        if a.kpis:
            table([tr("Indicador", "Indicator"), tr("Valor", "Value"), tr("Legenda", "Legend")], a.kpis, 9)
        for key, L in (("find", a.findings), ("warn", a.cautions), ("act", a.actions)):
            if L:
                d.add_heading(t[key], 2)
                for x in L:
                    para(x, "List Bullet")
        if a.ai_text:
            d.add_heading(t["ai"], 2)
            md(a.ai_text)
        for b in a.blocks:
            d.add_heading(b.title, 2)
            if b.kind == "fig":
                d.add_picture(io.BytesIO(to_png(b.fig)), width=Cm(16.2))
                d.paragraphs[-1].paragraph_format.keep_with_next = True
                if b.say:
                    para(b.say, pre=t["say"])
                if b.read:
                    para(b.read, size=9.5, color="#566573", pre=t["read"])
            else:
                df = b.df.iloc[:30, :9]
                table(list(df.columns), df.itertuples(index=False, name=None))
                if b.df.shape[0] > 30 or b.df.shape[1] > 9:
                    para(tr("Tabela abreviada; a versão completa está no ficheiro Excel.", "Abridged table; the full version is in the Excel file."), size=9, color="#566573")
                if b.note:
                    para(b.note, size=9.5, color="#566573")
        th = theory(a)
        if th:
            d.add_heading(t["theory"], 2)
            for g in th:
                para(f"**{g['name']}.** {g['what']} {g['care']} ({g['ref']})", "List Bullet")
    f = s.footer.paragraphs[0]
    r = f.add_run("DM Studio · ")
    r.font.size = Pt(8)
    for tp, tx in (("begin", None), (None, "PAGE"), ("end", None)):
        r = f.add_run()
        r.font.size = Pt(8)
        e = OxmlElement("w:fldChar" if tp else "w:instrText")
        if tp:
            e.set(qn("w:fldCharType"), tp)
        else:
            e.text = tx
        r._r.append(e)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------ PDF
def to_pdf(items: list[Analysis], title: str, context: str = "", author: str = "", ai: str = "") -> bytes:
    import os

    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    fd = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    if "DV" not in pdfmetrics.getRegisteredFontNames():
        for n, f in (("DV", "DejaVuSans"), ("DV-B", "DejaVuSans-Bold"), ("DV-I", "DejaVuSans-Oblique"), ("DV-BI", "DejaVuSans-BoldOblique")):
            pdfmetrics.registerFont(TTFont(n, os.path.join(fd, f + ".ttf")))
        pdfmetrics.registerFontFamily("DV", "DV", "DV-B", "DV-I", "DV-BI")
    t = titles()
    P = lambda n, z, c="#1D2733", **k: ParagraphStyle(n, fontName=k.pop("font", "DV"), fontSize=z, leading=z * 1.42, textColor=colors.HexColor(c), **k)
    T0, H1, H2, H3 = P("t", 20, NAVY, font="DV-B", spaceAfter=4), P("h1", 15, NAVY, font="DV-B", spaceBefore=4, spaceAfter=6, keepWithNext=1), P("h2", 11.5, BLUE, font="DV-B", spaceBefore=10, spaceAfter=4, keepWithNext=1), P("h3", 10, font="DV-B", spaceBefore=6, spaceAfter=3, keepWithNext=1)
    N, S, B = P("n", 9.5, spaceAfter=5), P("s", 8.2, "#566573", spaceAfter=6), P("b", 9.5, leftIndent=12, bulletIndent=2, spaceAfter=3)
    X, XH = P("x", 7), P("xh", 7, "#FFFFFF", font="DV-B")
    W = A4[0] - 4 * cm
    q = lambda s: re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", "", inl(s, ("b", "i")))

    def table(head, rows):
        rows = [[cell(v) for v in r] for r in rows]
        w = [max(6, min(38, max([len(str(h)) * .8] + [len(r[j]) for r in rows[:40]]))) for j, h in enumerate(head)]
        o = Table([[Paragraph(q(str(h)), XH) for h in head]] + [[Paragraph(q(v[:400]), X) for v in r] for r in rows], colWidths=[W * i / sum(w) for i in w], repeatRows=1)
        o.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BLUE)), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7F9")]), ("LINEBELOW", (0, 0), (-1, -1), .3, colors.HexColor("#D5DBDB")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        return o

    def md(x):
        o = []
        for b in md_blocks(x):
            if b[0] == "h":
                o.append(Paragraph(q(b[2]), H2 if b[1] == 1 else H3))
            elif b[0] == "p":
                o.append(Paragraph(q(b[1]), N))
            elif b[0] in ("ul", "ol"):
                o += [Paragraph(q(j), B, bulletText="•" if b[0] == "ul" else f"{i + 1}.") for i, j in enumerate(b[1])]
            else:
                o += [table(b[1][0], b[1][1:]), Spacer(1, 6)]
        return o
    E = [Paragraph(q(title), T0), Paragraph(q(f"{tr('Relatório gerado pelo DM Studio em', 'Report generated by DM Studio on')} {datetime.now():%Y-%m-%d %H:%M}" + (f" · {author}" if author else "")), S)]
    if context:
        E += md(context)
    if ai:
        E += [Paragraph(t["ai"], H1)] + md(ai)
    if len(items) > 1:
        E.append(Paragraph(t["exec"], H1))
        for n, f in summary(items):
            E += [Paragraph(q(n), H3)] + [Paragraph(q(x), B, bulletText="•") for x in f]
    for i, a in enumerate(items):
        if i or len(items) > 1 or ai:
            E.append(PageBreak())
        E += [Paragraph(q(a.title), H1), Paragraph(q(f"{tr('Dados', 'Data')}: {a.dataset or '—'} · {a.created}"), S)]
        if a.kpis:
            E += [table([tr("Indicador", "Indicator"), tr("Valor", "Value"), tr("Legenda", "Legend")], a.kpis), Spacer(1, 6)]
        for key, L in (("find", a.findings), ("warn", a.cautions), ("act", a.actions)):
            if L:
                E.append(Paragraph(t[key], H2))
                E += [Paragraph(q(x), B, bulletText="•") for x in L]
        if a.ai_text:
            E += [Paragraph(t["ai"], H2)] + md(a.ai_text)
        for b in a.blocks:
            if b.kind == "fig":
                png = to_png(b.fig)
                iw, ih = ImageReader(io.BytesIO(png)).getSize()
                w = W
                h = w * ih / iw
                if h > 15 * cm:
                    w, h = w * 15 * cm / h, 15 * cm
                E.append(KeepTogether([Paragraph(q(b.title), H2), Image(io.BytesIO(png), w, h), Spacer(1, 4)] + ([Paragraph(f"<b>{t['say']}:</b> {q(b.say)}", N)] if b.say else []) + ([Paragraph(f"<b>{t['read']}:</b> {q(b.read)}", S)] if b.read else [])))
            else:
                df = b.df.iloc[:40, :9]
                E += [CondPageBreak(3.5 * cm), Paragraph(q(b.title), H2), table(list(df.columns), df.itertuples(index=False, name=None)), Spacer(1, 3)]
                if b.df.shape[0] > 40 or b.df.shape[1] > 9:
                    E.append(Paragraph(tr("Tabela abreviada; a versão completa está no ficheiro Excel.", "Abridged table; the full version is in the Excel file."), S))
                if b.note:
                    E.append(Paragraph(q(b.note), S))
        th = theory(a)
        if th:
            E.append(Paragraph(t["theory"], H2))
            E += [Paragraph(q(f"**{g['name']}.** {g['what']} {g['care']} ({g['ref']})"), B, bulletText="•") for g in th]

    def foot(c, doc):
        c.saveState()
        c.setFont("DV", 7.5)
        c.setFillColor(colors.HexColor("#566573"))
        c.drawString(2 * cm, 1.1 * cm, "DM Studio · " + title[:80])
        c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, str(doc.page))
        c.restoreState()
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=1.9 * cm, title=title, author=author or "DM Studio").build(E, onFirstPage=foot, onLaterPages=foot)
    return buf.getvalue()


# ------------------------------------------------------------------ Excel
def _sheet(n, used):
    n = re.sub(r"[\[\]:*?/\\']", " ", str(n)).strip()[:28] or "Folha"
    b, i = n, 2
    while n.lower() in used:
        n = f"{b[:26]} {i}"
        i += 1
    used.add(n.lower())
    return n


def xlsx(sheets: dict[str, pd.DataFrame]) -> bytes:
    from openpyxl.styles import Alignment, Font, PatternFill
    buf, used = io.BytesIO(), set()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for n, df in sheets.items():
            df.to_excel(w, sheet_name=_sheet(n, used), index=False)
        for s in w.sheets.values():
            s.freeze_panes = "A2"
            for c in s[1]:
                c.font, c.fill, c.alignment = Font(bold=True, color="FFFFFF", name="Arial"), PatternFill("solid", fgColor=BLUE[1:]), Alignment(wrap_text=True, vertical="top")
            for col in s.columns:
                s.column_dimensions[col[0].column_letter].width = max(11, min(60, max(len(str(c.value or "")) for c in col[:80]) + 2))
            for row in s.iter_rows(min_row=2):          # texto que começa por = não deve ser executado como fórmula
                for c in row:
                    if c.data_type == "f":
                        c.data_type = "s"
    return buf.getvalue()


def tables_xlsx(items: list[Analysis]) -> bytes:
    sh = {tr("Resumo", "Summary"): pd.DataFrame([(a.title, l, v, h) for a in items for l, v, h in a.kpis], columns=[tr("Análise", "Analysis"), tr("Indicador", "Indicator"), tr("Valor", "Value"), tr("Legenda", "Legend")]),
          tr("Conclusões", "Conclusions"): pd.DataFrame([(a.title, k, x.replace("**", "")) for a in items for k, L in ((tr("Conclusão", "Conclusion"), a.findings), (tr("Aviso", "Warning"), a.cautions), (tr("Próximo passo", "Next step"), a.actions)) for x in L], columns=[tr("Análise", "Analysis"), tr("Tipo", "Type"), tr("Texto", "Text")])}
    for i, a in enumerate(items):
        for b in a.blocks:
            if b.kind == "tab":
                sh[f"{i + 1} {b.title}" + " " * list(sh).count(b.title)] = b.df
    return xlsx(sh)


# ------------------------------------------------------------------ templates
TEMPLATES = {
    "01_previsao_classificacao_regressao": ("churn", "Classificação, regressão, seleção de variáveis e clusters", "Uma linha por caso (cliente, sinistro, colaborador). Uma coluna por variável. Uma coluna com o resultado a prever (alvo)."),
    "02_transacoes": ("cesto", "Associação, sequências, RFM e coortes", "Uma linha por produto em cada fatura. Repita o número da fatura nas linhas do mesmo cesto."),
    "03_serie_temporal": ("vendas", "Séries temporais", "Uma linha por período, sem saltos. Data em AAAA-MM-DD ou DD/MM/AAAA. Pelo menos dois ciclos completos."),
    "04_textos": ("comentarios", "Mineração de texto", "Um texto por linha. Colunas de grupo e de classe são opcionais."),
    "05_avaliacoes": ("avaliacoes", "Sistemas de recomendação", "Uma linha por avaliação: quem avaliou, o quê e com que nota."),
    "06_sobrevivencia": ("colaboradores", "Análise de sobrevivência", "Uma linha por caso. Tempo de observação e 1 se o acontecimento ocorreu, 0 se ainda não (censurado)."),
    "07_rede": ("rede", "Análise de redes", "Uma linha por ligação: origem, destino e, se existir, o peso."),
    "08_efeito_causal": ("campanha", "Inferência causal", "Uma linha por caso: tratamento (0/1), resultado e as variáveis medidas antes do tratamento."),
    "09_antes_depois": ("did", "Diferenças em diferenças", "Uma linha por unidade e período: grupo, período, se é depois da intervenção e o resultado."),
}


def templates_zip() -> bytes:
    from .demos import DEMOS, load
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("00_LEIA-ME.txt", "Templates do DM Studio\r\n\r\nCada ficheiro tem três folhas: Instrucoes, Dados (em branco, para preencher) e Exemplo (preenchido).\r\nPreencha a folha Dados e carregue o ficheiro na página Início, escolhendo a folha Dados.\r\nPode mudar os nomes das colunas, acrescentar ou retirar colunas: na aplicação indica o papel de cada uma.\r\n\r\n" + "\r\n".join(f"{n}.xlsx - {u}" for n, (_, u, _) in TEMPLATES.items()))
        for n, (k, use, how) in TEMPLATES.items():
            df, leg = load(k).head(25), DEMOS[k][9]
            ins = [("Serve para", use), ("Como preencher", how), ("Folha Dados", "Preencha a partir da linha 2. Uma coluna = uma variável; não deixe linhas de título nem totais."), ("Números", "Use números simples, sem unidades. Vírgula ou ponto decimal são aceites."), ("Valores em falta", "Deixe a célula vazia."), ("Carregar", "Página Início → Carregar ficheiro → folha Dados."), ("", ""), ("COLUNA", "SIGNIFICADO")] + [(c, leg.get(c, "")) for c in df.columns]
            z.writestr(f"{n}.xlsx", xlsx({"Instrucoes": pd.DataFrame(ins, columns=["Tópico", "Instrução"]), "Dados": df.head(0), "Exemplo": df}))
    return buf.getvalue()
