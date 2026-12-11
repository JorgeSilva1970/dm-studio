"""Templates Excel para preencher fora da aplicação.

Cada ficheiro tem três folhas, por esta ordem:
  Instruções - para que serve, passos, regras de preenchimento e dicionário de colunas (significado, tipo, obrigatória, exemplo)
  Dados      - cabeçalhos prontos, em branco, com listas de valores sugeridos e formato de data
  Exemplo    - 25 linhas preenchidas, que também se podem carregar para experimentar
"""
from __future__ import annotations

import io
import zipfile

import pandas as pd

from .data import kind
from .i18n import tr

NAVY, BLUE, LIGHT, PALE = "1F3B57", "1F5F8B", "EEF3F6", "F7F9FA"

# chave: (base de exemplo, título, páginas da aplicação, como organizar, {coluna obrigatória: papel}, notas extra)
T = {
    "01_classificacao": ("churn", ("Classificação: prever uma categoria", "Classification: predict a category"), ("Classificação; Explicar e prever; Seleção de variáveis; Testes de hipóteses; Regressão explicativa", "Classification; Explain & predict; Feature selection; Hypothesis tests; Explanatory regression"),
                         ("Uma linha por caso (cliente, apólice, pedido). Uma coluna por característica conhecida ANTES do resultado. Uma coluna com o resultado a prever (alvo), com poucas categorias.", "One row per case. One column per characteristic known BEFORE the outcome. One column with the outcome to predict (target), with few categories."),
                         {"cancelou": ("Alvo: o que se quer prever", "Target: what to predict")}, ("Não inclua colunas que só se conhecem depois do resultado (por exemplo, motivo do cancelamento): o modelo pareceria perfeito e falharia na prática. Cada classe do alvo deve ter pelo menos 6 casos; idealmente, 50 ou mais.", "Do not include columns only known after the outcome. Each target class needs at least 6 cases; ideally 50+.")),
    "02_regressao": ("casas", ("Regressão: prever um número", "Regression: predict a number"), ("Regressão; Explicar e prever; Regressão explicativa; Seleção de variáveis", "Regression; Explain & predict; Explanatory regression; Feature selection"),
                     ("Uma linha por caso. Uma coluna numérica com o valor a prever (alvo) e as restantes com as características.", "One row per case. A numeric target column and the characteristics in the others."),
                     {"preco_eur": ("Alvo: o valor a prever", "Target: the value to predict")}, ("Recomenda-se pelo menos 10 casos por variável explicativa. Valores monetários sem símbolo de moeda.", "At least 10 cases per feature are advised. Money values without currency symbols.")),
    "03_segmentacao": ("segmentos", ("Segmentação e redução de dimensão", "Clustering and dimensionality reduction"), ("Segmentação (clusters); Redução de dimensão; Explorar", "Clustering; Dimensionality reduction; Explore"),
                       ("Uma linha por caso a agrupar. Colunas com as características que definem a semelhança. Não há alvo.", "One row per case. Columns with the characteristics that define similarity. No target."),
                       {}, ("Inclua apenas variáveis relevantes para a decisão; um identificador pode existir mas não entra no cálculo.", "Include only decision-relevant variables; an identifier may exist but is not used.")),
    "04_anomalias": ("fraude", ("Deteção de anomalias", "Anomaly detection"), ("Anomalias; Classificação (se houver rótulo)", "Anomalies; Classification (if labelled)"),
                     ("Uma linha por caso (sinistro, transação, leitura de sensor). Colunas numéricas ou categóricas. Uma coluna com o rótulo confirmado é opcional e serve só para validar.", "One row per case. Numeric or categorical columns. A confirmed label column is optional and only used for validation."),
                     {}, ("Deixe vazio o rótulo dos casos ainda não verificados.", "Leave the label empty for unchecked cases.")),
    "05_transacoes": ("cesto", ("Transações: associação, sequências, RFM e coortes", "Transactions: association, sequences, RFM and cohorts"), ("Associação e sequências; Valor do cliente (RFM)", "Association & sequences; Customer value (RFM)"),
                      ("Uma linha por produto em cada fatura. Repita o número da fatura e a data em todas as linhas do mesmo cesto.", "One row per product in each invoice. Repeat the invoice number and date on every line of the same basket."),
                      {"fatura": ("Transação (cesto)", "Transaction (basket)"), "produto": ("Item", "Item"), "cliente": ("Cliente (sequências e RFM)", "Customer (sequences and RFM)"), "data": ("Data (sequências e RFM)", "Date (sequences and RFM)"), "valor": ("Valor (RFM)", "Value (RFM)")}, ("Use sempre a mesma grafia para cada produto. Para regras de associação bastam fatura e produto.", "Always spell each product the same way. For association rules, invoice and product are enough.")),
    "06_serie_temporal": ("vendas", ("Série temporal e previsão", "Time series and forecasting"), ("Séries temporais", "Time series"),
                          ("Uma linha por período (dia, semana, mês), por ordem e sem saltos. Pelo menos dois ciclos completos (por exemplo, 24 meses) mais o horizonte a prever.", "One row per period, in order and without gaps. At least two full cycles plus the forecast horizon."),
                          {"mes": ("Data do período", "Period date"), "chamadas": ("Valor a prever", "Value to forecast")}, ("Se tiver registos individuais (uma linha por chamada), também pode carregá-los: a aplicação soma-os por período.", "Individual records also work: the app sums them by period.")),
    "07_sobrevivencia": ("colaboradores", ("Análise de sobrevivência", "Survival analysis"), ("Sobrevivência", "Survival"),
                         ("Uma linha por caso. Tempo observado até ao acontecimento ou até hoje, e 1 se o acontecimento já ocorreu, 0 se ainda não (censurado).", "One row per case. Time observed until the event or until today, and 1 if the event occurred, 0 if not yet (censored)."),
                         {"meses": ("Tempo de observação", "Observation time"), "saiu": ("Acontecimento (1/0)", "Event (1/0)")}, ("Use a mesma unidade de tempo para todos (dias, meses). Não exclua os casos que ainda não tiveram o acontecimento.", "Use the same time unit for all. Do not exclude cases without the event.")),
    "08_textos": ("comentarios", ("Mineração de texto", "Text mining"), ("Mineração de texto", "Text mining"),
                  ("Um texto por linha (comentário, reclamação, resposta aberta). Colunas de data, grupo ou classe são opcionais.", "One text per row. Date, group or class columns are optional."),
                  {"comentario": ("Texto a analisar", "Text to analyse")}, ("São precisos pelo menos 20 textos; 200 ou mais dão temas mais estáveis. Retire dados pessoais (nomes, contactos) antes de carregar.", "At least 20 texts; 200+ give more stable topics. Remove personal data first.")),
    "09_avaliacoes": ("avaliacoes", ("Sistemas de recomendação", "Recommender systems"), ("Recomendação", "Recommendation"),
                      ("Uma linha por avaliação: quem avaliou, o quê e com que nota. Em vez da nota pode usar a quantidade comprada.", "One row per rating: who, what and the score. Purchased quantity also works."),
                      {"utilizador": ("Utilizador", "User"), "produto": ("Item", "Item"), "avaliacao": ("Avaliação (número)", "Rating (number)")}, ("São precisos pelo menos 10 utilizadores e 4 itens, e várias avaliações por utilizador.", "At least 10 users and 4 items, with several ratings per user.")),
    "10_rede": ("rede", ("Análise de redes", "Network analysis"), ("Redes", "Networks"),
                ("Uma linha por ligação: origem, destino e, se existir, o peso (número de mensagens, valor transacionado).", "One row per link: source, target and optional weight."),
                {"origem": ("Origem", "Source"), "destino": ("Destino", "Target")}, ("Escreva cada nome sempre da mesma forma. Ligações repetidas são somadas.", "Spell each name consistently. Repeated links are summed.")),
    "11_efeito_causal": ("campanha", ("Efeito causal e teste A/B", "Causal effect and A/B test"), ("Inferência causal; Testes de hipóteses e A/B", "Causal inference; Hypothesis & A/B tests"),
                         ("Uma linha por caso: quem recebeu a ação (1/0), o resultado e as características medidas ANTES da ação.", "One row per case: who received the action (1/0), the outcome and characteristics measured BEFORE it."),
                         {"recebeu_campanha": ("Tratamento (1/0)", "Treatment (1/0)"), "gasto_posterior": ("Resultado", "Outcome")}, ("Não inclua como variável de confusão nada que tenha sido medido depois da ação.", "Do not include anything measured after the action as a confounder.")),
    "12_antes_depois": ("did", ("Diferenças em diferenças (antes/depois)", "Difference-in-differences (before/after)"), ("Inferência causal → Diferenças em diferenças", "Causal inference → Difference-in-differences"),
                        ("Uma linha por unidade e período: unidade, grupo (com/sem intervenção), período, se é depois da intervenção (1/0) e o resultado.", "One row per unit and period: unit, group, period, after-intervention flag (1/0) and outcome."),
                        {"grupo": ("Grupo tratado / controlo", "Treated / control group"), "depois": ("Antes (0) / depois (1)", "Before (0) / after (1)"), "satisfacao": ("Resultado", "Outcome")}, ("Inclua vários períodos antes da intervenção, para verificar se os grupos evoluíam em paralelo.", "Include several pre-intervention periods to check parallel trends.")),
}
EXTRA_LEG = {"cliente_id": ("Identificador do cliente (não entra nos modelos)", "Customer identifier (not used by models)"), "sinistro_id": ("Identificador do sinistro", "Claim identifier"), "loja": ("Identificador da loja (unidade repetida)", "Store identifier (repeated unit)"),
             "data": ("Data", "Date"), "comentario_id": ("Identificador do comentário", "Comment identifier"), "colaborador_id": ("Identificador do colaborador", "Employee identifier")}


def _type(s: pd.Series) -> str:
    k = kind(s)
    if k == "date":
        return tr("Data (AAAA-MM-DD ou DD/MM/AAAA)", "Date (YYYY-MM-DD or DD/MM/YYYY)")
    if k == "bin":
        return tr("Dois valores: ", "Two values: ") + " / ".join(str(int(v)) if isinstance(v, float) and v == int(v) else str(v) for v in sorted(s.dropna().unique(), key=str))
    if k == "id":
        return tr("Identificador", "Identifier")
    if k == "text":
        return tr("Texto livre", "Free text")
    if pd.api.types.is_numeric_dtype(s):
        return tr("Número inteiro", "Whole number") if (s.dropna() % 1 == 0).all() else tr("Número decimal", "Decimal number")
    return tr("Categoria", "Category") + f" ({s.nunique()} " + tr("valores no exemplo)", "values in the example)")


def _ex(v) -> str:
    if isinstance(v, pd.Timestamp):
        return f"{v:%Y-%m-%d}"
    if isinstance(v, float):
        return f"{v:g}".replace(".", tr(",", ".")) if v == v else ""
    return str(v)[:60]


def build(key: str) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from .demos import DEMOS, load
    demo, title, pages, how, req, note = T[key]
    df = load(demo).head(25)
    leg = DEMOS[demo][9]
    wb = Workbook()
    ws = wb.active
    ws.title = tr("Instruções", "Instructions")
    F = lambda **k: Font(name="Arial", **k)
    fill = lambda c: PatternFill("solid", fgColor=c)
    thin = Border(bottom=Side(style="thin", color="D5DBDB"))
    wrap = Alignment(wrap_text=True, vertical="top")
    for c, w in zip("ABCDE", (26, 58, 30, 14, 26)):
        ws.column_dimensions[c].width = w
    r = 1

    def line(a, b="", bold=False, size=10, color="1D2733", bg=None, merge=True):
        nonlocal r
        ws.cell(r, 1, a).font = F(bold=bold, size=size, color=color)
        if not b:
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
            ws.row_dimensions[r].height = size * 1.7
        if b:
            ws.cell(r, 2, b).font = F(size=10)
        if merge and b:
            ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=5)
        for c in range(1, 6):
            ws.cell(r, c).alignment = wrap
            if bg:
                ws.cell(r, c).fill = fill(bg)
        if b:
            ws.row_dimensions[r].height = max(15, 15 * (1 + len(str(b)) // 105))
        r += 1

    def section(t):
        nonlocal r
        r += 1
        line(t, bold=True, size=12, color="FFFFFF", bg=BLUE)
    line(f"DM Studio · {tr(*title)}", bold=True, size=16, color=NAVY)
    line(tr("Template para preencher fora da aplicação e carregar depois.", "Template to fill in outside the app and upload later."), color="566573")
    section(tr("1. Para que serve", "1. Purpose"))
    line(tr("Análise", "Analysis"), tr(*title))
    line(tr("Páginas da aplicação", "App pages"), tr(*pages))
    line(tr("Como organizar os dados", "How to organise the data"), tr(*how))
    if note:
        line(tr("Atenção", "Note"), tr(*note))
    section(tr("2. Passos", "2. Steps"))
    steps = [tr("Veja a folha «Exemplo» para perceber o formato.", "Look at the “Exemplo” sheet to see the format."),
             tr("Preencha a folha «Dados» a partir da linha 2, um caso por linha. Não altere a linha 1 sem necessidade.", "Fill the “Dados” sheet from row 2, one case per row."),
             tr("Pode mudar nomes de colunas, acrescentar ou retirar colunas: na aplicação indica o papel de cada uma.", "You may rename, add or remove columns: in the app you choose each column's role."),
             tr("Guarde o ficheiro (.xlsx). Na aplicação: Início → Carregar ficheiro → escolha a folha «Dados» → Abrir.", "Save as .xlsx. In the app: Home → Upload file → choose the “Dados” sheet → Open."),
             tr(f"Abra a página {tr(*pages).split(';')[0]} e escolha as colunas indicadas no dicionário abaixo.", f"Open the {tr(*pages).split(';')[0]} page and choose the columns listed below."),
             tr("Para experimentar sem preencher nada, carregue a folha «Exemplo».", "To try without filling anything, upload the “Exemplo” sheet.")]
    for i, s in enumerate(steps, 1):
        line(f"{tr('Passo', 'Step')} {i}", s)
    section(tr("3. Regras de preenchimento", "3. Filling rules"))
    for a, b in ((tr("Uma tabela simples", "One plain table"), tr("Sem linhas de título, totais, subtotais, células unidas ou linhas em branco pelo meio.", "No title rows, totals, merged cells or blank rows in between.")),
                 (tr("Números", "Numbers"), tr("Só o número, sem unidades nem símbolos (escreva 1250,50 e não 1.250,50 €). Vírgula ou ponto decimal são aceites.", "Numbers only, no units or symbols. Decimal comma or point accepted.")),
                 (tr("Datas", "Dates"), tr("Formato de data do Excel, ou texto AAAA-MM-DD ou DD/MM/AAAA, sempre igual na coluna.", "Excel date format, or YYYY-MM-DD / DD/MM/YYYY text, consistent in the column.")),
                 (tr("Categorias", "Categories"), tr("Escreva sempre da mesma forma (Lisboa, não lisboa/LISBOA). As listas na folha Dados sugerem valores, mas aceitam outros.", "Spell consistently. Lists in the Dados sheet suggest values but accept others.")),
                 (tr("Valores em falta", "Missing values"), tr("Deixe a célula vazia. Não escreva 0, «-» ou «n/d» quando o valor é desconhecido.", "Leave the cell empty. Do not write 0, “-” or “n/a” for unknown values.")),
                 (tr("Dados pessoais", "Personal data"), tr("Use códigos em vez de nomes, NIF ou contactos sempre que possível.", "Use codes instead of names, tax IDs or contacts where possible."))):
        line(a, b)
    section(tr("4. Dicionário de colunas", "4. Column dictionary"))
    for c, h in enumerate((tr("Coluna", "Column"), tr("Significado", "Meaning"), tr("Tipo de valor", "Value type"), tr("Obrigatória", "Required"), tr("Exemplo", "Example")), 1):
        x = ws.cell(r, c, h)
        x.font, x.fill = F(bold=True, color=NAVY), fill(LIGHT)
    r += 1
    for i, c in enumerate(df.columns):
        role = req.get(c)
        mean = leg.get(c) or tr(*EXTRA_LEG.get(c, ("", ""))) or c
        vals = (c, mean + (f" · {tr(*role)}" if role else ""), _type(df[c]), tr("Sim", "Yes") if role else tr("Opcional", "Optional"), _ex(df[c].dropna().iloc[0]) if df[c].notna().any() else "")
        for j, v in enumerate(vals, 1):
            x = ws.cell(r, j, v)
            x.font, x.alignment, x.border = F(bold=j == 1 or (j == 4 and bool(role)), size=10, color="B03A2E" if j == 4 and role else "1D2733"), wrap, thin
            if i % 2:
                x.fill = fill(PALE)
        r += 1
    ws.sheet_view.showGridLines = False
    for sh in [ws]:
        sh.page_setup.orientation, sh.page_setup.fitToWidth, sh.page_setup.fitToHeight = "landscape", 1, 0
        sh.sheet_properties.pageSetUpPr.fitToPage = True
    # ---------------------------------------------------- Dados e Exemplo
    for name, data in ((tr("Dados", "Dados"), df.head(0)), (tr("Exemplo", "Exemplo"), df)):
        s = wb.create_sheet("Dados" if data.empty else "Exemplo")
        for j, c in enumerate(df.columns, 1):
            h = s.cell(1, j, c)
            h.font, h.fill, h.alignment = F(bold=True, color="FFFFFF"), fill("B03A2E" if c in req else BLUE), Alignment(wrap_text=True, vertical="center")
            s.column_dimensions[h.column_letter].width = max(13, min(45, max(len(c) + 4, max([len(_ex(v)) for v in df[c]] + [0]) + 3)))
            for i, v in enumerate(data[c] if not data.empty else [], 2):
                x = s.cell(i, j, None if pd.isna(v) else (v.to_pydatetime() if isinstance(v, pd.Timestamp) else v.item() if hasattr(v, "item") else v))
                x.font = F(size=10)
                if isinstance(v, pd.Timestamp):
                    x.number_format = "yyyy-mm-dd"
            if data.empty:
                if pd.api.types.is_datetime64_any_dtype(df[c]):
                    for i in range(2, 1001):
                        s.cell(i, j).number_format = "yyyy-mm-dd"
                k = kind(df[c])
                opts = [str(int(v)) if isinstance(v, float) and v == int(v) else str(v) for v in df[c].dropna().unique()]
                if k in ("bin", "cat") and len(opts) <= 15 and sum(len(o) + 1 for o in opts) < 250:
                    dv = DataValidation(type="list", formula1='"' + ",".join(sorted(opts)) + '"', allow_blank=True, showErrorMessage=True, errorStyle="warning",
                                        errorTitle=tr("Valor fora da lista", "Value not in list"), error=tr("Este valor não está na lista sugerida. Pode mantê-lo se estiver correto.", "Not in the suggested list. Keep it if correct."))
                    s.add_data_validation(dv)
                    dv.add(f"{h.column_letter}2:{h.column_letter}5000")
        s.freeze_panes = "A2"
        s.page_setup.orientation, s.page_setup.fitToWidth, s.page_setup.fitToHeight = "landscape", 1, 0
        s.sheet_properties.pageSetUpPr.fitToPage = True
        s.print_title_rows = "1:1"
        if data.empty:
            s.cell(1, len(df.columns) + 2, tr("← Cabeçalhos a vermelho: colunas obrigatórias. Preencha a partir da linha 2.", "← Red headers: required columns. Fill from row 2.")).font = F(italic=True, size=9, color="566573")
    wb.active = 0
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def filename(key: str) -> str:
    return f"DM_Studio_template_{key}.xlsx"


def readme() -> str:
    L = [tr("TEMPLATES DO DM STUDIO", "DM STUDIO TEMPLATES"), "",
         tr("Cada ficheiro tem três folhas:", "Each file has three sheets:"),
         tr("  1. Instruções - para que serve, passos, regras e dicionário de colunas", "  1. Instructions - purpose, steps, rules and column dictionary"),
         tr("  2. Dados      - em branco, para preencher (cabeçalhos a vermelho = obrigatórios)", "  2. Dados      - blank, to fill in (red headers = required)"),
         tr("  3. Exemplo    - 25 linhas preenchidas; pode carregá-la para experimentar", "  3. Exemplo    - 25 filled rows; upload it to try"), "",
         tr("Carregar: Início → Carregar ficheiro → folha «Dados» → Abrir este ficheiro.", "Upload: Home → Upload file → “Dados” sheet → Open this file."), ""]
    L += [f"{filename(k)}  ->  {tr(*v[1])}  ({tr(*v[2])})" for k, v in T.items()]
    return "\r\n".join(L)


def zip_all() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(tr("00_LEIA-ME.txt", "00_README.txt"), readme())
        for k in T:
            z.writestr(filename(k), build(k))
    return buf.getvalue()
