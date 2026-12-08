"""Leitura, tipificação, qualidade e preparação de dados."""
from __future__ import annotations

import csv
import io
import re
import warnings

import numpy as np
import pandas as pd

from .i18n import tr
from .result import DataError, join, num, pct

KINDS = {"num": ("Numérica", "Numeric"), "cat": ("Categórica", "Categorical"), "bin": ("Binária", "Binary"), "date": ("Data", "Date"),
         "id": ("Identificador", "Identifier"), "text": ("Texto livre", "Free text"), "const": ("Constante", "Constant")}
MISSING = "(em falta)"


# ------------------------------------------------------------------ leitura
def _to_number(s: pd.Series, comma: bool = False) -> pd.Series | None:
    """Converte texto com formato português (1.234,56 €) ou inglês em número; None se não for numérico.
    comma=True quando o separador do CSV é ';' (nesse caso uma vírgula isolada é decimal)."""
    vals = [None if pd.isna(v) else re.sub(r"[€$£%\s\u00a0]", "", str(v)).replace("−", "-") for v in s]
    core = [v for v in vals if v]
    if not core:
        return None
    if np.mean([bool(re.fullmatch(r"[-+]?[\d.,]*\d[\d.,]*(?:[eE][-+]?\d+)?", v)) for v in core]) <= 0.98:
        return None
    # códigos como "00123" não devem perder os zeros
    if np.mean([bool(re.match(r"^0\d+$", v)) for v in core]) > 0.2 and any(len(v) > 1 for v in core):
        return None
    has_c = [v for v in core if "," in v]
    has_d = [v for v in core if "." in v]
    if has_c:
        dec_comma = any(v.count(",") == 1 and (not re.search(r",\d{3}$", v) or re.match(r"[-+]?0,", v) or ("." in v and v.index(".") < v.index(","))) for v in has_c) or (comma and all(v.count(",") == 1 for v in has_c))
        if dec_comma and any("." in v and v.index(".") > v.index(",") for v in has_c):
            dec_comma = False
    else:
        # só pontos: milhares apenas quando há pelo menos dois grupos (1.234.567) e nenhum valor contradiz
        dec_comma = any(v.count(".") > 1 for v in has_d) and all(re.fullmatch(r"[-+]?\d{1,3}(\.\d{3})+", v) for v in has_d)
    conv = (lambda v: v.replace(".", "").replace(",", ".")) if dec_comma else (lambda v: v.replace(",", ""))
    return pd.to_numeric(pd.Series([conv(v) if v else None for v in vals], index=s.index, dtype=object), errors="coerce").astype(float)


DATE_RX = r"\d{4}-\d{1,2}-\d{1,2}.*|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}.*|\d{4}/\d{1,2}/\d{1,2}.*"


def tidy(df: pd.DataFrame, comma: bool = False) -> pd.DataFrame:
    """Limpa nomes de colunas, remove linhas/colunas vazias e infere números e datas."""
    df = df.copy()
    names, seen = [], {}
    for i, c in enumerate(df.columns):
        n = re.sub(r"\s+", " ", str(c)).strip()
        if not n or n.lower().startswith("unnamed"):
            n = f"col_{i + 1}"
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    df.columns = names
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            df[c] = s.map({True: tr("Sim", "Yes"), False: tr("Não", "No")}).astype(object)
            continue
        if pd.api.types.is_numeric_dtype(s):
            if not isinstance(s.dtype, np.dtype):
                df[c] = s.astype(float)
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            try:
                df[c] = s.dt.tz_localize(None)
            except TypeError:
                df[c] = s.dt.tz_convert(None)
            continue
        s = s.astype(object)
        s = pd.Series([None if pd.isna(v) or str(v).strip() in ("", "NA", "N/A", "n/a", "NaN", "nan", "null", "None", "-", "#N/A", "#N/D") else (v.strip() if isinstance(v, str) else v) for v in s], index=s.index, dtype=object)
        t = s.dropna().astype(str)
        n = _to_number(s, comma)
        if n is not None:
            df[c] = n
            continue
        if len(t) and t.str.fullmatch(DATE_RX).mean() > 0.95:
            iso = t.str.match(r"\d{4}[-/]").mean() > 0.5
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = pd.to_datetime(s, errors="coerce", dayfirst=not iso, format="mixed")
            if d.notna().sum() >= 0.9 * len(t):
                try:
                    df[c] = d.dt.tz_localize(None)
                except (TypeError, AttributeError):
                    df[c] = d
                continue
        df[c] = pd.Series([np.nan if pd.isna(v) else str(v) for v in s], index=s.index, dtype=object)
    return df


def read_file(raw: bytes, name: str, sheet=0) -> pd.DataFrame:
    ext = name.lower().rsplit(".", 1)[-1]
    try:
        if ext in ("xlsx", "xlsm"):
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet)
        elif ext == "parquet":
            df = pd.read_parquet(io.BytesIO(raw))
        elif ext == "json":
            df = pd.read_json(io.BytesIO(raw))
        else:
            txt = None
            for enc in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    txt = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            head = "\n".join(txt.splitlines()[:30])
            try:
                sep = csv.Sniffer().sniff(head, delimiters=";,\t|").delimiter
            except csv.Error:
                sep = max(";,\t|", key=head.count)
            df = pd.read_csv(io.StringIO(txt), sep=sep, dtype=object, keep_default_na=False, na_values=[""], on_bad_lines="skip")
    except DataError:
        raise
    except Exception as e:
        raise DataError(tr(f"Não foi possível ler o ficheiro: {e}", f"Could not read the file: {e}")) from e
    df = tidy(df, comma=ext not in ("xlsx", "xlsm", "parquet", "json") and sep == ";")
    if df.empty:
        raise DataError(tr("O ficheiro não tem linhas com dados.", "The file has no data rows."))
    return df


def excel_sheets(raw: bytes) -> list[str]:
    import openpyxl
    return openpyxl.load_workbook(io.BytesIO(raw), read_only=True).sheetnames


# ------------------------------------------------------------------ tipificação
def kind(s: pd.Series) -> str:
    v = s.dropna()
    n = len(v)
    if n == 0:
        return "const"
    u = v.nunique()
    if u <= 1:
        return "const"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    name = str(s.name).lower()
    idname = bool(re.search(r"(^|_|\b)(id|uuid|codigo|código|nif|ref)(_|\b|$)", name)) or name.startswith("id_")
    if pd.api.types.is_numeric_dtype(s):
        if u == 2:
            return "bin"
        integer = np.allclose(v.to_numpy(float) % 1, 0)
        if integer and ((idname and u > 0.5 * n and u > 20) or (u == n and n > 30 and (np.diff(v.to_numpy(float)) == 1).all())):
            return "id"
        return "num"
    if u == 2:
        return "bin"
    t = v.astype(str)
    if t.str.len().mean() > 30 and t.str.count(" ").mean() > 3 and u > 0.3 * n:
        return "text"
    if (u > 0.9 * n and n > 30) or (idname and u > 0.3 * n):
        return "id"
    return "cat"


def kinds(df: pd.DataFrame) -> dict[str, str]:
    return {c: kind(df[c]) for c in df.columns}


def cols(df, *ks) -> list[str]:
    k = kinds(df)
    return [c for c in df.columns if k[c] in ks]


def numeric_cols(df) -> list[str]:
    return [c for c in cols(df, "num", "bin") if pd.api.types.is_numeric_dtype(df[c])]


def default_features(df, target=None) -> list[str]:
    return [c for c in cols(df, "num", "bin", "cat", "date") if c != target and not (kind(df[c]) == "cat" and df[c].nunique() > 100)]


# ------------------------------------------------------------------ qualidade
def describe_columns(df: pd.DataFrame, legends: dict | None = None) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s, k = df[c], kind(df[c])
        ex = "—"
        if k in ("num",) or (k == "bin" and pd.api.types.is_numeric_dtype(s)):
            ex = f"{tr('média', 'mean')} {num(s.mean(), 2)} · {tr('mín.', 'min')} {num(s.min(), 2)} · {tr('máx.', 'max')} {num(s.max(), 2)}"
        elif k == "date":
            ex = f"{s.min():%Y-%m-%d} → {s.max():%Y-%m-%d}"
        elif k not in ("const", "text"):
            vc = s.value_counts(normalize=True)
            ex = f"{vc.index[0]} ({pct(vc.iloc[0], 0)})"
        rows.append({tr("Coluna", "Column"): c, tr("Legenda", "Legend"): (legends or {}).get(c, ""), tr("Tipo", "Type"): tr(*KINDS[k]), tr("Em falta", "Missing"): pct(s.isna().mean(), 1),
                     tr("Valores únicos", "Unique values"): int(s.nunique()), tr("Resumo", "Summary"): ex})
    return pd.DataFrame(rows)


def outlier_share(s: pd.Series) -> float:
    v = pd.to_numeric(s, errors="coerce").dropna()
    if len(v) < 8:
        return 0.0
    q1, q3 = v.quantile([0.25, 0.75])
    i = q3 - q1
    return float(((v < q1 - 3 * i) | (v > q3 + 3 * i)).mean()) if i > 0 else 0.0


def quality(df: pd.DataFrame) -> dict:
    """Pontuação heurística 0-100 (produto de quatro dimensões) e lista de problemas com sugestão."""
    k = kinds(df)
    miss = float(df.isna().to_numpy().mean())
    dup = float(df.duplicated().mean())
    const = [c for c in df if k[c] == "const"]
    out = {c: outlier_share(df[c]) for c in df if k[c] == "num"}
    incons = {}
    for c in df:
        if k[c] in ("cat", "bin") and not pd.api.types.is_numeric_dtype(df[c]):
            t = df[c].dropna().astype(str)
            norm = t.str.lower().str.strip().str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
            g = pd.DataFrame({"a": t, "b": norm}).drop_duplicates().groupby("b")["a"].apply(list)
            bad = [v for v in g if len(v) > 1]
            if bad:
                incons[c] = bad
    dims = {tr("Completude", "Completeness"): 1 - miss, tr("Unicidade", "Uniqueness"): 1 - dup, tr("Informação útil", "Useful information"): 1 - len(const) / max(1, df.shape[1]),
            tr("Consistência", "Consistency"): max(0, 1 - len(incons) / max(1, df.shape[1]) - np.mean(list(out.values()) or [0]))}
    issues = []
    for c in df:
        m = df[c].isna().mean()
        if m > 0.4:
            issues.append(tr(f"**{c}** tem {pct(m, 0)} de valores em falta: considere eliminar a coluna ou criar um indicador de ausência.", f"**{c}** has {pct(m, 0)} missing values: consider dropping it or adding a missingness flag."))
        elif m > 0.05:
            issues.append(tr(f"**{c}** tem {pct(m, 0)} de valores em falta: impute (mediana/moda) e investigue se a ausência tem um motivo.", f"**{c}** has {pct(m, 0)} missing values: impute (median/mode) and check why they are missing."))
    if dup > 0:
        issues.append(tr(f"{int(df.duplicated().sum())} linhas duplicadas ({pct(dup)}): se forem repetições reais do mesmo registo, remova-as.", f"{int(df.duplicated().sum())} duplicate rows ({pct(dup)}): remove them if they repeat the same record."))
    if const:
        issues.append(tr(f"Colunas constantes, sem informação: {join(const)}.", f"Constant columns, no information: {join(const)}."))
    for c, v in out.items():
        if v > 0.01:
            issues.append(tr(f"**{c}** tem {pct(v)} de valores extremos (além de 3×IQR): confirme se são erros ou casos reais.", f"**{c}** has {pct(v)} extreme values (beyond 3×IQR): check whether they are errors or real cases."))
    for c, v in incons.items():
        issues.append(tr(f"**{c}** tem grafias diferentes para a mesma categoria: {v[0]}.", f"**{c}** has different spellings of the same category: {v[0]}."))
    return {"score": 100 * float(np.prod(list(dims.values()))), "dims": dims, "issues": issues, "missing": miss, "dup": dup}


# ------------------------------------------------------------------ preparação (operações registadas e repetíveis)
OPS = {
    "drop_cols": ("Eliminar colunas", "Drop columns"), "dedupe": ("Remover linhas duplicadas", "Remove duplicate rows"), "drop_na": ("Remover linhas com valores em falta", "Drop rows with missing values"),
    "impute": ("Preencher valores em falta", "Fill missing values"), "clip": ("Limitar valores extremos (winsorizar)", "Cap extreme values (winsorise)"), "log": ("Transformação logarítmica", "Log transform"),
    "scale": ("Normalizar / padronizar", "Normalise / standardise"), "bin": ("Discretizar em classes", "Bin into classes"), "type": ("Alterar o tipo", "Change type"), "date_parts": ("Extrair partes da data", "Extract date parts"),
    "filter": ("Filtrar linhas", "Filter rows"), "formula": ("Criar coluna com fórmula", "Create column from formula"), "unify": ("Uniformizar texto das categorias", "Unify category text"), "rare": ("Agrupar categorias raras", "Group rare categories"),
    "group": ("Agregar por grupo", "Aggregate by group"), "sample": ("Amostra aleatória", "Random sample"),
}


def apply_op(df: pd.DataFrame, op: str, p: dict) -> pd.DataFrame:
    d = df.copy()
    cs = [c for c in p.get("cols", []) if c in d]
    if op == "drop_cols":
        d = d.drop(columns=cs)
    elif op == "dedupe":
        d = d.drop_duplicates(subset=cs or None)
    elif op == "drop_na":
        d = d.dropna(subset=cs or None)
    elif op == "impute":
        for c in cs:
            if p.get("flag") and d[c].isna().any():
                d[f"{c}_em_falta"] = d[c].isna().astype(int)
            if pd.api.types.is_numeric_dtype(d[c]):
                m = p.get("method", "median")
                v = {"median": d[c].median(), "mean": d[c].mean(), "zero": 0}.get(m)
                d[c] = d[c].interpolate(limit_direction="both") if m == "interpolate" else d[c].fillna(v if v is not None else d[c].median())
            elif d[c].notna().any():
                d[c] = d[c].fillna(MISSING if p.get("method") == "zero" and not pd.api.types.is_datetime64_any_dtype(d[c]) else d[c].mode().iloc[0])
    elif op == "clip":
        q = float(p.get("q", 0.01))
        for c in cs:
            d[c] = d[c].clip(d[c].quantile(q), d[c].quantile(1 - q))
    elif op == "log":
        for c in cs:
            if (d[c].dropna() < 0).any():
                raise DataError(tr(f"{c} tem valores negativos: o logaritmo não é aplicável.", f"{c} has negative values: log is not applicable."))
            d[f"log_{c}"] = np.log1p(d[c])
    elif op == "scale":
        for c in cs:
            s = d[c].astype(float)
            d[c] = (s - s.mean()) / (s.std() or 1) if p.get("method", "z") == "z" else (s - s.min()) / ((s.max() - s.min()) or 1)
    elif op == "bin":
        k = int(p.get("k", 4))
        for c in cs:
            d[f"{c}_classe"] = qbins(d[c], k, p.get("method", "quantile") != "quantile", 2)
    elif op == "type":
        for c in cs:
            t = p.get("to", "cat")
            if t == "num":
                n = _to_number(d[c].astype(object))
                d[c] = n if n is not None else pd.to_numeric(d[c], errors="coerce")
            elif t == "date":
                d[c] = pd.to_datetime(d[c], errors="coerce", dayfirst=True, format="mixed")
            else:
                d[c] = d[c].map(lambda v: np.nan if pd.isna(v) else (str(int(v)) if isinstance(v, float) and v == int(v) else str(v))).astype(object)
    elif op == "date_parts":
        for c in cs:
            d[f"{c}_ano"], d[f"{c}_mes"], d[f"{c}_dia_semana"] = d[c].dt.year, d[c].dt.month, d[c].dt.day_of_week + 1
    elif op == "filter":
        c, o, v = p["col"], p["cmp"], p["value"]
        if c not in d:
            raise DataError(tr(f"A coluna {c} já não existe.", f"Column {c} no longer exists."))
        s = d[c]
        if o in ("in", "not in"):
            m = s.astype(str).isin([str(i) for i in (v if isinstance(v, list) else [v])])
            d = d[m if o == "in" else ~m]
        else:
            x = pd.Timestamp(v) if pd.api.types.is_datetime64_any_dtype(s) else float(v)
            d = d[{">": s > x, ">=": s >= x, "<": s < x, "<=": s <= x, "=": s == x, "≠": s != x}[o]]
    elif op == "formula":
        name = str(p["name"]).strip()
        if not name:
            raise DataError(tr("Indique o nome da nova coluna.", "Give the new column a name."))
        d[name] = safe_formula(d, p["expr"])
    elif op == "unify":
        for c in cs:
            t = d[c].dropna().astype(str).str.strip()
            key = t.str.lower().str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
            best = pd.DataFrame({"t": t, "k": key}).groupby("k")["t"].agg(lambda v: v.value_counts().index[0])
            d[c] = d[c].astype(object)
            d.loc[t.index, c] = key.map(best).astype(object)
    elif op == "rare":
        q = float(p.get("q", 0.02))
        for c in cs:
            vc = d[c].value_counts(normalize=True)
            d[c] = d[c].where(~d[c].isin(vc[vc < q].index), tr("Outros", "Other"))
    elif op == "group":
        by, vals = p["by"], [c for c in cs if c not in p["by"]]
        g = d.groupby(by, dropna=False)
        r = g.size().rename("n").reset_index()
        if vals:
            r = r.merge(g[vals].agg(p.get("method", "mean")).reset_index(), on=by)
        d = r
    elif op == "sample":
        d = d.sample(min(int(p["n"]), len(d)), random_state=42).sort_index()
    if d.empty or d.shape[1] == 0:
        raise DataError(tr("A operação deixaria a tabela vazia; não foi aplicada.", "The operation would leave an empty table; it was not applied."))
    return d.reset_index(drop=True)


def safe_formula(df: pd.DataFrame, expr: str) -> pd.Series:
    """Avalia uma fórmula aritmética sobre colunas, com uma lista fechada de operações (sem eval de Python)."""
    import ast
    env = {re.sub(r"\W", "_", str(c)): c for c in df.columns}
    for c in sorted(df.columns, key=lambda c: -len(str(c))):
        expr = expr.replace(f"[{c}]", re.sub(r"\W", "_", str(c)) if not str(c)[0].isdigit() else "_" + re.sub(r"\W", "_", str(c)))
    env.update({"_" + k: v for k, v in env.items() if k[0].isdigit()})
    fn = {"log": np.log, "log1p": np.log1p, "sqrt": np.sqrt, "abs": np.abs, "exp": np.exp, "round": np.round}
    ops = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.true_divide, ast.Pow: np.power, ast.Mod: np.mod,
           ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less, ast.LtE: np.less_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name) and n.id in env:
            s = df[env[n.id]]
            if not pd.api.types.is_numeric_dtype(s):
                raise DataError(tr(f"{env[n.id]} não é numérica.", f"{env[n.id]} is not numeric."))
            return s.astype(float)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and np.isscalar(b) and abs(b) > 20:
                raise DataError(tr("Expoente demasiado grande.", "Exponent too large."))
            return ops[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in ops:
            return ops[type(n.ops[0])](ev(n.left), ev(n.comparators[0])).astype(int)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fn and len(n.args) == 1:
            return fn[n.func.id](ev(n.args[0]))
        raise DataError(tr("Fórmula não suportada. Use + - * / ** %, comparações e log, sqrt, abs, exp, round; nomes de colunas entre [ ].",
                           "Unsupported formula. Use + - * / ** %, comparisons and log, sqrt, abs, exp, round; column names inside [ ]."))
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise DataError(tr("Erro de sintaxe na fórmula.", "Formula syntax error.")) from e
    with np.errstate(all="ignore"):
        r = ev(tree)
    return pd.Series(r, index=df.index).replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------------------ matrizes para os modelos
def make_X(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Variáveis prontas para a pipeline: datas expandidas, categorias como texto. Nada é estimado aqui (sem fugas de informação)."""
    X = pd.DataFrame(index=df.index)
    for c in features:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            X[f"{c}_ano"], X[f"{c}_mes"], X[f"{c}_dia_semana"] = s.dt.year.astype(float), s.dt.month.astype(float), s.dt.day_of_week.astype(float)
        elif pd.api.types.is_numeric_dtype(s):
            X[c] = s.astype(float)
        else:
            X[c] = s.map(lambda v: MISSING if pd.isna(v) else str(v)).astype(object)
    return X


def qbins(s: pd.Series, k: int, width=False, d: int = 1) -> pd.Series:
    """Classes legíveis a partir de uma variável numérica; os valores em falta continuam em falta."""
    b = pd.cut(s, k) if width else pd.qcut(s, k, duplicates="drop")
    return pd.Series([np.nan if pd.isna(i) else f"{num(i.left, d)} – {num(i.right, d)}" for i in b], index=s.index, name=s.name, dtype=object)


def split_types(X: pd.DataFrame):
    n = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
    return n, [c for c in X if c not in n]


def preprocessor(X: pd.DataFrame, scale=True):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    n, c = split_types(X)
    steps = []
    if n:
        steps.append(("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), *([StandardScaler()] if scale else [])), n))
    if c:
        steps.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=False, drop="if_binary"), c))
    if not steps:
        raise DataError(tr("Escolha pelo menos uma variável explicativa.", "Choose at least one feature."))
    return ColumnTransformer(steps, verbose_feature_names_out=False)


def matrix(df: pd.DataFrame, features: list[str], max_rows=None, scale=True):
    """Matriz numérica (imputada, padronizada, one-hot) para métodos não supervisionados. Devolve (M, nomes, df_amostra)."""
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=42).sort_index()
    X = make_X(df, features)
    X = X[[c for c in X if X[c].nunique(dropna=True) > 1]]
    if X.shape[1] == 0:
        raise DataError(tr("As colunas escolhidas não têm variação.", "The chosen columns have no variation."))
    p = preprocessor(X, scale)
    M = p.fit_transform(X)
    return np.asarray(M, float), list(p.get_feature_names_out()), df


def distinct(*cs):
    """Cada papel tem de ser desempenhado por uma coluna diferente."""
    cs = [c for c in cs if c]
    if len(set(cs)) < len(cs):
        raise DataError(tr("A mesma coluna foi escolhida para dois papéis diferentes. Escolha colunas distintas.", "The same column was chosen for two roles. Choose distinct columns."))


def need(df, n, what=None):
    if len(df) < n:
        raise DataError(tr(f"São precisas pelo menos {n} linhas{(' ' + what) if what else ''}; há {len(df)}.", f"At least {n} rows are needed; there are {len(df)}."))
