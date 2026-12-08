"""Persistência: PostgreSQL no Render (DATABASE_URL) ou SQLite local em desenvolvimento.

Tabelas
  conjuntos - bases de dados guardadas explicitamente pelo utilizador (CSV comprimido + legendas)
  analises  - análises guardadas (indicadores, conclusões, tabelas e gráficos), para comparar no tempo
"""
from __future__ import annotations

import gzip
import io
import os
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import JSON, Column, DateTime, Integer, LargeBinary, String, Text, create_engine, delete, select
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .i18n import tr
from .result import DataError

MAX_BYTES = 8_000_000      # por conjunto, já comprimido


class Base(DeclarativeBase):
    pass


def _now():
    return datetime.now(timezone.utc)


class Conjunto(Base):
    __tablename__ = "conjuntos"
    id = Column(Integer, primary_key=True, autoincrement=True)
    nome = Column(String(300), nullable=False)
    descricao = Column(Text, default="")
    meta = Column(JSON, nullable=False)
    linhas = Column(Integer, default=0)
    colunas = Column(Integer, default=0)
    dados = Column(LargeBinary, nullable=False)
    criado = Column(DateTime(timezone=True), default=_now)


class Analise(Base):
    __tablename__ = "analises"
    id = Column(Integer, primary_key=True, autoincrement=True)
    chave = Column(String(60), index=True)
    titulo = Column(String(400), default="")
    conjunto = Column(String(300), default="")
    nota = Column(Text, default="")
    data = Column(JSON, nullable=False)
    criado = Column(DateTime(timezone=True), default=_now)


def database_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        os.makedirs("data", exist_ok=True)
        return "sqlite:///data/dm_studio.db"
    for p in ("postgres://", "postgresql://"):
        if url.startswith(p):
            return "postgresql+psycopg2://" + url[len(p):]
    return url


_E = {"engine": None, "session": None}


def session() -> Session:
    if _E["engine"] is None:
        url = database_url()
        kw = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kw["connect_args"] = {"check_same_thread": False}
        e = create_engine(url, **kw)
        Base.metadata.create_all(e)
        _E["engine"], _E["session"] = e, sessionmaker(bind=e, expire_on_commit=False)
    return _E["session"]()


def reset_engine() -> None:
    if _E["engine"] is not None:
        _E["engine"].dispose()
    _E["engine"] = _E["session"] = None


def backend_name() -> str:
    return "PostgreSQL" if database_url().startswith("postgresql") else "SQLite (local)"


# ------------------------------------------------------------------ conjuntos
def save_dataset(df: pd.DataFrame, meta: dict) -> int:
    types = {c: ("date" if pd.api.types.is_datetime64_any_dtype(df[c]) else "num" if pd.api.types.is_numeric_dtype(df[c]) else "txt") for c in df}
    raw = gzip.compress(df.to_csv(index=False).encode("utf-8"), 6)
    if len(raw) > MAX_BYTES:
        raise DataError(tr("O conjunto é demasiado grande para guardar (máximo de 8 MB comprimidos).", "The dataset is too large to save (8 MB compressed maximum)."))
    with session() as s:
        r = Conjunto(nome=(meta.get("name") or "Dados")[:300], descricao=meta.get("desc", ""), meta={"legends": meta.get("legends", {}), "types": types, "source": meta.get("source", "")}, linhas=len(df), colunas=df.shape[1], dados=raw)
        s.add(r)
        s.commit()
        return r.id


def list_datasets() -> list[dict]:
    with session() as s:
        q = select(Conjunto.id, Conjunto.nome, Conjunto.linhas, Conjunto.colunas, Conjunto.criado).order_by(Conjunto.criado.desc())
        return [dict(id=i, nome=n, linhas=l, colunas=c, criado=d) for i, n, l, c, d in s.execute(q)]


def load_dataset(i: int):
    with session() as s:
        r = s.get(Conjunto, i)
        if r is None:
            return None
        t = r.meta.get("types", {})
        df = pd.read_csv(io.BytesIO(gzip.decompress(r.dados)), dtype={c: object for c, k in t.items() if k == "txt"}, parse_dates=[c for c, k in t.items() if k == "date"])
        for c, k in t.items():
            if k == "txt":
                df[c] = df[c].astype(object)
        return df, {"name": r.nome, "desc": r.descricao or "", "legends": r.meta.get("legends", {}), "source": r.meta.get("source", "")}


def delete_dataset(i: int) -> None:
    with session() as s:
        s.execute(delete(Conjunto).where(Conjunto.id == i))
        s.commit()


# ------------------------------------------------------------------ análises
def save_analysis(a, note: str = "") -> int:
    with session() as s:
        r = Analise(chave=a.key, titulo=a.title[:400], conjunto=(a.dataset or "")[:300], nota=note, data=a.to_dict())
        s.add(r)
        s.commit()
        return r.id


def list_analyses() -> list[dict]:
    with session() as s:
        return [dict(id=r.id, chave=r.chave, titulo=r.titulo, conjunto=r.conjunto, nota=r.nota or "", criado=r.criado, kpis=r.data.get("kpis", [])) for r in s.execute(select(Analise).order_by(Analise.criado.desc()).limit(300)).scalars()]


def load_analysis(i: int):
    from .result import Analysis
    with session() as s:
        r = s.get(Analise, i)
        return Analysis.from_dict(r.data) if r else None


def delete_analysis(i: int) -> None:
    with session() as s:
        s.execute(delete(Analise).where(Analise.id == i))
        s.commit()
