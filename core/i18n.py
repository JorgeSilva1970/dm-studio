"""Suporte bilingue (Português / English). Uso: tr("Dados", "Data")."""
from __future__ import annotations

try:
    import streamlit as st
except Exception:  # pragma: no cover - permite usar os motores sem Streamlit
    st = None

_FALLBACK = {"lang": "pt"}


def _runtime() -> bool:
    if st is None:
        return False
    try:
        from streamlit import runtime
        return runtime.exists()
    except Exception:
        return False


def get_lang() -> str:
    return st.session_state.get("lang", "pt") if _runtime() else _FALLBACK["lang"]


def set_lang(lang: str) -> None:
    _FALLBACK["lang"] = lang
    if _runtime():
        st.session_state["lang"] = lang


def tr(pt: str, en: str) -> str:
    return pt if get_lang() == "pt" else en
