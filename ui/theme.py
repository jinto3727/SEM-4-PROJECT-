"""Knowly AI visual identity.

A single dark navy/blue design system plus tiny HTML helpers. Markup is
collapsed to one line before rendering, because Markdown treats indented
multi-line HTML as a code block. Everything sourced from users or documents is
HTML-escaped first.
"""

from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --k-bg: #070F1E;
  --k-surface: #0E1E36;
  --k-surface-2: #12253F;
  --k-border: rgba(122, 170, 255, 0.14);
  --k-text: #E7EFFB;
  --k-muted: #93A7C4;
  --k-accent: #4F9CF9;
  --k-accent-2: #7BD3FF;
  --k-success: #34D399;
  --k-warn: #FBBF24;
  --k-danger: #F97474;
}

html, body, .stApp, [class*="css"] {
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

.stApp {
  background:
    radial-gradient(1100px 520px at 8% -10%, rgba(79, 156, 249, 0.20), transparent 62%),
    radial-gradient(900px 520px at 96% 0%, rgba(123, 211, 255, 0.10), transparent 58%),
    linear-gradient(180deg, #081426 0%, #070F1E 100%);
  color: var(--k-text);
}

#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.1rem; padding-bottom: 3.5rem; max-width: 1180px; }

/* ---------------- sidebar ---------------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0A1729 0%, #070F1E 100%);
  border-right: 1px solid var(--k-border);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0.6rem; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #DCE9FF; }

[data-testid="stSidebar"] [role="radiogroup"] {
  display: flex; flex-direction: column; gap: 6px;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
  width: 100%;
  padding: 9px 12px;
  border-radius: 10px;
  border: 1px solid transparent;
  background: rgba(255, 255, 255, 0.02);
  transition: background 0.15s ease, border-color 0.15s ease;
  cursor: pointer;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: rgba(79, 156, 249, 0.10);
  border-color: var(--k-border);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(79, 156, 249, 0.26), rgba(79, 156, 249, 0.05));
  border-color: rgba(79, 156, 249, 0.45);
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 0.92rem; font-weight: 500; }

/* ---------------- brand ---------------- */
.k-brand { display: flex; align-items: center; gap: 12px; padding: 4px 2px 18px; }
.k-brand-mark {
  width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
  background: linear-gradient(135deg, #4F9CF9, #7BD3FF);
  color: #04101F; font-weight: 700; font-size: 1.05rem;
  box-shadow: 0 8px 22px rgba(79, 156, 249, 0.35);
}
.k-brand-name { font-size: 1.12rem; font-weight: 700; letter-spacing: 0.02em; color: #F2F7FF; }
.k-brand-sub { font-size: 0.7rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--k-muted); }

/* ---------------- hero ---------------- */
.k-hero {
  border: 1px solid var(--k-border);
  border-radius: 18px;
  padding: 26px 28px;
  background:
    radial-gradient(600px 200px at 0% 0%, rgba(79, 156, 249, 0.16), transparent 70%),
    linear-gradient(160deg, rgba(18, 37, 63, 0.92), rgba(10, 23, 41, 0.92));
  margin-bottom: 18px;
}
.k-eyebrow {
  font-size: 0.68rem; letter-spacing: 0.2em; text-transform: uppercase;
  color: var(--k-accent-2); font-weight: 600; margin-bottom: 8px;
}
.k-hero-title { font-size: 1.75rem; font-weight: 700; color: #F4F9FF; margin: 0 0 6px; line-height: 1.2; }
.k-hero-sub { color: var(--k-muted); font-size: 0.94rem; margin: 0; max-width: 70ch; line-height: 1.55; }
.k-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.k-chip {
  font-size: 0.72rem; font-weight: 500; color: #BBD6FF;
  background: rgba(79, 156, 249, 0.10);
  border: 1px solid rgba(79, 156, 249, 0.24);
  border-radius: 999px; padding: 4px 10px;
}

/* ---------------- metrics ---------------- */
.k-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 18px; }
.k-metric {
  border: 1px solid var(--k-border); border-radius: 14px; padding: 14px 16px;
  background: linear-gradient(160deg, rgba(18, 37, 63, 0.85), rgba(10, 23, 41, 0.85));
}
.k-metric-value { font-size: 1.5rem; font-weight: 700; color: #F4F9FF; line-height: 1.1; }
.k-metric-label { font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--k-muted); margin-top: 6px; }
.k-metric-hint { font-size: 0.72rem; color: #6F86A6; margin-top: 4px; }

/* ---------------- sidebar stats ---------------- */
.k-sbcard {
  border: 1px solid var(--k-border); border-radius: 12px;
  background: rgba(255, 255, 255, 0.02); padding: 8px 12px; margin-bottom: 10px;
}
.k-sbrow {
  display: flex; justify-content: space-between; gap: 8px;
  font-size: 0.8rem; color: var(--k-muted); padding: 3px 0;
}
.k-sbrow b { color: #E7EFFB; font-weight: 600; }

/* ---------------- sources ---------------- */
.k-source {
  border: 1px solid var(--k-border);
  border-left: 3px solid var(--k-accent);
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.02);
  padding: 11px 14px;
  margin-bottom: 10px;
}
.k-source-head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 6px; }
.k-label {
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.06em;
  color: #04101F; background: var(--k-accent-2);
  border-radius: 6px; padding: 2px 7px;
}
.k-doc { font-size: 0.82rem; font-weight: 600; color: #DCE9FF; }
.k-page { font-size: 0.72rem; color: var(--k-muted); }
.k-sim { font-size: 0.68rem; color: #7BD3FF; margin-left: auto; }
.k-excerpt { margin: 0; font-size: 0.83rem; line-height: 1.55; color: #B7C9E2; }

/* ---------------- empty state ---------------- */
.k-empty {
  border: 1px dashed rgba(122, 170, 255, 0.28);
  border-radius: 16px;
  padding: 34px 26px;
  text-align: center;
  background: rgba(79, 156, 249, 0.04);
  margin: 8px 0 16px;
}
.k-empty-icon { font-size: 1.8rem; }
.k-empty-title { font-size: 1rem; font-weight: 600; color: #E7EFFB; margin: 8px 0 4px; }
.k-empty-text { font-size: 0.86rem; color: var(--k-muted); margin: 0 auto; max-width: 48ch; line-height: 1.55; }

/* ---------------- streamlit widgets ---------------- */
.stButton > button {
  border-radius: 10px;
  border: 1px solid var(--k-border);
  background: rgba(255, 255, 255, 0.03);
  color: var(--k-text);
  font-weight: 600;
  padding: 0.48rem 1rem;
  transition: all 0.15s ease;
}
.stButton > button:hover { border-color: rgba(79, 156, 249, 0.55); background: rgba(79, 156, 249, 0.12); color: #FFFFFF; }
.stButton > button[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #4F9CF9, #2F7BE0);
  border: none;
  color: #04101F;
  box-shadow: 0 8px 22px rgba(79, 156, 249, 0.26);
}
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover { filter: brightness(1.06); color: #04101F; }

[data-testid="stFileUploaderDropzone"] {
  background: rgba(79, 156, 249, 0.05);
  border: 1px dashed rgba(79, 156, 249, 0.45);
  border-radius: 14px;
  padding: 18px;
}
[data-testid="stFileUploaderDropzone"] small { color: var(--k-muted); }

[data-testid="stChatMessage"] {
  background: rgba(255, 255, 255, 0.02);
  border: 1px solid var(--k-border);
  border-radius: 16px;
  padding: 14px 16px;
  margin-bottom: 10px;
}
[data-testid="stChatMessage"] p { line-height: 1.6; }
[data-testid="stChatInput"] {
  border: 1px solid var(--k-border);
  border-radius: 14px;
  background: rgba(10, 23, 41, 0.9);
}
[data-testid="stChatInput"] textarea { color: var(--k-text); }

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] {
  background: var(--k-surface-2) !important;
  border-color: var(--k-border) !important;
  color: var(--k-text) !important;
  border-radius: 10px !important;
}
div[data-baseweb="popover"] li { background: #0E1E36 !important; }

[data-testid="stExpander"] {
  border: 1px solid var(--k-border);
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.02);
}
[data-testid="stExpander"] summary { font-size: 0.85rem; color: #C7D8EF; }

[data-testid="stDataFrame"] { border: 1px solid var(--k-border); border-radius: 12px; overflow: hidden; }

div[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: var(--k-border); }

/* ---------------- responsive ---------------- */
@media (max-width: 1100px) {
  .k-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 760px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .k-hero { padding: 20px 18px; }
  .k-hero-title { font-size: 1.4rem; }
  .k-metrics { grid-template-columns: 1fr; }
  .k-brand { padding-bottom: 12px; }
}
</style>
"""


def inject_theme() -> None:
    """Attach the design system to the current page."""
    st.markdown(CSS, unsafe_allow_html=True)


def esc(value: object) -> str:
    """Escape any value for safe insertion into HTML."""
    return html.escape(str(value), quote=True)


def _markup(source: str) -> str:
    """Collapse HTML to a single line so Markdown will not treat it as code."""
    return "".join(line.strip() for line in source.splitlines() if line.strip())


def _render(source: str) -> None:
    st.markdown(_markup(source), unsafe_allow_html=True)


def brand() -> None:
    _render(
        """
        <div class="k-brand">
          <div class="k-brand-mark">K</div>
          <div>
            <div class="k-brand-name">Knowly AI</div>
            <div class="k-brand-sub">Knowledge Assistant</div>
          </div>
        </div>
        """
    )


def hero(title: str, subtitle: str, chips: list[str] | None = None,
         eyebrow: str = "KNOWLY AI") -> None:
    chip_html = "".join(f'<span class="k-chip">{esc(chip)}</span>' for chip in chips or [])
    chips_block = f'<div class="k-chips">{chip_html}</div>' if chip_html else ""
    _render(
        f'<div class="k-hero">'
        f'<div class="k-eyebrow">{esc(eyebrow)}</div>'
        f'<div class="k-hero-title">{esc(title)}</div>'
        f'<p class="k-hero-sub">{esc(subtitle)}</p>'
        f'{chips_block}'
        f"</div>"
    )


def metrics(items: list[tuple[str, str, str]]) -> None:
    """Render a responsive row of metric cards: (label, value, hint)."""
    cards = "".join(
        f'<div class="k-metric">'
        f'<div class="k-metric-value">{esc(value)}</div>'
        f'<div class="k-metric-label">{esc(label)}</div>'
        f'<div class="k-metric-hint">{esc(hint)}</div>'
        f"</div>"
        for label, value, hint in items
    )
    _render(f'<div class="k-metrics">{cards}</div>')


def sidebar_stats(items: list[tuple[str, str]]) -> None:
    """Compact label/value rows sized for the narrow sidebar."""
    rows = "".join(
        f'<div class="k-sbrow"><span>{esc(label)}</span><b>{esc(value)}</b></div>'
        for label, value in items
    )
    _render(f'<div class="k-sbcard">{rows}</div>')


def empty_state(title: str, message: str, icon: str = "📄") -> None:
    _render(
        f'<div class="k-empty">'
        f'<div class="k-empty-icon">{esc(icon)}</div>'
        f'<div class="k-empty-title">{esc(title)}</div>'
        f'<p class="k-empty-text">{esc(message)}</p>'
        f"</div>"
    )


def source_card(
    label: str,
    doc_name: str,
    page_number: int,
    excerpt: str,
    similarity: float | None = None,
) -> None:
    """One retrieved passage, showing document name and original page."""
    similarity_html = ""
    if similarity is not None and similarity < 0.999:
        similarity_html = f'<span class="k-sim">{similarity * 100:.0f}% match</span>'
    _render(
        f'<div class="k-source">'
        f'<div class="k-source-head">'
        f'<span class="k-label">{esc(label)}</span>'
        f'<span class="k-doc">{esc(doc_name)}</span>'
        f'<span class="k-page">Page {int(page_number)}</span>'
        f"{similarity_html}"
        f"</div>"
        f'<p class="k-excerpt">{esc(" ".join(excerpt.split()))}</p>'
        f"</div>"
    )


def status_pill(configured: bool) -> None:
    if configured:
        _render(
            '<span class="k-chip" style="color:#8AF0CB;border-color:rgba(52,211,153,0.35);'
            'background:rgba(52,211,153,0.10)">● Gemini connected</span>'
        )
    else:
        _render(
            '<span class="k-chip" style="color:#FFC9C9;border-color:rgba(249,116,116,0.35);'
            'background:rgba(249,116,116,0.10)">● API key missing</span>'
        )


def render_sources(sources: list[dict], title: str = "Sources") -> None:
    """Expander listing every passage an answer was grounded in."""
    if not sources:
        return
    with st.expander(f"{title} ({len(sources)})", expanded=False):
        for source in sources:
            source_card(
                label=source.get("label", "S?"),
                doc_name=source.get("doc_name", "Unknown document"),
                page_number=int(source.get("page_number", 0) or 0),
                excerpt=source.get("excerpt", ""),
                similarity=source.get("similarity"),
            )
