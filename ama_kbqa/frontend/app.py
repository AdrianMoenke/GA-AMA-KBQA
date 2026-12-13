"""Web UI (``ama-kbqa frontend``): ask any profiled KG through the D0-D3 cascade and see how it answered.

Shows the answer, the level that produced it, the IR program (as an English reading and as JSON),
the compiled SPARQL, the D0 candidates and the cascade trace. The KGs are the [kg.NAME] sections of
config.toml; each needs a profile and a label index (`ama-kbqa profile` / `ama-kbqa index`)
and may list example questions (``examples = [...]``).

Styled after the KIT PowerPoint template (``theme.py``). An official KIT logo can be shown by placing
it at ``ama_kbqa/frontend/assets/kit_logo.png`` (not shipped).
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import time
from pathlib import Path

import streamlit as st

from ama_kbqa.frontend.theme import CSS

st.set_page_config(page_title="GA-AMA-KBQA", page_icon=":material/hub:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

LOGO = Path(__file__).resolve().parent / "assets" / "kit_logo.png"
if LOGO.exists():
    st.logo(str(LOGO), size="large")

MODES = {
    "Kaskade D0-D3 (mit LLM)": True,
    "Nur Regeln D0 (ohne LLM, kein Kontingent)": False,
}
# the cascade as shown in the step chips: (key, label, what it does)
STEPS = [("D0", "D0", "Regeln"), ("D1", "D1", "Reranker"), ("D2", "D2", "LLM select / generate"),
         ("D3", "D3", "Agent")]


def esc(x) -> str:
    return html.escape(str(x))


def _ns(kg: str) -> argparse.Namespace:
    return argparse.Namespace(kg=kg, profile=None, endpoint=None, graph=None)


@st.cache_resource(show_spinner="Profil, Label-Index und Kaskade werden geladen ...")
def load_kg(kg: str, use_llm: bool):
    from ama_kbqa import kgcli
    P, ep, idx = kgcli._open(_ns(kg))
    cascade = kgcli.make_cascade(P, ep, idx, use_llm=use_llm)
    return P, cascade


def quota_hit(trace: list[str]) -> str | None:
    return next((t for t in trace if "429" in t and "quota" in t.lower()), None)


def steps_html(level: str | None, trace: list[str], cascade, use_llm: bool) -> str:
    """Profile -> Linking -> D0 .. D3 -> SPARQL; the answering level green, levels that ran grey."""
    answered = {"D0": "D0", "D0-fallback": "D0", "D1": "D1", "D2-select": "D2", "D2-generate": "D2",
                "D3": "D3"}.get(level or "")
    ran = {"D0"} if level else set()
    for t in trace:
        if t.startswith("D1"):
            ran.add("D1")
        elif t.startswith(("select", "round")):
            ran.add("D2")
        elif t.startswith("D3"):
            ran.add("D3")
    available = {"D0": True, "D1": cascade.reranker is not None and getattr(cascade.reranker, "available", False),
                 "D2": use_llm and cascade.d2 is not None, "D3": use_llm and cascade.agent is not None}
    parts = ['<div class="kit-step tried">Profil<small>offline</small></div>' if level else
             '<div class="kit-step">Profil<small>offline</small></div>',
             '<span class="kit-arrow">&rsaquo;</span>',
             f'<div class="kit-step{" tried" if level else ""}">Linking<small>Entitäten, Werte</small></div>']
    for key, label, what in STEPS:
        cls = "hit" if key == answered else ("tried" if key in ran else ("off" if not available[key] else ""))
        parts += ['<span class="kit-arrow">&rsaquo;</span>',
                  f'<div class="kit-step {cls}">{label}<small>{esc(what)}{" · aus" if cls == "off" else ""}</small></div>']
    parts += ['<span class="kit-arrow">&rsaquo;</span>',
              f'<div class="kit-step{" tried" if level and answered != "D3" else ""}">SPARQL<small>Compiler</small></div>']
    return '<div class="kit-steps">' + "".join(parts) + "</div>"


def table_html(header: list[str], rows: list[list], selected: int | None = None, num_cols=()) -> str:
    out = ['<table class="kit"><thead><tr>' + "".join(f"<th>{esc(h)}</th>" for h in header) + "</tr></thead><tbody>"]
    for i, r in enumerate(rows):
        cells = "".join(f'<td class="num">{esc(c)}</td>' if j in num_cols else f"<td>{esc(c)}</td>"
                        for j, c in enumerate(r))
        out.append(f'<tr class="sel">{cells}</tr>' if i == selected else f"<tr>{cells}</tr>")
    return "".join(out) + "</tbody></table>"


from ama_kbqa import kgcli  # noqa: E402

kgs = sorted(kgcli._cfg().get("kg", {}))
if not kgs:
    st.error("Keine KGs konfiguriert: lege in config.toml einen Abschnitt [kg.NAME] an.")
    st.stop()

with st.sidebar:
    st.markdown('<div class="kit-side-title">Knowledge Graph</div>', unsafe_allow_html=True)
    kg = st.selectbox("Knowledge Graph", kgs, label_visibility="collapsed")
    st.markdown('<div class="kit-side-title">Modus</div>', unsafe_allow_html=True)
    mode = st.radio("Modus", list(MODES), label_visibility="collapsed")
    st.markdown('<div class="kit-side-title">Anzeige</div>', unsafe_allow_html=True)
    show_candidates = st.checkbox("D0-Kandidaten zeigen", value=True)

st.markdown('<div class="kit-over">GA-AMA-KBQA · KG-agnostische Pipeline</div>'
            '<div class="kit-title">Question Answering über beliebige Knowledge Graphs</div>'
            '<div class="kit-key">Ohne Templates, Few-Shot-Beispiele oder graphspezifischen Code – '
            'das Profil des Graphen steuert alles.</div>', unsafe_allow_html=True)

use_llm = MODES[mode]
try:
    P, cascade = load_kg(kg, use_llm)
except SystemExit as e:  # kgcli reports a missing profile this way
    st.error(f"{kg}: {e}")
    st.stop()
except Exception as e:
    st.error(f"{kg} kann nicht geladen werden: {type(e).__name__}: {e}\n\n"
             f"Läuft Docker (`docker compose up -d virtuoso`) und gibt es ein Profil "
             f"(`ama-kbqa profile --kg {kg}` und `ama-kbqa index --kg {kg}`)?")
    st.stop()

if use_llm and cascade.d2 is None:
    st.markdown('<div class="kit-alert">Kein LLM verfügbar (Key in .env?): es laufen nur D0/D1.</div>',
                unsafe_allow_html=True)

with st.sidebar:
    s = P.summary()
    st.markdown('<div class="kit-side-title">Profil</div>', unsafe_allow_html=True)
    st.markdown(f"**{s['classes']:,}** Klassen  \n**{sum(s['roles'].values()):,}** Prädikate  \n"
                f"**{s['statement_shapes']:,}** Statement-Formen".replace(",", "."))
    with st.expander("Details"):
        st.json({k: s[k] for k in ("roles", "type_pred", "label_pred", "hierarchy", "reification", "endpoint")})

examples = kgcli._cfg().get("kg", {}).get(kg, {}).get("examples", [])  # optional, per KG in config.toml
with st.form("ask", border=False):
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    with c1:
        if examples:
            pick = st.selectbox("Beispielfrage", ["(eigene Frage)"] + examples)
        else:
            pick = "(eigene Frage)"
        question = st.text_input("Frage (Englisch)", value="" if pick == "(eigene Frage)" else pick,
                                 placeholder="z. B. Who is the director of Antwone Fisher?")
    with c2:
        asked = st.form_submit_button("Fragen", type="primary", width="stretch")

if not (asked and question.strip()):
    st.markdown(steps_html(None, [], cascade, use_llm), unsafe_allow_html=True)
else:
    q = question.strip()
    t0 = time.time()
    with st.spinner("D0 erzeugt Kandidaten ..."):
        plan = cascade.d0.plan(q)
    with st.spinner("Kaskade läuft (mit LLM kann das 10-60 s dauern) ..."):
        res = cascade.ask(q)
    secs = time.time() - t0
    level = "D0" if not use_llm and res.level == "D0-fallback" else res.level

    st.markdown(steps_html(res.level, res.trace, cascade, use_llm), unsafe_allow_html=True)
    if quota_hit(res.trace):
        st.markdown('<div class="kit-alert">Das tägliche LLM-Kontingent ist aufgebraucht; die LLM-Stufen sind '
                    "ausgefallen. Nutze den Modus „Nur Regeln D0“ oder warte auf den Reset.</div>",
                    unsafe_allow_html=True)

    if res.rows:                         # GroupBy: one row per group
        st.markdown('<div class="kit-answer"><div class="lbl">Antwort (Tabelle)</div></div>', unsafe_allow_html=True)
        st.markdown(table_html(["Gruppe", "Wert"], res.rows[:50], num_cols=(1,)), unsafe_allow_html=True)
    elif res.answer:
        vals = ", ".join(map(str, res.answer[:20])) + (" ..." if len(res.answer) > 20 else "")
        st.markdown(f'<div class="kit-answer"><div class="lbl">Antwort</div><div class="val">{esc(vals)}</div></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="kit-answer none"><div class="lbl">Antwort</div>'
                    '<div class="val">Keine Antwort gefunden</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="kit-stats">'
                f'<div class="kit-stat"><div class="lbl">Stufe</div><div class="val">{esc(level)}</div></div>'
                f'<div class="kit-stat"><div class="lbl">Konfidenz</div><div class="val">{res.confidence:.2f}</div></div>'
                f'<div class="kit-stat"><div class="lbl">Zeit</div><div class="val">{secs:.1f} s</div></div>'
                "</div>", unsafe_allow_html=True)

    if res.program is not None:
        from ama_kbqa.compiler.verbalize import verbalize, verbalize_steps
        st.markdown(f'<div class="kit-reading"><b>Lesart:</b> {esc(verbalize(res.program, P))}</div>',
                    unsafe_allow_html=True)

    names = ["SPARQL", "IR-Programm", "Linking"] + (["D0-Kandidaten"] if show_candidates else []) + ["Ablauf", "JSON"]
    tabs = dict(zip(names, st.tabs(names)))

    with tabs["SPARQL"]:
        if res.sparql:
            st.code(res.sparql, language="sparql")
        elif res.level == "D3":
            st.caption("D3 (Agent) liefert die Antwort direkt aus seinen Werkzeugaufrufen, ohne ein einzelnes Programm.")
        else:
            st.caption("Keine SPARQL-Abfrage.")

    with tabs["IR-Programm"]:
        if res.program is not None:
            st.markdown('<ol class="kit" start="0">' + "".join(f"<li>{esc(x)}</li>" for x in verbalize_steps(res.program, P))
                        + "</ol>", unsafe_allow_html=True)
            st.json(res.program.to_json(), expanded=False)
        else:
            st.caption("Kein IR-Programm.")

    with tabs["Linking"]:
        link = plan.linking
        rows = ([["Entität", m.text, m.name] for m in link.entities]
                + [["Klasse", m.text, ", ".join(P.name_of_class(c) for c in m.classes[:2])] for m in link.classes]
                + [["Wert", getattr(v, "text", str(v)), f"{v.cmp} {v.value} ({v.vtype})"] for v in link.values])
        if rows:
            st.markdown(table_html(["Art", "In der Frage", "Im Graphen"], rows), unsafe_allow_html=True)
        else:
            st.caption("Nichts verlinkt.")

    if show_candidates:
        with tabs["D0-Kandidaten"]:
            st.markdown(f'<div class="kit-h">{len(plan.candidates)} Kandidaten · D0-Konfidenz {plan.confidence:.2f}</div>',
                        unsafe_allow_html=True)
            chosen = res.program.dumps() if res.program is not None else None
            rows, sel = [], None
            for i, c in enumerate(plan.candidates[:12]):
                if chosen and sel is None and c.program.dumps() == chosen:
                    sel = i
                rows.append([c.text(P), c.form, f"{(c.final or c.score):.3f}",
                             c.answer.text(3) if c.answer and c.answer.ok
                             else (c.answer.status if c.answer else "nicht ausgeführt")])
            if rows:
                st.markdown(table_html(["Lesart", "Form", "Score", "Ergebnis"], rows, sel, num_cols=(2,)),
                            unsafe_allow_html=True)
                if sel is not None:
                    st.caption("Grün: der Kandidat, den die Kaskade als Antwort genommen hat.")
            else:
                st.caption("Keine Kandidaten.")

    with tabs["Ablauf"]:
        st.markdown('<ul class="kit">' + "".join(f"<li>{esc(t if len(t) < 600 else t[:600] + ' ...')}</li>"
                                                for t in res.trace) + "</ul>", unsafe_allow_html=True)

    with tabs["JSON"]:
        st.code(json.dumps(res.to_json(), ensure_ascii=False, indent=1), language="json")

st.markdown(f'<div class="kit-footer"><span>{dt.date.today():%d/%m/%y}</span>'
            f"<span>GA-AMA-KBQA – KG-agnostische Pipeline</span><span>{esc(kg)}</span></div>",
            unsafe_allow_html=True)
