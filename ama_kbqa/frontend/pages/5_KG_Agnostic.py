"""KG-agnostic pipeline: ask any profiled KG through the D0-D3 cascade and see how it answered.

Shows the answer, the level that produced it, the IR program (as an English reading and as JSON),
the compiled SPARQL, the D0 candidates and the cascade trace. The KGs are the [kg.NAME] sections of
config.toml; each needs a profile and a label index (`ama-kbqa profile` / `ama-kbqa index`).
"""
from __future__ import annotations

import argparse
import json
import time

import streamlit as st

from ama_kbqa.frontend.utils.styling import inject_css

inject_css()

EXAMPLES = {
    "kqapro": [
        "Who is the director of Antwone Fisher?",
        "How many films did Denzel Washington direct?",
        "Which is taller, the Eiffel Tower or the Statue of Liberty?",
    ],
    "sciqa": [
        'What is the scope of "Decentralised Authoring, Annotations and Notifications for a Read-Write Web with Dokieli"?',
        "Which papers use the dataset DBLP?",
        "What is the most common Knowledge representation method?",
    ],
}
MODES = {
    "Kaskade D0-D3 (mit LLM)": True,
    "Nur Regeln D0 (ohne LLM, kein Kontingent)": False,
}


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


st.title("KG-agnostische Pipeline")
st.caption("Profil -> Linking -> D0 Regeln -> D1 Reranker -> D2 LLM (select / generate) -> D3 Agent -> SPARQL")

from ama_kbqa import kgcli  # noqa: E402

kgs = sorted(kgcli._cfg().get("kg", {}))
if not kgs:
    st.error("Keine KGs konfiguriert: lege in config.toml einen Abschnitt [kg.NAME] an.")
    st.stop()

with st.sidebar:
    kg = st.selectbox("Knowledge Graph", kgs)
    mode = st.radio("Modus", list(MODES))
    show_candidates = st.checkbox("D0-Kandidaten zeigen", value=True)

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
    st.warning("Kein LLM verfügbar (Key in .env?): es laufen nur D0/D1.")

with st.expander(f"Profil von {kg}"):
    s = P.summary()
    c1, c2, c3 = st.columns(3)
    c1.metric("Klassen", s["classes"])
    c2.metric("Prädikate", sum(s["roles"].values()))
    c3.metric("Statement-Formen", s["statement_shapes"])
    st.json({k: s[k] for k in ("roles", "type_pred", "label_pred", "hierarchy", "reification", "endpoint")})

examples = EXAMPLES.get(kg, [])
if examples:
    pick = st.selectbox("Beispielfrage", ["(eigene Frage)"] + examples)
else:
    pick = "(eigene Frage)"
question = st.text_input("Frage (Englisch)", value="" if pick == "(eigene Frage)" else pick)

if st.button("Fragen", type="primary", disabled=not question.strip()):
    q = question.strip()
    t0 = time.time()
    with st.spinner("D0 erzeugt Kandidaten ..."):
        plan = cascade.d0.plan(q)
    with st.spinner("Kaskade läuft (mit LLM kann das 10-60 s dauern) ..."):
        res = cascade.ask(q)
    hit = quota_hit(res.trace)
    if hit:
        st.error("Das tägliche LLM-Kontingent ist aufgebraucht; die LLM-Stufen sind ausgefallen. "
                 "Nutze den Modus 'Nur Regeln D0' oder warte auf den Reset.")

    st.subheader("Antwort")
    if res.answer:
        st.success(", ".join(map(str, res.answer[:20])) + (" ..." if len(res.answer) > 20 else ""))
    else:
        st.info("Keine Antwort gefunden.")
    c1, c2, c3 = st.columns(3)
    # without an LLM the cascade ends in its D0 fallback; in this mode that simply is D0
    c1.metric("Stufe", "D0" if not use_llm and res.level == "D0-fallback" else res.level)
    c2.metric("Konfidenz", f"{res.confidence:.2f}")
    c3.metric("Zeit", f"{time.time() - t0:.1f} s")

    if res.program is not None:
        from ama_kbqa.compiler.verbalize import verbalize, verbalize_steps
        st.markdown(f"**Lesart:** {verbalize(res.program, P)}")
        with st.expander("IR-Programm"):
            for i, step in enumerate(verbalize_steps(res.program, P)):
                st.markdown(f"{i}. {step}")
            st.json(res.program.to_json())
    if res.sparql:
        with st.expander("SPARQL", expanded=True):
            st.code(res.sparql, language="sparql")
    elif res.level == "D3":
        st.caption("D3 (Agent) liefert die Antwort direkt aus seinen Werkzeugaufrufen, ohne ein einzelnes Programm.")

    with st.expander("Linking"):
        link = plan.linking
        st.write({"Entitäten": [f"{m.text} -> {m.name}" for m in link.entities],
                  "Klassen": [m.text for m in link.classes],
                  "Werte": [getattr(v, "text", str(v)) for v in link.values]})

    if show_candidates:
        with st.expander(f"D0-Kandidaten ({len(plan.candidates)}, D0-Konfidenz {plan.confidence:.2f})"):
            rows = []
            for c in plan.candidates[:12]:
                rows.append({"Lesart": c.text(P), "Form": c.form, "Score": round(c.final or c.score, 3),
                             "Ergebnis": (", ".join(c.answer.values[:3]) if c.answer and c.answer.ok
                                          else (c.answer.status if c.answer else "nicht ausgeführt"))})
            if rows:
                st.dataframe(rows, width="stretch", hide_index=True)
            else:
                st.caption("keine Kandidaten")

    with st.expander("Ablauf der Kaskade"):
        for t in res.trace:
            st.text(t if len(t) < 600 else t[:600] + " ...")

    with st.expander("Rohdaten (JSON)"):
        st.code(json.dumps(res.to_json(), ensure_ascii=False, indent=1), language="json")
