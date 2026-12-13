"""KIT corporate design for the web UI: colours of the KIT PowerPoint template, Streamlit theme flags, CSS.

The Streamlit theme can only be set by config, so ``ama-kbqa frontend`` passes ``streamlit_flags()``
on the command line (works locally and in the container, where /app/.streamlit is a cache mount).
Everything the theme cannot reach (square boxes, sidebar, tabs, tables) is in ``CSS``.
"""
from __future__ import annotations

# theme colours of the KIT template
NAVY = "#002D4C"       # text and graphic elements
GREEN = "#009682"      # KIT green: highlight boxes, key statements
DKGREEN = "#005A50"
BLUE = "#0E5280"
LIGHTBLUE = "#23A1E0"
GREY = "#A7B4BE"       # lines, footer
LIGHT = "#DCE3E8"      # lines, grey boxes
PALE = "#F2F5F7"
MINT = "#C8F5EC"       # light text on green
FONT = "Arial, Helvetica, sans-serif"

THEME = {
    "theme.base": "light",
    "theme.primaryColor": GREEN,
    "theme.backgroundColor": "#FFFFFF",
    "theme.secondaryBackgroundColor": PALE,
    "theme.textColor": NAVY,
    "theme.linkColor": GREEN,
    "theme.borderColor": LIGHT,
    "theme.baseRadius": "none",
    "theme.font": FONT,
    "theme.headingFont": FONT,
    "theme.sidebar.backgroundColor": NAVY,
    "theme.sidebar.secondaryBackgroundColor": "#0B3D61",
    "theme.sidebar.textColor": "#FFFFFF",
    "theme.sidebar.primaryColor": GREEN,
    "theme.sidebar.borderColor": "#2A5675",
    "client.toolbarMode": "minimal",          # no "Deploy" button in the header
}


def streamlit_flags(user_args: list[str]) -> list[str]:
    """``--option=value`` for every option above the user did not set on the command line."""
    given = {a.split("=", 1)[0].lstrip("-") for a in user_args if a.startswith("--")}
    return [f"--{k}={v}" for k, v in THEME.items() if k not in given]


CSS = f"""
<style>
html, body, .stApp, .stMarkdown, button, input, textarea, select {{ font-family: {FONT}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }}
h1, h2, h3, h4 {{ color: {NAVY}; font-family: {FONT}; letter-spacing: -0.01em; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* sidebar: dark highlight box */
[data-testid="stSidebar"] {{ background: {NAVY}; }}
[data-testid="stSidebar"] * {{ color: #FFFFFF; }}
[data-testid="stSidebar"] [data-baseweb="select"] > div {{ background: #FFFFFF; border-radius: 0; }}
[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: {NAVY}; }}
.kit-side-title {{ font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; color: {MINT} !important;
                   margin: 0.4rem 0 0.2rem 0; }}

/* square, flat widgets */
button, input, textarea, [data-baseweb="select"] > div, [data-testid="stExpander"] details,
[data-testid="stCode"] pre, .stCodeBlock pre {{ border-radius: 0 !important; }}
.stButton button[kind="primary"], .stFormSubmitButton button {{
    background: {GREEN}; border: none; color: #FFFFFF; font-weight: 700; padding: 0.55rem 1.6rem; }}
.stButton button[kind="primary"]:hover {{ background: {DKGREEN}; color: #FFFFFF; }}
.stButton button[kind="primary"]:disabled {{ background: {LIGHT}; color: {GREY}; }}
[data-testid="stExpander"] details {{ border: 1px solid {LIGHT}; }}
[data-testid="stExpander"] summary p {{ font-weight: 700; color: {NAVY}; }}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{ border-color: #2A5675; }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {{ color: #FFFFFF; fill: #FFFFFF; }}

/* tabs: green line like the template's table header */
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {LIGHT}; }}
.stTabs [data-baseweb="tab"] p {{ font-weight: 700; color: {GREY}; font-size: 0.95rem; }}
.stTabs [aria-selected="true"] p {{ color: {GREEN}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {GREEN}; height: 3px; }}

/* header */
.kit-over {{ color: {GREY}; font-size: 0.85rem; letter-spacing: 0.06em; text-transform: uppercase; }}
.kit-title {{ color: {NAVY}; font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 0.15rem 0 0.4rem 0; }}
.kit-key {{ color: {GREEN}; font-size: 1.3rem; font-weight: 700; line-height: 1.3; margin: 0 0 1.2rem 0; }}
.kit-h {{ color: {NAVY}; font-size: 1.15rem; font-weight: 700; margin: 1.4rem 0 0.5rem 0; }}

/* pipeline as step chips */
.kit-steps {{ display: flex; flex-wrap: wrap; align-items: stretch; gap: 0; margin: 0.2rem 0 1.4rem 0; }}
.kit-step {{ border: 1px solid {NAVY}; color: {NAVY}; background: #FFFFFF; padding: 0.45rem 0.9rem;
             font-size: 0.85rem; font-weight: 700; min-width: 5.5rem; }}
.kit-step small {{ display: block; font-weight: 400; font-size: 0.72rem; color: {GREY}; }}
.kit-step.tried {{ background: {LIGHT}; border-color: {LIGHT}; }}
.kit-step.hit {{ background: {GREEN}; border-color: {GREEN}; color: #FFFFFF; }}
.kit-step.hit small {{ color: {MINT}; }}
.kit-step.off {{ border-style: dashed; border-color: {GREY}; color: {GREY}; }}
.kit-arrow {{ align-self: center; color: {GREY}; padding: 0 0.35rem; font-size: 1.1rem; }}

/* answer: highlight box */
.kit-answer {{ background: {GREEN}; color: #FFFFFF; padding: 1.1rem 1.4rem 1.2rem 1.4rem; margin: 0.2rem 0 1rem 0; }}
.kit-answer .lbl {{ color: {MINT}; font-size: 0.85rem; margin-bottom: 0.35rem; }}
.kit-answer .val {{ font-size: 1.55rem; font-weight: 700; line-height: 1.35; word-break: break-word; }}
.kit-answer.none {{ background: {LIGHT}; color: {NAVY}; }}
.kit-answer.none .lbl {{ color: {NAVY}; }}
.kit-alert {{ background: {NAVY}; color: #FFFFFF; padding: 0.8rem 1.1rem; margin: 0.2rem 0 1rem 0; }}

/* stat cards */
.kit-stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem; margin-bottom: 1.1rem; }}
.kit-stat {{ background: {PALE}; border-top: 3px solid {NAVY}; padding: 0.7rem 1rem; }}
.kit-stat .lbl {{ font-size: 0.8rem; color: {GREY}; }}
.kit-stat .val {{ font-size: 1.6rem; font-weight: 700; color: {NAVY}; }}
.kit-reading {{ font-size: 1.05rem; color: {NAVY}; margin: 0 0 1rem 0; }}
.kit-reading b {{ color: {GREEN}; }}

/* tables in the template's style: green header, green rule, grey row lines */
table.kit {{ width: 100%; border-collapse: collapse; border: none; font-size: 0.88rem; color: {NAVY}; }}
table.kit th {{ color: {GREEN}; text-align: left; font-weight: 700; padding: 0.45rem 0.6rem;
                border: none; border-bottom: 2px solid {GREEN}; background: transparent; }}
table.kit td {{ padding: 0.45rem 0.6rem; border: none; border-bottom: 1px solid {LIGHT}; vertical-align: top; }}
table.kit tr.sel td {{ background: {GREEN}; color: #FFFFFF; }}
table.kit td.num {{ text-align: right; white-space: nowrap; }}
ol.kit {{ padding-left: 1.4rem; }}
ol.kit li::marker {{ color: {GREEN}; font-weight: 700; }}
ul.kit {{ list-style: none; padding-left: 0; }}
ul.kit li {{ padding-left: 1.1rem; position: relative; margin-bottom: 0.25rem; }}
ul.kit li::before {{ content: ""; position: absolute; left: 0; top: 0.5em; width: 0.42em; height: 0.42em;
                     background: {GREEN}; }}

/* footer like the slide footer */
.kit-footer {{ margin-top: 3rem; padding-top: 0.6rem; border-top: 1px solid {LIGHT}; color: {GREY};
               font-size: 0.78rem; }}
.kit-footer span {{ margin-right: 2.2rem; }}
</style>
"""
