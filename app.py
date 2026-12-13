"""
app.py - the Streamlit interface of the Decision Support System.

Run it with:  streamlit run app.py
Keep these files in the same folder: app.py, dss_core.py (the math) and style.css (the look).

Pages: 1 Problem Definition | 2 TOPSIS inputs (+ AHP weights) | 3 Decision Matrix inputs | 4 Results
Technique 1 = AHP weights + TOPSIS ranking      Technique 2 = Decision Matrix (weighted scoring)
"""
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import dss_core as core

MAXN = 10                                   # the most alternatives / criteria the app allows
GENERIC_CRIT = [f"Criterion {k + 1}" for k in range(MAXN)]
GENERIC_ALT = [f"Option {k + 1}" for k in range(MAXN)]

P1 = "🏢  1 · Problem Definition"
P2 = "📐  2 · TOPSIS Inputs"
P3 = "🧮  3 · Decision Matrix Inputs"
P4 = "📊  4 · Results"

W_AHP = "AHP (pairwise comparisons)"
W_MAN = "Manual weights"
DMW_MANAGER = "Manager enters the weights"
DMW_SAME = "Use the same weights as TOPSIS"
SC_MAN = "Decision maker enters scores (1-5)"
SC_MM = "Automatic: min-max scaling"
SC_RT = "Automatic: ratio (x / max)"

# newer Streamlit versions replaced use_container_width with width="stretch"
_V = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}

CHART_COLORS = ["#0F6B66", "#5A6F73"]          # keep these two in sync with --accent and --muted in style.css
ROW_HIGHLIGHT = "background-color: #E0F3F1; font-weight: 600"

# ---------------- Breadfast example (we use it to verify the numbers) ----------------
EX_ALTS = ["Bosta", "Mylerz", "Aramex Egypt"]
EX_CRIT = ["Cost", "Speed", "Coverage"]
EX_X = [[35, 8, 90], [30, 7, 75], [45, 6, 95]]
EX_TYPE = ["Cost", "Benefit", "Benefit"]
EX_JUDG = {(0, 1): (1, 2), (0, 2): (1, 3), (1, 2): (1, 2)}   # (who matters more, Saaty value): 0 = first, 1 = second, 2 = equal
EX_SCORES = [[4, 5, 4], [5, 3, 1], [1, 1, 5]]
EX_DW = [2, 3, 5]
EX_DESC = ["Egyptian logistics and last-mile delivery company.",
           "Egyptian logistics and delivery company.",
           "Egyptian branch of the international courier Aramex."]
EX_INFO = ("Breadfast",
           "Breadfast is an Egyptian online grocery and delivery company.",
           "Choose the best last-mile delivery partner for customer orders.")


# =====================================================================
# State: every widget has its own key in st.session_state
# =====================================================================
def set_state(n_alt, n_crit, alts, crits, X, types, judg, scores, dw, info, descs=None):
    """Put a whole problem into the widgets. The example and clear buttons use this."""
    s = st.session_state
    s["n_alt"], s["n_crit"] = n_alt, n_crit
    s["company"], s["about"], s["problem"] = info
    s["use_topsis"], s["use_dm"] = True, True
    for i in range(MAXN):
        s[f"alt_{i}"] = alts[i] if i < len(alts) else GENERIC_ALT[i]
        s[f"desc_{i}"] = descs[i] if descs and i < len(descs) else ""
    for j in range(MAXN):
        s[f"crit_{j}"] = crits[j] if j < len(crits) else GENERIC_CRIT[j]
        s[f"type_{j}"] = types[j] if j < len(types) else "Benefit"
        s[f"mw_{j}"] = 1.0
        s[f"dw_{j}"] = float(dw[j]) if j < len(dw) else 1.0
    for i in range(MAXN):
        for j in range(MAXN):
            has = i < len(X) and j < len(X[0])
            s[f"x_{i}_{j}"] = float(X[i][j]) if has else 1.0
            hs = i < len(scores) and j < len(scores[0])
            s[f"s_{i}_{j}"] = float(scores[i][j]) if hs else 3.0
    for i in range(MAXN):
        for j in range(i + 1, MAXN):
            direction, strength = judg.get((i, j), (2, 1))
            s[f"dir_{i}_{j}"] = direction
            s[f"val_{i}_{j}"] = strength
    s["wmode"] = W_AHP
    s["smode"] = SC_MAN
    s["dmw_mode"] = DMW_MANAGER
    s["calculated"] = False
    s["page"] = P1


def load_example():
    set_state(3, 3, EX_ALTS, EX_CRIT, EX_X, EX_TYPE, EX_JUDG, EX_SCORES, EX_DW, EX_INFO, EX_DESC)


def load_blank():
    set_state(3, 3, [], [], [[1.0] * 3] * 3, [], {}, [[3.0] * 3] * 3, [], ("", "", ""))


def run_calculation():
    """Just flips a flag when the Calculate button is pressed."""
    st.session_state["calculated"] = True


# ---------------- read the user's inputs back from the widgets ----------------
def S(key):
    return st.session_state[key]


def n_alt():
    return int(S("n_alt"))


def n_crit():
    return int(S("n_crit"))


def get_alts():
    return [S(f"alt_{i}") for i in range(n_alt())]


def get_crits():
    return [S(f"crit_{j}") for j in range(n_crit())]


def get_benefit():
    return [S(f"type_{j}") == "Benefit" for j in range(n_crit())]


def get_X():
    return np.array([[S(f"x_{i}_{j}") for j in range(n_crit())]
                     for i in range(n_alt())], dtype=float)


def get_judgments(n):
    return {(i, j): core.saaty_value(S(f"dir_{i}_{j}"), S(f"val_{i}_{j}"))
            for i in range(n) for j in range(i + 1, n)}


def names_error():
    """An error message if a name is empty or repeated, otherwise None."""
    try:
        core.validate_names(get_alts(), "alternative")
        core.validate_names(get_crits(), "criterion")
    except ValueError as exc:
        return str(exc)
    return None


def topsis_weights():
    """Gives back (weights, AHP details, pairwise matrix). Weights are None if the manual ones are all zero."""
    n = n_crit()
    if S("wmode") == W_AHP:
        A = core.build_ahp_matrix(n, get_judgments(n))
        ahp = core.ahp_weights(A)
        return ahp["weights"], ahp, A
    raw = [S(f"mw_{j}") for j in range(n)]
    if sum(raw) <= 0:
        return None, None, None
    return core.normalize_manual_weights(raw), None, None


def dm_weights():
    """Decision Matrix weights rescaled to add up to 1 (None if the user left them all at zero)."""
    if S("use_topsis") and S("dmw_mode") == DMW_SAME:
        return topsis_weights()[0]
    raw = [S(f"dw_{j}") for j in range(n_crit())]
    if sum(raw) <= 0:
        return None
    return core.normalize_manual_weights(raw)


def get_scores():
    """Gives back (scores, error message). One of the two is always None."""
    mode = S("smode")
    if mode == SC_MAN or not S("use_topsis"):
        return np.array([[S(f"s_{i}_{j}") for j in range(n_crit())]
                         for i in range(n_alt())], dtype=float), None
    method = "minmax" if mode == SC_MM else "ratio"
    try:
        return core.auto_scores(get_X(), get_benefit(), method), None
    except ValueError as exc:
        return None, str(exc)


# =====================================================================
# Design helpers (colors, blur and spacing all live in style.css)
# =====================================================================
def load_css(name="style.css"):
    """Read style.css from the same folder as this file, so it works wherever you start the app from."""
    path = Path(__file__).parent / name
    if path.exists():
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    else:
        st.warning("style.css not found next to the app file. Using the default look.")


def hero(title, subtitle):
    company = escape(st.session_state.get("company", ""))
    tag = f"{company} · " if company else ""
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{tag}{subtitle}</p></div>',
                unsafe_allow_html=True)


def section(text, sub=""):
    html = f'<div class="sec"><span class="badge">{text}</span>'
    if sub:
        html += f'<div class="sub">{sub}</div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def row_cols(n_c):
    """One row of an input grid: a label column, then one column per criterion."""
    return st.columns([1.4] + [1] * n_c)


def bar_chart(values, labels, label, color):
    """Horizontal bars with the best alternative at the top."""
    df = pd.DataFrame({"Alternative": labels, label: values})
    return (alt.Chart(df)
            .mark_bar(color=color, cornerRadiusEnd=8, size=22)
            .encode(x=alt.X(label, title=None),
                    y=alt.Y("Alternative", sort="-x", title=None),
                    tooltip=["Alternative", label])
            .properties(height=44 * len(labels) + 30)
            .configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(grid=False, domain=False, labelColor="#5A6F73"))


def ranked_table(df, precision):
    """Sort by rank, highlight the winner's row and fix the number of decimals."""
    df = df.sort_values("Rank")

    def highlight(row):
        return [ROW_HIGHLIGHT if row["Rank"] == 1 else "" for _ in row]

    return df.style.apply(highlight, axis=1).format({"Rank": "{:.0f}"}, precision=precision)


# =====================================================================
# PAGE 1 - Problem definition
# =====================================================================
def page_problem():
    hero("Problem Definition", "Describe the company, the alternatives and the criteria")

    with st.container(border=True):
        section("🏢 Company details", "Who is taking the decision and why?")
        st.text_input("Company name", key="company")
        st.text_area("About the company", key="about", height=80)
        st.text_area("Business problem / decision to take", key="problem", height=80)

    with st.container(border=True):
        section("🎯 Alternatives and criteria", "The options to compare and the factors used to judge them")
        c1, c2 = st.columns(2)
        c1.number_input("Number of alternatives", 2, MAXN, step=1, key="n_alt")
        c2.number_input("Number of criteria", 2, MAXN, step=1, key="n_crit")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Alternatives**")
            for i in range(n_alt()):
                st.text_input(f"Alternative {i + 1}", key=f"alt_{i}", label_visibility="collapsed")
        with c2:
            st.markdown("**Criteria**")
            for j in range(n_crit()):
                st.text_input(f"Criterion {j + 1}", key=f"crit_{j}", label_visibility="collapsed")
        error = names_error()
        if error:
            st.error(error)

    with st.container(border=True):
        section("📝 Alternatives description", "A short description of each option")
        for i in range(n_alt()):
            st.text_input(f"Description: {S(f'alt_{i}')}", key=f"desc_{i}")

    with st.container(border=True):
        section("🛠️ Decision methods", "Only the pages of the selected methods will appear in the menu")
        m1, m2 = st.columns(2)
        m1.checkbox("TOPSIS  (with AHP / manual weights)", key="use_topsis")
        m2.checkbox("Decision Matrix  (weighted scoring)", key="use_dm")
        if not (S("use_topsis") or S("use_dm")):
            st.warning("Select at least one method.")
        elif not (S("use_topsis") and S("use_dm")):
            st.warning("Project rule: apply two different techniques. Select both methods for the final demo.")


# =====================================================================
# PAGE 2 - TOPSIS inputs (raw data + AHP weights)
# =====================================================================
def page_topsis():
    hero("TOPSIS Inputs", "Raw data, criterion type and weights")
    alts, crits, n_c = get_alts(), get_crits(), n_crit()

    with st.container(border=True):
        section("📋 Raw data", "Real measured values. Choose Cost (lower is better) or "
                               "Benefit (higher is better) for each criterion.")
        cols = row_cols(n_c)
        cols[0].markdown("**Criterion**")
        for j in range(n_c):
            cols[j + 1].markdown(f"**{crits[j]}**")
        cols = row_cols(n_c)
        cols[0].markdown("Type")
        for j in range(n_c):
            cols[j + 1].selectbox(f"Type {j + 1}", ["Cost", "Benefit"], key=f"type_{j}",
                                  label_visibility="collapsed")
        for i in range(n_alt()):
            cols = row_cols(n_c)
            cols[0].markdown(f"**{alts[i]}**")
            for j in range(n_c):
                cols[j + 1].number_input(f"x {i} {j}", key=f"x_{i}_{j}", format="%g",
                                         label_visibility="collapsed")

    with st.container(border=True):
        section("⚖️ Criteria weights", "Where do the weights come from?")
        mode = st.radio("Weights source", [W_AHP, W_MAN], key="wmode",
                        horizontal=True, label_visibility="collapsed")
        if mode == W_AHP:
            weights = ahp_inputs_and_steps(crits)
        else:
            st.write("Enter any positive numbers (e.g. 5, 4, 3 or 40, 30, 30). They are rescaled to sum to 1.")
            cols = st.columns(n_c)
            for j in range(n_c):
                cols[j].number_input(crits[j], min_value=0.0, key=f"mw_{j}")
            weights = topsis_weights()[0]
            if weights is None:
                st.error("At least one weight must be greater than zero.")
                return
        st.markdown("**Final weights used by TOPSIS**")
        st.dataframe(pd.DataFrame([weights], index=["Weight"], columns=crits).round(4))


def ahp_inputs_and_steps(crits):
    """Draw the pairwise comparison widgets and the AHP steps, then return the weights."""
    n_c = len(crits)
    st.write("For each pair, say which criterion is more important and by how much "
             "(Saaty scale: 1 = equal, 3 = moderate, 5 = strong, 7 = very strong, 9 = extreme).")
    for i in range(n_c):
        for j in range(i + 1, n_c):
            a, b = st.columns(2)
            d = a.selectbox(f"{crits[i]} vs {crits[j]}: more important?", [0, 1, 2],
                            format_func=lambda k, i=i, j=j: [crits[i], crits[j], "Equal"][k],
                            key=f"dir_{i}_{j}")
            b.slider("How much? (1-9)", 1, 9, key=f"val_{i}_{j}", disabled=(d == 2))

    weights, ahp, A = topsis_weights()
    st.markdown("**Pairwise comparison matrix**")
    st.dataframe(pd.DataFrame(A, index=crits, columns=crits).round(4))
    st.markdown("**Normalized matrix** (cell / column sum). Last column = row average = weight")
    nm = pd.DataFrame(ahp["normalized"], index=crits, columns=crits)
    nm["Weight"] = weights
    st.dataframe(nm.round(4))
    m1, m2, m3 = st.columns(3)
    m1.metric("λ max", f"{ahp['lambda_max']:.4f}")
    m2.metric("CI", f"{ahp['CI']:.4f}")
    m3.metric("CR", f"{ahp['CR']:.4f}")
    if ahp["consistent"]:
        st.success("CR < 0.10: the judgments are consistent. The weights can be used.")
    else:
        st.error("CR >= 0.10: the judgments contradict each other. Revise the most conflicting comparison.")
    return weights


# =====================================================================
# PAGE 3 - Decision Matrix inputs (weights + scores)
# =====================================================================
def page_dm():
    hero("Decision Matrix Inputs", "Criteria weights and scores from 1 (worst) to 5 (best)")
    alts, crits, n_c = get_alts(), get_crits(), n_crit()

    with st.container(border=True):
        section("⚖️ Criteria weights", "How important is each criterion?")
        opts = [DMW_MANAGER] + ([DMW_SAME] if S("use_topsis") else [])
        if S("dmw_mode") not in opts:
            st.session_state["dmw_mode"] = DMW_MANAGER
        dmode = st.radio("Weights source", opts, key="dmw_mode", horizontal=True,
                         label_visibility="collapsed")
        if dmode == DMW_MANAGER:
            st.write("Type the importance of each criterion (e.g. 5, 4, 3 or 40, 30, 30). "
                     "They are rescaled to sum to 1.")
            cols = st.columns(n_c)
            for j in range(n_c):
                cols[j].number_input(crits[j], min_value=0.0, step=0.1, format="%g", key=f"dw_{j}")
        w_dm = dm_weights()
        if w_dm is None:
            st.error("At least one weight must be greater than zero.")
            return
        st.markdown("**Final weights used by the Decision Matrix**")
        st.dataframe(pd.DataFrame([w_dm], index=["Weight"], columns=crits).round(4))

    with st.container(border=True):
        section("🔢 Scores", "5 = best, 1 = worst. For a Cost criterion a cheaper option gets a higher score.")
        opts = [SC_MAN] + ([SC_MM, SC_RT] if S("use_topsis") else [])
        if S("smode") not in opts:
            st.session_state["smode"] = SC_MAN
        smode = st.radio("Scores source", opts, key="smode", label_visibility="collapsed")
        if not S("use_topsis"):
            st.caption("Automatic scoring needs the raw data of the TOPSIS page, so it is available "
                       "only when TOPSIS is selected.")
        if smode == SC_MAN:
            if S("use_topsis"):
                with st.expander("Show raw data (reference)"):
                    st.dataframe(pd.DataFrame(get_X(), index=alts, columns=crits))
            cols = row_cols(n_c)
            cols[0].markdown("**Alternative**")
            for j in range(n_c):
                cols[j + 1].markdown(f"**{crits[j]}**")
            for i in range(n_alt()):
                cols = row_cols(n_c)
                cols[0].markdown(f"**{alts[i]}**")
                for j in range(n_c):
                    cols[j + 1].number_input(f"{alts[i]} - {crits[j]}", 1.0, 5.0, step=1.0,
                                             key=f"s_{i}_{j}", label_visibility="collapsed")
        else:
            scores, err = get_scores()
            if err:
                st.error(err)
                return
            st.markdown("**Automatic scores**")
            st.dataframe(pd.DataFrame(scores, index=alts, columns=crits).round(2))


# =====================================================================
# PAGE 4 - Results
# =====================================================================
def calculate():
    """Run the methods the user selected. Raises ValueError if something in the input is invalid."""
    r = {"X": None, "weights": None, "ahp": None, "t": None,
         "w_dm": None, "scores": None, "d": None}
    if S("use_topsis"):
        weights, ahp, _ = topsis_weights()
        if weights is None:
            raise ValueError("TOPSIS weights are invalid (all zero).")
        X = get_X()
        r.update(X=X, weights=weights, ahp=ahp, t=core.topsis(X, weights, get_benefit()))
    if S("use_dm"):
        w_dm = dm_weights()
        scores, err = get_scores()
        if w_dm is None or err:
            raise ValueError(err or "Decision Matrix weights are invalid (all zero).")
        r.update(w_dm=w_dm, scores=scores, d=core.decision_matrix(scores, w_dm))
    return r


def first_ranked(rank):
    """Indexes of whoever is ranked first (more than one if there is a tie)."""
    return [i for i, v in enumerate(rank) if v == 1]


def show_problem_summary(alts):
    with st.expander("Problem summary"):
        st.markdown(f"**Company:** {S('company') or '-'}")
        st.markdown(f"**About:** {S('about') or '-'}")
        st.markdown(f"**Decision to take:** {S('problem') or '-'}")
        st.dataframe(pd.DataFrame({"Alternative": alts,
                                   "Description": [S(f"desc_{i}") for i in range(n_alt())]}),
                     hide_index=True, **STRETCH)


def show_topsis(r, alts, crits):
    t = r["t"]
    with st.container(border=True):
        section("📐 Method: TOPSIS", "Closeness to the ideal solution (higher C is better)")
        with st.expander("Show the TOPSIS steps"):
            dividers = ", ".join(f"{c} = {v:.4f}" for c, v in zip(crits, t["divider"]))
            st.markdown(f"Step 2, normalized matrix. Dividers: {dividers}")
            st.dataframe(pd.DataFrame(t["normalized"], index=alts, columns=crits).round(4))
            st.markdown("Step 3, weighted matrix")
            st.dataframe(pd.DataFrame(t["weighted"], index=alts, columns=crits).round(4))
            st.markdown("Step 4, ideal (A+) and anti-ideal (A-)")
            st.dataframe(pd.DataFrame([t["ideal"], t["anti_ideal"]], index=["A+", "A-"],
                                      columns=crits).round(4))
        table = pd.DataFrame({"S+": t["s_plus"], "S-": t["s_minus"], "C": t["C"], "Rank": t["rank"]},
                             index=alts)
        st.dataframe(ranked_table(table, 4), **STRETCH)


def show_decision_matrix(r, alts, crits):
    d = r["d"]
    with st.container(border=True):
        section("🧮 Method: Decision Matrix", "Weighted total of the scores (higher is better)")
        if r["t"] is not None and not np.allclose(r["weights"], r["w_dm"], atol=5e-4):
            st.caption("Note: the Decision Matrix uses different weights from TOPSIS.")
        table = pd.DataFrame(d["products"], index=alts, columns=crits)
        table["Total"] = d["totals"]
        table["Rank"] = d["rank"]
        st.dataframe(ranked_table(table, 3), **STRETCH)


def show_recommendation(r, alts, winners):
    """Comparison table, charts and the recommendation banner. Returns True when both methods agree."""
    t, d = r["t"], r["d"]
    with st.container(border=True):
        section("🏆 Comparison and recommendation")
        comp = pd.DataFrame(index=alts)
        charts = []
        if t is not None:
            comp["TOPSIS (C)"], comp["TOPSIS rank"] = t["C"], t["rank"]
            charts.append(("TOPSIS C", t["C"]))
        if d is not None:
            comp["Decision Matrix total"], comp["Decision Matrix rank"] = d["totals"], d["rank"]
            charts.append(("Decision Matrix total", d["totals"]))
        rank_cols = [c for c in comp.columns if c.endswith("rank")]
        st.dataframe(comp.sort_values(comp.columns[1])
                     .style.format({c: "{:.0f}" for c in rank_cols}, precision=4), **STRETCH)
        for k, (col, (name, values)) in enumerate(zip(st.columns(len(charts)), charts)):
            col.markdown(f"**{name}**")
            col.altair_chart(bar_chart(values, alts, name, CHART_COLORS[k % 2]), **STRETCH)

        first = next(iter(winners.values()))
        agree = all(w == first for w in winners.values())
        if agree:
            name = " / ".join(alts[i] for i in first)
            note = "Both methods rank it first." if len(winners) == 2 else "It is ranked first."
            if len(first) > 1:
                note = "These alternatives are tied for first place."
        else:
            # if the methods disagree we go with TOPSIS, because it works on the raw data
            name = alts[winners["TOPSIS"][0]]
            note = ("The methods disagree. The final choice follows TOPSIS because it works on the raw "
                    f"data. Decision Matrix prefers {escape(alts[winners['Decision Matrix'][0]])}.")
        st.markdown(f'<div class="reco"><p class="reco-label">Recommendation</p>'
                    f'<p class="reco-name">{escape(name)}</p><p class="reco-note">{note}</p></div>',
                    unsafe_allow_html=True)
        if not agree:
            picks = escape(alts[winners["TOPSIS"][0]]), escape(alts[winners["Decision Matrix"][0]])
            st.markdown(f'<div class="warn">⚠️ The methods disagree: TOPSIS picks <b>{picks[0]}</b>, '
                        f'Decision Matrix picks <b>{picks[1]}</b>. The weights or the scores may '
                        f'differ from the raw data.</div>', unsafe_allow_html=True)
        if r["ahp"] is not None and not r["ahp"]["consistent"]:
            st.warning("Note: the AHP judgments are not consistent (CR >= 0.10).")
    return agree


def show_explanation(r, alts, crits, winners, agree):
    t, d = r["t"], r["d"]
    final = winners["TOPSIS"][0] if t is not None else winners["Decision Matrix"][0]
    with st.container(border=True):
        section("📝 Explanation of the recommended decision", "Why this alternative is recommended")
        st.markdown(f"**Recommended alternative: {alts[final]}**")
        desc = S(f"desc_{final}").strip()
        if desc:
            st.caption(desc)
        if t is not None:
            lines = core.explain_topsis(t, winners["TOPSIS"][0], alts, crits,
                                        r["weights"], r["X"], get_benefit())
            st.markdown("**TOPSIS**")
            st.markdown("\n".join("- " + line for line in lines))
        if d is not None:
            lines = core.explain_dm(d, winners["Decision Matrix"][0], r["scores"], alts, crits, r["w_dm"])
            st.markdown("**Decision Matrix**")
            st.markdown("\n".join("- " + line for line in lines))
        if not agree:
            reasons = []
            if not np.allclose(r["weights"], r["w_dm"], atol=5e-4):
                reasons.append("The two methods use different criteria weights.")
            if S("smode") == SC_MAN:
                reasons.append("The Decision Matrix scores are entered manually, so they may not match "
                               "the raw data used by TOPSIS.")
            reasons.append("The final recommendation follows TOPSIS because it works directly on the "
                           "measured data.")
            st.markdown("**Why the methods disagree**")
            st.markdown("\n".join("- " + reason for reason in reasons))


def page_results():
    hero("Results", "Ranking, comparison and recommendation")
    alts, crits = get_alts(), get_crits()
    if not (S("use_topsis") or S("use_dm")):
        st.warning("Select at least one method in the Problem Definition page.")
        return
    error = names_error()
    if error:
        st.error(error)
        return

    st.button("🧮 Calculate results", on_click=run_calculation)
    if not S("calculated"):
        st.info("Fill in the inputs, then press Calculate. After the first calculation the results "
                "update automatically when you change an input.")
        return
    try:
        r = calculate()
    except ValueError as exc:
        st.error(str(exc))
        return

    show_problem_summary(alts)
    if r["t"] is not None:
        show_topsis(r, alts, crits)
    if r["d"] is not None:
        show_decision_matrix(r, alts, crits)

    winners = {}
    if r["t"] is not None:
        winners["TOPSIS"] = first_ranked(r["t"]["rank"])
    if r["d"] is not None:
        winners["Decision Matrix"] = first_ranked(r["d"]["rank"])
    agree = show_recommendation(r, alts, winners)
    show_explanation(r, alts, crits, winners, agree)


# =====================================================================
# Page router
# =====================================================================
PAGES = {P1: page_problem, P2: page_topsis, P3: page_dm, P4: page_results}


def render_sidebar():
    """Sidebar menu. Only the pages of the selected methods show up. Returns the page the user picked."""
    pages = [P1] + ([P2] if S("use_topsis") else []) + ([P3] if S("use_dm") else []) + [P4]
    if S("page") not in pages:
        st.session_state["page"] = P1
    with st.sidebar:
        st.markdown("## 🧭 DSS Navigator")
        st.caption("Choose a page")
        page = st.radio("Pages", pages, key="page", label_visibility="collapsed")
        st.divider()
        st.caption("Quick actions")
        st.button("📦 Load Breadfast example", on_click=load_example)
        st.button("🧹 Clear (blank problem)", on_click=load_blank)
    return page


def main():
    st.set_page_config(page_title="Decision Support System", page_icon="🧭", layout="wide")
    load_css()
    if "n_alt" not in st.session_state:
        load_example()
    # Streamlit forgets widgets that are not drawn on the current page, so we re-save every value on each run
    for key in list(st.session_state.keys()):
        st.session_state[key] = st.session_state[key]
    PAGES[render_sidebar()]()


main()