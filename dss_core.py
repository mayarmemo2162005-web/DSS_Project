"""
dss_core.py - the math behind the DSS. There is no Streamlit code in here, so you can test it on its own.

Technique 1: AHP weights + TOPSIS ranking
    build_ahp_matrix, ahp_weights, topsis
Technique 2: Decision Matrix (weighted scoring)
    decision_matrix, auto_scores
Small helpers
    normalize_manual_weights, saaty_value, rank_descending, validate_names
Explaining the final decision in plain words
    strong_weak, explain_topsis, explain_dm

When the input is wrong, the functions raise a ValueError with a readable message,
and the app simply shows that message to the user.
To check the numbers:  python test_dss_core.py
"""
import numpy as np

# Saaty's Random Index table. We need it to turn CI into the consistency ratio (CR).
RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
      6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
CR_LIMIT = 0.10      # the usual rule: CR below 0.10 means the judgments are consistent enough


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def rank_descending(values):
    """Rank 1 goes to the highest value. Equal values share the same rank (a tie)."""
    v = np.round(np.asarray(values, dtype=float), 10)
    return np.array([int((v > x).sum()) + 1 for x in v])


def validate_names(names, kind):
    """Make sure no name is empty or repeated. 'kind' is only used to word the error message."""
    cleaned = [n.strip() for n in names]
    if any(not n for n in cleaned):
        raise ValueError(f"Every {kind} needs a name.")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"The {kind} names must be different from each other.")


def normalize_manual_weights(w):
    """Turn whatever the user typed (5, 4, 3 or 40, 30, 30...) into weights that add up to 1."""
    w = np.asarray(w, dtype=float)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights cannot be negative and at least one must be greater than zero.")
    return w / w.sum()


def saaty_value(direction, strength):
    """
    Turn one answer from the decision maker into a Saaty number for the pair (i, j).
    direction: 0 = criterion i wins, 1 = criterion j wins, 2 = they are equal
    strength : how much more important, from 1 to 9 (ignored when they are equal)
    """
    if direction == 2:
        return 1.0
    return float(strength) if direction == 0 else 1.0 / strength


# ----------------------------------------------------------------------
# 1) AHP
# ----------------------------------------------------------------------
def build_ahp_matrix(n, judgments):
    """
    Build the pairwise comparison matrix from the answers above the diagonal.
    judgments: {(i, j): value} with i < j, on Saaty's 1-9 scale
        value > 1  -> criterion i matters MORE than j
        value < 1  -> criterion j matters more (1/3, 1/2, ...)
    Below the diagonal we just put the reciprocals, and the diagonal is always 1.
    """
    A = np.ones((n, n))
    for (i, j), v in judgments.items():
        if v <= 0:
            raise ValueError("AHP judgments must be positive numbers.")
        A[i, j] = v
        A[j, i] = 1.0 / v
    return A


def ahp_weights(A):
    """
    Get the criteria weights out of the comparison matrix and check that they make sense.
    Returns a dict with: weights, col_sums, normalized, lambda_max, CI, CR, consistent
    How: divide every cell by its column sum, then average each row.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    col_sums = A.sum(axis=0)
    normalized = A / col_sums
    w = normalized.mean(axis=1)

    # now check that the judgments don't contradict each other
    lambda_max = float(np.mean((A @ w) / w))
    CI = (lambda_max - n) / (n - 1) if n > 2 else 0.0
    CR = CI / RI[n] if RI.get(n, 0) > 0 else 0.0
    return {
        "weights": w,
        "col_sums": col_sums,
        "normalized": normalized,
        "lambda_max": lambda_max,
        "CI": CI,
        "CR": CR,
        "consistent": CR < CR_LIMIT,
    }


# ----------------------------------------------------------------------
# 2) TOPSIS
# ----------------------------------------------------------------------
def topsis(X, w, benefit):
    """
    X       : raw data, one row per alternative and one column per criterion
    w       : one weight per criterion (they add up to 1)
    benefit : True where higher is better, False for cost criteria (lower is better)
    Returns a dict with every intermediate step, so the UI can show them.
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    benefit = np.asarray(benefit, dtype=bool)

    divider = np.sqrt((X ** 2).sum(axis=0))                   # step 2: scale each column so different units become comparable
    if (divider == 0).any():
        raise ValueError("A criterion has all values equal to zero. TOPSIS cannot normalize it.")
    R = X / divider
    V = R * w                                                 # step 3: multiply by the criteria weights

    ideal = np.where(benefit, V.max(axis=0), V.min(axis=0))   # step 4: A+ = best value in each column, A- = worst (cost columns flip)
    anti = np.where(benefit, V.min(axis=0), V.max(axis=0))

    s_plus = np.sqrt(((V - ideal) ** 2).sum(axis=1))          # step 5: how far each alternative is from A+ and from A-
    s_minus = np.sqrt(((V - anti) ** 2).sum(axis=1))

    denom = s_plus + s_minus
    C = np.divide(s_minus, denom, out=np.zeros_like(denom), where=denom > 0)  # step 6: closeness to the ideal, between 0 and 1 (bigger is better)
    return {"divider": divider, "normalized": R, "weighted": V,
            "ideal": ideal, "anti_ideal": anti,
            "s_plus": s_plus, "s_minus": s_minus, "C": C, "rank": rank_descending(C)}


# ----------------------------------------------------------------------
# 3) Decision Matrix (weighted scoring model)
# ----------------------------------------------------------------------
def decision_matrix(scores, w):
    """
    scores : one row per alternative, scores from 1 (worst) to 5 (best).
             For a cost criterion the CHEAPER option should get the HIGHER score.
    w      : one weight per criterion (they add up to 1)
    Total = sum of (score x weight) for each alternative, and the highest total wins.
    """
    S = np.asarray(scores, dtype=float)
    w = np.asarray(w, dtype=float)
    products = S * w
    totals = products.sum(axis=1)
    return {"products": products, "totals": totals, "rank": rank_descending(totals)}


def auto_scores(X, benefit, method="minmax"):
    """
    Optional shortcut: build the 1-5 scores from the raw data instead of typing them by hand.
    method = "minmax": benefit -> 1 + 4*(x-min)/(max-min)
                       cost    -> 1 + 4*(max-x)/(max-min)
    method = "ratio" : benefit -> 5*x/max
                       cost    -> 5*min/x
    """
    if method not in ("minmax", "ratio"):
        raise ValueError("method must be 'minmax' or 'ratio'")
    X = np.asarray(X, dtype=float)
    if method == "ratio" and (X <= 0).any():
        raise ValueError("The ratio method needs all raw values to be greater than zero.")

    S = np.zeros_like(X)
    for j in range(X.shape[1]):
        col = X[:, j]
        lo, hi = col.min(), col.max()
        if method == "minmax":
            if hi == lo:                      # every option is the same, so give them all a middle score
                S[:, j] = 3.0
            elif benefit[j]:
                S[:, j] = 1 + 4 * (col - lo) / (hi - lo)
            else:
                S[:, j] = 1 + 4 * (hi - col) / (hi - lo)
        else:
            S[:, j] = 5 * col / hi if benefit[j] else 5 * lo / col
    return S


# ----------------------------------------------------------------------
# Explaining the recommended decision in plain words
# ----------------------------------------------------------------------
def strong_weak(i, M, benefit, crits, w):
    """Which criteria alternative i is the best on, and which it is the worst on.
    Columns where everyone is equal are skipped, and each label shows the criterion weight in %."""
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    strong, weak = [], []
    for j in range(M.shape[1]):
        col = M[:, j]
        if col.max() == col.min():
            continue
        higher = int((col > col[i]).sum())
        lower = int((col < col[i]).sum())
        better, worse = (higher, lower) if benefit[j] else (lower, higher)
        label = f"{crits[j]} ({100 * w[j]:.0f}%)"
        if better == 0:
            strong.append(label)
        elif worse == 0:
            weak.append(label)
    return strong, weak


def explain_topsis(t, winner, alts, crits, weights, X, benefit):
    """A few plain sentences on why the alternative at index `winner` comes first in TOPSIS."""
    C, s_plus, s_minus = t["C"], t["s_plus"], t["s_minus"]
    runner = max((i for i in range(len(alts)) if i != winner), key=lambda i: C[i])
    lead = C[winner] - C[runner]
    lines = [f"**{alts[winner]}** is ranked first with closeness C = {C[winner]:.3f}. Its distance to "
             f"the ideal solution is S+ = {s_plus[winner]:.3f} and to the worst solution "
             f"S- = {s_minus[winner]:.3f} (higher C means closer to the ideal)."]
    if lead > 1e-9:
        lines.append(f"The runner-up is {alts[runner]} with C = {C[runner]:.3f}, "
                     f"so {alts[winner]} leads by {lead:.3f}.")
    else:
        lines.append(f"{alts[runner]} has exactly the same C, so the two alternatives are tied.")

    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    j = int(np.argmax(w))
    col = np.asarray(X, dtype=float)[:, j]
    better = int((col > col[winner]).sum()) if benefit[j] else int((col < col[winner]).sum())
    lines.append(f"The most important criterion is {crits[j]} (weight {100 * w[j]:.0f}%), "
                 f"and {alts[winner]} ranks {better + 1} of {len(alts)} on it.")

    strong, weak = strong_weak(winner, np.asarray(X, dtype=float), benefit, crits, w)
    if strong:
        lines.append(f"{alts[winner]} is the best option on: {', '.join(strong)}.")
    if weak:
        lines.append(f"Its weak points (worst option on): {', '.join(weak)}.")
    return lines


def explain_dm(d, winner, scores, alts, crits, w_dm):
    """A few plain sentences on why the alternative at index `winner` comes first in the Decision Matrix."""
    totals, products = d["totals"], d["products"]
    runner = max((i for i in range(len(alts)) if i != winner), key=lambda i: totals[i])
    lines = [f"**{alts[winner]}** is ranked first with a weighted total of {totals[winner]:.2f}. "
             f"The runner-up is {alts[runner]} with {totals[runner]:.2f} "
             f"(a lead of {totals[winner] - totals[runner]:.2f})."]

    j = int(np.argmax(products[winner]))
    lines.append(f"Its biggest contribution comes from {crits[j]}: score {scores[winner][j]:.1f} x "
                 f"weight {w_dm[j]:.2f} = {products[winner][j]:.2f}.")

    strong, weak = strong_weak(winner, np.asarray(scores, dtype=float), [True] * len(crits), crits, w_dm)
    if strong:
        lines.append(f"{alts[winner]} has the highest score on: {', '.join(strong)}.")
    if weak:
        lines.append(f"Its lowest scores (worst option on): {', '.join(weak)}.")
    return lines