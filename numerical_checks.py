"""Recompute risks and gaps, then verify numerical examples from the paper.

Run: python numerical_checks.py
Outputs: verification_results.json and risk_data.json, beside this script.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import json
import math
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ORDERS = (80, 120, 240)
SEED = 20261130
TOL = 2e-10
SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)
checks: list[dict] = []


def record(name: str, passed: bool, **details) -> None:
    passed = bool(passed)
    status = "passed" if passed else "failed"
    checks.append({"name": name, "passed": passed, "status": status, **details})


def phi(x):
    return np.exp(-np.asarray(x, dtype=float) ** 2 / 2) / SQRT2PI


def Phi(x):
    a = np.asarray(x, dtype=float)
    # erfc avoids cancellation in Phi(-x) for large positive x.
    ans = np.fromiter((0.5 * math.erfc(-float(t) / SQRT2) for t in a.flat),
                      dtype=float, count=a.size).reshape(a.shape)
    return ans


def square(x):
    return (1.0 - np.asarray(x)) ** 2


def logistic(x):
    return np.logaddexp(0.0, -np.asarray(x))


def hinge(x):
    return np.maximum(1.0 - np.asarray(x), 0.0)


def normal_loss(x):
    a = np.asarray(x, dtype=float)
    return phi(a) - a * Phi(-a)


def absolute(x):
    return np.abs(np.asarray(x))


LOSSES = {"square": square, "logistic": logistic, "hinge": hinge,
          "normal_loss": normal_loss, "absolute": absolute}


def bound(key: str, mu: float, sigma: float) -> float:
    q = math.hypot(mu, sigma)
    if key == "square":
        return 1 - 2 * mu + q * q
    if key == "logistic":
        return -mu / 2 + float(np.logaddexp(q / 2, -q / 2))
    if key == "hinge":
        m = 1 - mu
        return (m + math.hypot(m, sigma)) / 2
    if key == "normal_loss":
        return -mu / 2 + float(phi(q)) + q * (float(Phi(q)) - 0.5)
    if key == "absolute":
        return q
    raise KeyError(key)


def normal_antiderivative(x: float) -> float:
    return (x * float(phi(x)) - (x * x + 1) * float(Phi(-x))) / 2


def analytic_risk(key: str, mu: float, sigma: float, law: str) -> float | None:
    if law not in ("normal", "uniform"):
        raise ValueError(f"General-moment closed formulas are available for normal and uniform, not {law!r}")
    if sigma == 0:
        return float(LOSSES[key](mu))
    b = math.sqrt(3) * sigma
    if key == "square":
        return 1 - 2 * mu + mu * mu + sigma * sigma
    if key == "logistic":
        return None  # Numerical one-dimensional quadrature; no closed form claimed.
    if key == "hinge":
        m = 1 - mu
        if law == "normal":
            return m * float(Phi(m / sigma)) + sigma * float(phi(m / sigma))
        if m >= b:
            return m
        if m <= -b:
            return 0.0
        return (m + b) ** 2 / (4 * b)
    if key == "normal_loss":
        if law == "normal":
            rho = math.sqrt(1 + sigma * sigma)
            return rho * float(phi(mu / rho)) - mu * float(Phi(-mu / rho))
        return (normal_antiderivative(mu + b) - normal_antiderivative(mu - b)) / (2 * b)
    if key == "absolute":
        if law == "normal":
            return (sigma * math.sqrt(2 / math.pi) * math.exp(-mu * mu / (2 * sigma * sigma))
                    + mu * (2 * float(Phi(mu / sigma)) - 1))
        return abs(mu) if abs(mu) >= b else (mu * mu + b * b) / (2 * b)
    raise KeyError(key)


@lru_cache(maxsize=None)
def gl_rule(n: int):
    return np.polynomial.legendre.leggauss(n)


def gl_integral(fn, left: float, right: float, n: int, splits=()) -> float:
    z, w = gl_rule(n)
    edges = [left] + sorted(t for t in splits if left < t < right) + [right]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        nodes = (a + b) / 2 + (b - a) * z / 2
        total += float(np.dot(w, fn(nodes))) * (b - a) / 2
    return total


def standardized_rule(law: str, n: int):
    """Nodes and probability weights for full-support integration, split at 0 and 1."""
    z, w = gl_rule(n)
    u = (z + 1) / 2
    tail = u / (1 - u)
    tail_jacobian = 1 / (1 - u)**2
    if law == "chi4":
        # The first interval starts at the finite lower support boundary.
        left, left_jacobian = -SQRT2 * (1 - u), np.full_like(u, SQRT2)
    else:
        left, left_jacobian = -tail, tail_jacobian
    x = np.concatenate((left, u, 1 + tail))
    dx = np.concatenate((w * left_jacobian, w, w * tail_jacobian)) / 2
    if law == "chi4":
        g = 2 + SQRT2*x  # V/2 ~ Gamma(shape=2, scale=1).
        density = SQRT2 * g * np.exp(-g)
    elif law == "laplace":
        density = np.exp(-SQRT2 * np.abs(x)) / SQRT2
    elif law == "t6":
        density = (15/32) * (1 + x*x/4)**(-3.5)
    else:
        raise ValueError(f"Unknown standardized input {law!r}")
    return x, density * dx


def distribution_moments(x, p):
    x, p = np.asarray(x, dtype=float), np.asarray(p, dtype=float)
    mu = float(p @ x)
    return float(p.sum()), mu, float(p @ ((x - mu) ** 2)), float(p @ (x * x))


def w1_exact(x, p, y, w) -> float:
    """Exact one-dimensional CDF integral for two finitely supported laws."""
    x, p, y, w = map(lambda a: np.asarray(a, dtype=float), (x, p, y, w))
    ix, iy = np.argsort(x), np.argsort(y)
    x, p, y, w = x[ix], p[ix], y[iy], w[iy]
    knots = np.unique(np.concatenate((x, y)))
    if len(knots) < 2:
        return 0.0
    cp, cw = np.r_[0.0, np.cumsum(p)], np.r_[0.0, np.cumsum(w)]
    fp = cp[np.searchsorted(x, knots[:-1], side="right")]
    fw = cw[np.searchsorted(y, knots[:-1], side="right")]
    return float(np.dot(np.abs(fp - fw), np.diff(knots)))


def extremal(mu: float, sigma: float):
    q = math.hypot(mu, sigma)
    return (np.array([0.0]), np.array([1.0])) if q == 0 else (
        np.array([-q, q]), np.array([(q - mu) / (2 * q), (q + mu) / (2 * q)]))


def hinge_extremal(mu: float, sigma: float):
    m, s = 1 - mu, math.hypot(1 - mu, sigma)
    return (np.array([1.0]), np.array([1.0])) if s == 0 else (
        np.array([1 - s, 1 + s]), np.array([(s + m) / (2 * s), (s - m) / (2 * s)]))


# Independent integration of all five examples at the plotted moments.
quad_values = {}
for n in ORDERS:
    hz, hw = np.polynomial.hermite.hermgauss(n)
    vals = {}
    for key, fn in LOSSES.items():
        kink = (0.0,) if key == "absolute" else ((1.0,) if key == "hinge" else ())
        rn_gl = gl_integral(lambda z: fn(z) * phi(z), -12.0, 12.0, n, kink)
        ru_gl = gl_integral(fn, -math.sqrt(3), math.sqrt(3), n, kink) / (2 * math.sqrt(3))
        vals[key] = {"normal": rn_gl, "uniform": ru_gl}
        if key not in ("hinge", "absolute"):
            vals[key]["normal_hermite"] = float(np.dot(hw, fn(SQRT2 * hz)) / math.sqrt(math.pi))
    quad_values[str(n)] = vals

convergence_error = max(abs(quad_values[str(n)][k][law] - quad_values["240"][k][law])
                        for n in ORDERS for k in LOSSES for law in ("normal", "uniform"))
hermite_error = max(abs(quad_values[str(n)][k]["normal_hermite"] - quad_values["240"][k]["normal"])
                    for n in ORDERS for k in ("square", "logistic", "normal_loss"))
analytic_error = max(abs(quad_values["240"][k][law] - analytic_risk(k, 0, 1, law))
                     for k in LOSSES if k != "logistic" for law in ("normal", "uniform"))
record("five_loss_quadrature_80_120_240", convergence_error < 2e-11,
       maximum_difference=convergence_error, orders=list(ORDERS),
       method="Gauss--Legendre, split at kinks; normal integration on [-12,12].")
record("smooth_loss_Gauss_Hermite_crosscheck", hermite_error < 2e-11,
       maximum_difference=hermite_error, orders=list(ORDERS))
record("four_closed_form_risks_against_independent_quadrature", analytic_error < 2e-11,
       maximum_error=analytic_error,
       normal_tail_note="At |x|>=12 every loss here is bounded by 2(1+x^2); omitted normal-tail risk < 1.2e-29.")

rows = []
for key in LOSSES:
    rn = quad_values["240"][key]["normal"]
    ru = quad_values["240"][key]["uniform"]
    # Use closed forms for the normal and uniform benchmarks when available.
    rn = rn if key == "logistic" else analytic_risk(key, 0, 1, "normal")
    ru = ru if key == "logistic" else analytic_risk(key, 0, 1, "uniform")
    b = bound(key, 0, 1)
    rows.append({"key": key, "bound": b, "normal": rn, "uniform": ru,
                 "normal_gap": b - rn, "uniform_gap": b - ru})
expected_six = {"square": ("2.000000", "2.000000", "2.000000"),
                "logistic": ("0.813262", "0.806059", "0.809913"),
                "hinge": ("1.207107", "1.083315", "1.077350"),
                "normal_loss": ("0.583315", "0.564190", "0.573786"),
                "absolute": ("1.000000", "0.797885", "0.866025")}
record("normal_uniform_benchmark_bounds_and_risks", all(tuple(f"{row[k]:.6f}" for k in ("bound", "normal", "uniform"))
       == expected_six[row["key"]] for row in rows))

# The three additional input laws at the same mean and variance as the benchmarks.
new_laws = ("chi4", "laplace", "t6")
expected_moments = {law: [1.0, 0.0, 1.0, SQRT2 if law == "chi4" else 0.0, 6.0]
                    for law in new_laws}
exact_abs = {"chi4": 4 * SQRT2 * math.exp(-2), "laplace": 1 / SQRT2, "t6": 3/4}
# E(1-X)_+ = 1 + E(X-1)_+. For chi4 integrate the Gamma(2,1) tail
# beyond 2+sqrt(2); for t6 substitute v=x/sqrt(x^2+4) in the right tail.
a_chi = 2 + SQRT2
exact_hinge = {"chi4": 1 + (a_chi + 2) * math.exp(-a_chi) / SQRT2,
               "laplace": 1 + math.exp(-SQRT2) / (2 * SQRT2),
               "t6": 0.5 + 13 / (10 * math.sqrt(5))}
law_errors, moments_at_final_order = {}, {}
for law in new_laws:
    by_order, moment_errors = {}, []
    for n in ORDERS:
        x, p = standardized_rule(law, n)
        moments = [float(p @ x**k) for k in range(5)]
        moment_errors.extend(abs(v-ref) for v, ref in zip(moments, expected_moments[law]))
        by_order[n] = {key: float(p @ fn(x)) for key, fn in LOSSES.items()}
    final = by_order[ORDERS[-1]]
    law_errors[law] = max(abs(values[key] - final[key]) for values in by_order.values() for key in LOSSES)
    moments_at_final_order[law] = moments
    record(law + "_probability_and_first_four_raw_moments", max(moment_errors) < 2e-11,
           measured=moments, expected=expected_moments[law], maximum_error=max(moment_errors))
    exact = {"square": 2.0, "absolute": exact_abs[law], "hinge": exact_hinge[law]}
    closed_error = max(abs(vals[key] - target) for vals in by_order.values() for key, target in exact.items())
    record(law + "_closed_risks_against_quadrature", closed_error < 2e-11,
           exact_risks=exact, maximum_error=closed_error)
    for row in rows:
        key = row["key"]
        row[law] = exact[key] if key in ("square", "absolute") else final[key]
        row[law + "_gap"] = row["bound"] - row[law]
record("additional_laws_full_support_risk_quadrature", max(law_errors.values()) < 2e-11,
       maximum_differences=law_errors, orders=list(ORDERS),
       method="Gauss-Legendre on segments divided at x=0,1. Each infinite tail uses distance u/(1-u) from its finite endpoint, 0<u<1.")
all_laws = ("normal", "uniform", *new_laws)
record("all_25_risks_between_Jensen_and_sharp_bound",
       all(float(LOSSES[r["key"]](0.0))-TOL <= r[law] <= r["bound"]+TOL for r in rows for law in all_laws))

# Arbitrary-moment closed formulas, including all three hinge/uniform branches.
formula_errors = []
for mu, sigma in [(-2.0, 0.3), (-0.4, 0.7), (0.0, 1.0), (1.0, 0.5), (2.0, 0.2), (0.8, 1.6)]:
    for key in ("square", "hinge", "normal_loss", "absolute"):
        fn = LOSSES[key]
        kink_x = 0.0 if key == "absolute" else (1.0 if key == "hinge" else None)
        cuts = () if kink_x is None else ((kink_x - mu) / sigma,)
        rn = gl_integral(lambda z: fn(mu + sigma * z) * phi(z), -12, 12, 120, cuts)
        ru = gl_integral(lambda z: fn(mu + sigma * z), -math.sqrt(3), math.sqrt(3), 120, cuts) / (2 * math.sqrt(3))
        formula_errors.extend([abs(rn - analytic_risk(key, mu, sigma, "normal")),
                               abs(ru - analytic_risk(key, mu, sigma, "uniform"))])
record("general_mu_sigma_closed_form_risks", max(formula_errors) < 2e-10,
       maximum_error=max(formula_errors), moment_pairs=6)

# Reproducible nonsymmetric finite laws with prescribed, varied moments.
rng = np.random.default_rng(SEED)
violations = {k: [] for k in ("moments", "main_upper_bound", "square_equality", "Jensen_lower",
                             "extremal_attainment", "abs_W1_lower", "abs_W1_upper",
                             "hinge_W1_lower", "hinge_W1_upper", "smooth_half_W1_upper")}
random_cases = []
for case in range(30):
    n = int(rng.integers(4, 13))
    p = rng.dirichlet(np.linspace(0.6, 2.0, n))
    raw = rng.normal(size=n) + 0.25 * rng.exponential(size=n)
    center = float(p @ raw)
    std = math.sqrt(float(p @ ((raw - center) ** 2)))
    mu, sigma = float(rng.uniform(-1.8, 1.8)), float(rng.uniform(0.2, 2.0))
    x = mu + sigma * (raw - center) / std
    q, s = math.hypot(mu, sigma), math.hypot(1 - mu, sigma)
    total, mean, var, second = distribution_moments(x, p)
    violations["moments"].append(max(abs(total - 1), abs(mean - mu), abs(var - sigma * sigma), abs(second - q * q)))
    xs, ps = extremal(mu, sigma)
    xh, ph = hinge_extremal(mu, sigma)
    wa, wh = w1_exact(x, p, xs, ps), w1_exact(x, p, xh, ph)
    risks = {k: float(p @ fn(x)) for k, fn in LOSSES.items()}
    for key, risk in risks.items():
        b = bound(key, mu, sigma)
        violations["main_upper_bound"].append(max(0, risk - b))
        violations["Jensen_lower"].append(max(0, float(LOSSES[key](mu)) - risk))
        xx, pp = (xh, ph) if key == "hinge" else (xs, ps)
        violations["extremal_attainment"].append(abs(float(pp @ LOSSES[key](xx)) - b))
    violations["square_equality"].append(abs(risks["square"] - bound("square", mu, sigma)))
    da, dh = q - risks["absolute"], bound("hinge", mu, sigma) - risks["hinge"]
    violations["abs_W1_lower"].append(max(0, wa * wa / (8 * q) - da))
    violations["abs_W1_upper"].append(max(0, da - wa))
    violations["hinge_W1_lower"].append(max(0, wh * wh / (16 * s) - dh))
    violations["hinge_W1_upper"].append(max(0, dh - wh / 2))
    for key in ("logistic", "normal_loss"):
        violations["smooth_half_W1_upper"].append(max(0, bound(key, mu, sigma) - risks[key] - wa / 2))
    random_cases.append({"case": case, "n": n, "mu": mu, "sigma": sigma, "q": q,
                         "W1_to_absolute_extremal": wa, "W1_to_hinge_extremal": wh})
for name, vals in violations.items():
    record("random_discrete_" + name, max(vals) < TOL, maximum_error_or_violation=max(vals),
           cases=30, seed=SEED)

# Exact-CDF routine checked against elementary known transports.
record("CDF_W1_elementary_checks", abs(w1_exact([0], [1], [-1, 1], [.5, .5]) - 1) < 1e-13
       and abs(w1_exact([-2, 0], [.25, .75], [-1, 1], [.5, .5]) - 1) < 1e-13)

# Degenerate boundaries: q=0, zero variance, and hinge s=0.
boundary_errors = []
for mu in (-2.0, -0.4, 0.0, 0.7, 1.0, 2.0):
    xs, ps = extremal(mu, 0.0)
    xh, ph = hinge_extremal(mu, 0.0)
    boundary_errors.extend([w1_exact([mu], [1], xs, ps), w1_exact([mu], [1], xh, ph)])
    boundary_errors.extend(abs(float(fn(mu)) - bound(k, mu, 0)) for k, fn in LOSSES.items())
record("q_zero_variance_zero_and_hinge_s_zero", max(boundary_errors) < TOL,
       maximum_error=max(boundary_errors))

# Finite-bound necessity construction, including its special x=mu case.
construction_errors = []
for mu, v, d in [(-0.7, 0.2, -2.0), (0.0, 1.0, 0.3), (1.2, 2.3, 4.0)]:
    p = v / (v + d * d)
    _, m, vv, _ = distribution_moments([mu + d, mu - v / d], [p, 1 - p])
    construction_errors.extend((abs(m - mu), abs(vv - v)))
    for eta in (0.1, 0.01, 0.0001):
        _, m, vv, _ = distribution_moments([mu, mu - math.sqrt(v / eta), mu + math.sqrt(v / eta)],
                                          [1 - eta, eta / 2, eta / 2])
        construction_errors.extend((abs(m - mu), abs(vv - v)))
record("finiteness_proof_moment_constructions", max(construction_errors) < TOL,
       maximum_moment_error=max(construction_errors))

# Fixed-moment family, endpoint approach and the failure of distance ordering.
family_errors, endpoint_errors = [], {}
rs = (1.0, math.sqrt(3), 2.0, 4.0, 8.0, 32.0, 128.0, 1024.0)
family = []
for r in rs:
    x, p = np.array([-r, 0.0, r]), np.array([1 / (2 * r * r), 1 - 1 / (r * r), 1 / (2 * r * r)])
    total, mu, var, second = distribution_moments(x, p)
    family_errors.extend((abs(total - 1), abs(mu), abs(var - 1), abs(second - 1)))
    w = w1_exact(x, p, [-1, 1], [.5, .5])
    family_errors.append(abs(w - (1 + 1 / r - 2 / (r * r))))
    risks = {k: float(p @ fn(x)) for k, fn in LOSSES.items()}
    family_errors.extend((abs(risks["absolute"] - 1 / r),
                          abs(risks["hinge"] - (1 + (r - 1) / (2 * r * r)))))
    family.append({"r": r, "W1": w, "risks": risks})
for key in ("logistic", "hinge", "normal_loss", "absolute"):
    errors = [row["risks"][key] - float(LOSSES[key](0)) for row in family]
    endpoint_errors[key] = errors[-1]
record("fixed_moment_P_r_moments_and_exact_formulas", max(family_errors) < TOL,
       maximum_error=max(family_errors))
record("subquadratic_lower_endpoint_approach", all(0 <= e < 0.0011 for e in endpoint_errors.values()),
       errors_at_r_1024=endpoint_errors, note="This checks a finite trend, not a proof of a limit.")
f4, f8 = next(f for f in family if f["r"] == 4), next(f for f in family if f["r"] == 8)
record("r4_r8_distance_gap_nonmonotonic_example", f4["W1"] > f8["W1"]
       and f4["risks"]["logistic"] > f8["risks"]["logistic"]
       and f4["risks"]["absolute"] > f8["risks"]["absolute"],
       r4={"W1": f4["W1"], "logistic_gap": bound("logistic", 0, 1) - f4["risks"]["logistic"]},
       r8={"W1": f8["W1"], "logistic_gap": bound("logistic", 0, 1) - f8["risks"]["logistic"]})
record("logistic_gap_supremum_display", f"{bound('logistic', 0, 1) - math.log(2):.6f}" == "0.120115")

# All three limitations, plus the ML moment identities, are checked numerically.
record("quartic_counterexample", abs(float(np.dot([.25, .5, .25], np.array([-SQRT2, 0, SQRT2]) ** 4)) - 2) < 1e-12)
unattained_errors = []
for r in (10.0, 100.0, 1000.0):
    q = 1.7
    x, p = np.array([-math.sqrt(r), 0, math.sqrt(r)]), np.array([q*q/(2*r), 1-q*q/r, q*q/(2*r)])
    unattained_errors.append(abs(float(p @ np.maximum(x*x, 1)) - (1 + q*q - q*q/r)))
record("finite_unattained_upper_bound_construction", max(unattained_errors) < TOL,
       maximum_risk_error=max(unattained_errors))
v, mu = 0.7, 0.3
exp_values, exp_moment_errors = [], []
for t in (8.0, 16.0, 32.0, 64.0):
    p = np.array([v/(v+t*t), t*t/(v+t*t)])
    x = np.array([mu-t, mu+v/t])
    _, m, vv, _ = distribution_moments(x, p)
    exp_moment_errors.extend((abs(m-mu), abs(vv-v)))
    exp_values.append(float(p @ np.exp(-x)))
record("exponential_unboundedness_construction", max(exp_moment_errors) < TOL
       and all(b > a for a, b in zip(exp_values[:-1], exp_values[1:])), risks=exp_values)
u, labels = rng.normal(size=(40, 3)), rng.choice([-1., 1.], size=40)
weights, intercept = np.array([0.4, -0.6, 0.8]), 0.35
margins = labels * (u @ weights + intercept)
mu_formula = float(weights @ np.mean(labels[:, None]*u, axis=0) + intercept*np.mean(labels))
q_formula = float(weights @ (u.T@u/len(u)) @ weights + 2*intercept*(weights@np.mean(u, axis=0)) + intercept**2)
record("linear_margin_mean_and_second_moment", max(abs(mu_formula-float(margins.mean())),
       abs(q_formula-float(np.mean(margins**2)))) < TOL)


risk_data = {"input_moments": {"mean": 0.0, "variance": 1.0, "second_moment": 1.0},
             "input_definitions": {"normal": "N(0,1)", "uniform": "U[-sqrt(3),sqrt(3)]",
                                   "chi4": "(V-4)/sqrt(8), V ~ chi-square(4)",
                                   "laplace": "Laplace(location=0, scale=1/sqrt(2))",
                                   "t6": "sqrt(2/3)*T, T ~ Student t(6)"},
             "additional_law_raw_moments_orders_0_to_4": moments_at_final_order,
             "risk_comparison": rows, "quadrature_orders": list(ORDERS),
             "quadrature_maximum_difference": max(convergence_error, *law_errors.values()),
             "rounding_note": "Compute gaps from full-precision values; round displayed columns independently."}
result = {"status": "passed" if all(c["passed"] for c in checks) else "failed",
          "check_count": len(checks), "passed_count": sum(c["passed"] for c in checks),
          "seed": SEED, "checks": checks,
          "random_case_parameters": random_cases, "fixed_moment_family": family,
          "limitations": ["Numerical checks complement the analytic proofs and are not universal proofs.",
                          "Finite quadrature-order agreement is an accuracy check, not a formal interval-arithmetic certificate."]}
HERE.mkdir(parents=True, exist_ok=True)
(HERE / "risk_data.json").write_text(json.dumps(risk_data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")
(HERE / "verification_results.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
print(f"{result['status'].upper()}: {result['passed_count']}/{result['check_count']} numerical checks")
for item in checks:
    if item["passed"] is False:
        print("FAILED", item["name"], json.dumps(item, ensure_ascii=False))
print("Maximum risk difference across quadrature orders:", risk_data["quadrature_maximum_difference"])
print("Maximum normal/uniform exact-formula vs integration error:", analytic_error)
print("Output:", HERE / "verification_results.json")
print("Output:", HERE / "risk_data.json")
sys.exit(0 if result["status"] == "passed" else 1)
