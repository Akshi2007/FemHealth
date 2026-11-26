"""
FemHealth - Python models (MAT1002: Applications of Differential and Difference Equations)

Module map
  M1  First-order ODE application ....... drug_concentration()      (Newton-style decay)
  M2  Laplace / unit step / Dirac delta .. laplace_dose_solution()   (sympy, symbolic)
  M3  Systems of ODEs / eigenvalues ...... hormone_system()          (coupled linear system)
  M5  Difference equations ............... fit_cycle_difference_eq() / predict_next_cycles()
"""
import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp


# ---------------------------------------------------------------- M5
def fit_cycle_difference_eq(lengths):
    """
    Model: L[n+1] = a*L[n] + b   (first-order linear difference equation)
    Fit a, b by least squares on past cycle lengths (days).
    Equilibrium (fixed point): L* = b / (1 - a)   (stable if |a| < 1)
    Closed form: L[n] = (L0 - L*) * a**n + L*
    """
    L = np.asarray(lengths, dtype=float)
    if len(L) < 3:
        raise ValueError("Need at least 3 past cycle lengths")
    X = np.column_stack([L[:-1], np.ones(len(L) - 1)])
    (a, b), *_ = np.linalg.lstsq(X, L[1:], rcond=None)
    stable = abs(a) < 1
    fixed = b / (1 - a) if abs(1 - a) > 1e-9 else float(L.mean())
    return {"a": float(a), "b": float(b), "stable": bool(stable), "equilibrium": float(fixed)}


def predict_next_cycles(lengths, n=3):
    """Iterate the fitted difference equation n steps ahead."""
    p = fit_cycle_difference_eq(lengths)
    cur, out = float(lengths[-1]), []
    for _ in range(n):
        cur = p["a"] * cur + p["b"]
        out.append(round(cur, 2))
    return {**p, "predictions": out}


def z_transform_note(a, b):
    """Z-transform solution of y[n+1] = a*y[n] + b, shown symbolically."""
    z, n = sp.symbols("z n")
    y0 = sp.Symbol("y0")
    A, B = sp.Rational(a).limit_denominator(100), sp.Rational(b).limit_denominator(100)
    Y = (y0 * z + B * z / (z - 1)) / (z - A)       # Y(z)
    return {"Y(z)": str(sp.simplify(Y)), "closed_form": f"y[n] = (y0 - {B/(1-A)}) * ({A})**n + {B/(1-A)}"}


# ---------------------------------------------------------------- M1
def drug_concentration(dose_mg=400, k=0.35, dose_times_h=(0,), hours=48, vd_l=30.0):
    """
    dC/dt = -k C  with an instantaneous dose at each time t_i (adds dose/Vd to C).
    Solved numerically by restarting solve_ivp after every dose.
    k (1/h) -> half-life = ln2 / k.   Example: ibuprofen for cramps, iron tablet, etc.
    """
    times = sorted(set(dose_times_h)) + [hours]
    t_all, c_all, c0 = [], [], 0.0
    for i in range(len(times) - 1):
        c0 += dose_mg / vd_l
        sol = solve_ivp(lambda t, c: -k * c, (times[i], times[i + 1]), [c0],
                        t_eval=np.linspace(times[i], times[i + 1], 60))
        t_all += sol.t.tolist()
        c_all += sol.y[0].tolist()
        c0 = sol.y[0][-1]
    return {"half_life_h": float(np.log(2) / k), "t": t_all, "C": c_all}


# ---------------------------------------------------------------- M2
def laplace_dose_solution(k=0.35, dose=1.0, t0=4.0):
    """
    IVP:  y' + k y = dose * delta(t - t0),  y(0)=0
    Laplace:  Y(s) = dose * e^{-t0 s} / (s + k)   ->   y(t) = dose * e^{-k(t-t0)} * u(t-t0)
    Returned as strings so the website can show the working.
    """
    t, s = sp.symbols("t s", positive=True)
    K, D, T0 = sp.symbols("k D t0", positive=True)
    Y = D * sp.exp(-T0 * s) / (s + K)
    y = sp.inverse_laplace_transform(Y, s, t)
    return {"Y(s)": str(Y), "y(t)": str(sp.simplify(y))}


# ---------------------------------------------------------------- M3
def hormone_system(a=0.6, b=0.25, c=0.30, d=0.5, hours=28 * 24, forcing=True):
    """
    Coupled linear system  x' = A x + f(t),  x = [Estrogen, Progesterone]
        E' = -a E + b P + f_E(t)
        P' =  c E - d P + f_P(t)
    Stability from eigenvalues of A = [[-a, b], [c, -d]]  (all Re < 0  -> stable).
    f(t) = Gaussian pulses (follicular rise, ovulation, luteal rise) repeating each cycle.
    Time unit: days. Values are in arbitrary units (educational model, not clinical).
    """
    A = np.array([[-a, b], [c, -d]])
    eig = np.linalg.eigvals(A)

    def pulse(t, mu, w):
        return np.exp(-((t % 28 - mu) ** 2) / (2 * w * w))

    def f(t):
        if not forcing:
            return np.array([0.0, 0.0])
        return np.array([0.9 * pulse(t, 12, 2.5) + 0.5 * pulse(t, 21, 3),
                         0.8 * pulse(t, 21, 3.2)])

    days = hours / 24
    sol = solve_ivp(lambda t, x: A @ x + f(t), (0, days), [0.1, 0.05],
                    t_eval=np.linspace(0, days, 400))
    return {
        "matrix": A.tolist(),
        "eigenvalues": [complex(e).real if abs(complex(e).imag) < 1e-12 else str(complex(e)) for e in eig],
        "trace": float(np.trace(A)), "det": float(np.linalg.det(A)),
        "stable": bool(all(e.real < 0 for e in eig)),
        "t": sol.t.tolist(), "estrogen": sol.y[0].tolist(), "progesterone": sol.y[1].tolist(),
    }


# ---------------------------------------------------------------- screening (same logic as the site)
def pcos_screen(answers):
    """answers: list of 6 ints in {0,1,2} (Never/Sometimes/Often). Educational screening only."""
    score = int(sum(answers))
    level = "Few patterns noted" if score <= 3 else "Some patterns worth discussing" if score <= 7 else "Several patterns worth discussing"
    return {"score": score, "max": 12, "level": level,
            "disclaimer": "Not a diagnosis. Please consult a gynaecologist or GP."}
