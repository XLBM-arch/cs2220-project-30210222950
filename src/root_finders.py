import numpy as np
from src.model import HeatFinModel


class NonlinearRootFinderSuite:
    """
    Workstream B: Nonlinear Surface Equilibrium Root-Finding Suite.
    Implements from scratch:
      - Bisection Method (linear convergence)
      - Secant Method (superlinear convergence)
      - Newton-Raphson Method (quadratic convergence)
    """

    def __init__(self, model: HeatFinModel):
        self.model = model

    @staticmethod
    def estimate_convergence_order(errors: list) -> float:
        """
        Estimates empirical convergence order p from the last 3 non-zero errors:
        p ≈ ln(|e_{k+1}| / |e_k|) / ln(|e_k| / |e_{k-1}|)
        """
        clean = [e for e in errors if e > 1e-15]
        if len(clean) < 4:
            return np.nan
        e_prev, e_curr, e_next = clean[-3], clean[-2], clean[-1]
        denom = np.log(e_curr / e_prev)
        if abs(denom) < 1e-15:
            return np.nan
        return float(np.log(e_next / e_curr) / denom)

    def bisection(
        self,
        q_flux: float,
        a: float = 300.0,
        b: float = 650.0,
        tol: float = 1e-12,
        max_iter: int = 200,
    ):
        """Bracketing Bisection method on [a, b]."""
        fa = self.model.radiative_convective_residual(a, q_flux)
        fb = self.model.radiative_convective_residual(b, q_flux)
        if fa * fb > 0:
            raise ValueError(f"Root is not bracketed in [{a}, {b}] for q''={q_flux}.")

        history = []
        mid = a
        for it in range(1, max_iter + 1):
            mid = 0.5 * (a + b)
            fmid = self.model.radiative_convective_residual(mid, q_flux)
            bracket_err = 0.5 * (b - a)
            history.append(
                {
                    "iter": it,
                    "T": mid,
                    "residual": abs(fmid),
                    "step_error": bracket_err,
                }
            )
            if abs(fmid) < tol or bracket_err < tol:
                break
            if fa * fmid < 0:
                b = mid
                fb = fmid
            else:
                a = mid
                fa = fmid

        return mid, history

    def secant(
        self,
        q_flux: float,
        T0: float = 310.0,
        T1: float = 550.0,
        tol: float = 1e-12,
        max_iter: int = 200,
    ):
        """Open Secant method starting from two initial guesses T0, T1."""
        f0 = self.model.radiative_convective_residual(T0, q_flux)
        f1 = self.model.radiative_convective_residual(T1, q_flux)

        history = []
        for it in range(1, max_iter + 1):
            if abs(f1 - f0) < 1e-16:
                raise ZeroDivisionError("Secant denominator approached zero.")
            T2 = T1 - f1 * (T1 - T0) / (f1 - f0)
            f2 = self.model.radiative_convective_residual(T2, q_flux)
            step_err = abs(T2 - T1)
            history.append(
                {
                    "iter": it,
                    "T": T2,
                    "residual": abs(f2),
                    "step_error": step_err,
                }
            )
            if abs(f2) < tol and step_err < tol:
                return T2, history
            T0, f0 = T1, f1
            T1, f1 = T2, f2

        return T1, history

    def newton_raphson(
        self,
        q_flux: float,
        T0: float = 400.0,
        tol: float = 1e-12,
        max_iter: int = 100,
    ):
        """Open Newton-Raphson method using exact analytical derivative f'(T)."""
        T = float(T0)
        history = []
        for it in range(1, max_iter + 1):
            f_val = self.model.radiative_convective_residual(T, q_flux)
            df_val = self.model.radiative_convective_derivative(T)
            if abs(df_val) < 1e-16:
                raise ZeroDivisionError("Derivative approached zero in Newton-Raphson.")
            T_next = T - f_val / df_val
            f_next = self.model.radiative_convective_residual(T_next, q_flux)
            step_err = abs(T_next - T)
            history.append(
                {
                    "iter": it,
                    "T": T_next,
                    "residual": abs(f_next),
                    "step_error": step_err,
                }
            )
            if abs(f_next) < tol and step_err < tol:
                return T_next, history
            T = T_next

        return T, history