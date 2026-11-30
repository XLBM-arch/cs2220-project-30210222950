import numpy as np
from src.model import HeatFinModel


class DifferentiationAndTaylorSuite:
    """
    Workstream D: Numerical Differentiation, Taylor Approximation & Floating-Point Precision.
    Implements from scratch:
      - Forward O(h), 3-Point Forward O(h^2), Backward O(h), and Central O(h^2) finite differences
      - Step-size sweep h in [1e-12, 1e-1] revealing the truncation vs. round-off U-curve
      - Taylor polynomial approximations of orders 1, 2, and 4 around x = 0
    """

    def __init__(self, model: HeatFinModel):
        self.model = model

    def forward_diff_o1(self, x0: float, h: float) -> float:
        """First-order forward difference O(h): (T(x0 + h) - T(x0)) / h"""
        T = self.model.analytical_temperature
        return float((T(x0 + h) - T(x0)) / h)

    def forward_diff_o2(self, x0: float, h: float) -> float:
        """Second-order 3-point forward difference O(h^2): (-3T(x0) + 4T(x0+h) - T(x0+2h)) / (2h)"""
        T = self.model.analytical_temperature
        return float((-3.0 * T(x0) + 4.0 * T(x0 + h) - T(x0 + 2.0 * h)) / (2.0 * h))

    def backward_diff_o1(self, x0: float, h: float) -> float:
        """First-order backward difference O(h): (T(x0) - T(x0 - h)) / h"""
        T = self.model.analytical_temperature
        return float((T(x0) - T(x0 - h)) / h)

    def central_diff_o2(self, x0: float, h: float) -> float:
        """Second-order central difference O(h^2): (T(x0 + h) - T(x0 - h)) / (2h)"""
        T = self.model.analytical_temperature
        return float((T(x0 + h) - T(x0 - h)) / (2.0 * h))

    def evaluate_base_heat_rates(self, h: float = 1e-4) -> dict:
        """Evaluates q_base = -k_0 * A_c * (dT/dx)|_{x=0} across finite difference schemes."""
        exact_q = self.model.analytical_base_heat_rate()
        coeff = -self.model.k_0 * self.model.A_c

        schemes = {
            "Forward O(h)": coeff * self.forward_diff_o1(0.0, h),
            "Forward 3-pt O(h^2)": coeff * self.forward_diff_o2(0.0, h),
            "Backward O(h)": coeff * self.backward_diff_o1(0.0, h),
            "Central O(h^2)": coeff * self.central_diff_o2(0.0, h),
        }

        results = {}
        for name, q_num in schemes.items():
            abs_err = abs(q_num - exact_q)
            rel_err = abs_err / abs(exact_q)
            results[name] = {
                "h": h,
                "q_base_num": q_num,
                "q_base_exact": exact_q,
                "abs_error": abs_err,
                "rel_error": rel_err,
            }
        return results

    def step_size_sweep(self, x0: float = 0.0, n_points: int = 120) -> dict:
        """
        Sweeps step size h in [1e-12, 1e-1] to capture the classic V/U-shaped
        truncation vs. IEEE-754 floating-point round-off error curve.
        """
        h_vals = np.logspace(-12, -1, n_points)
        exact_deriv = float(self.model.analytical_dT_dx(np.array([x0]))[0])

        err_fwd1 = np.array([abs(self.forward_diff_o1(x0, h) - exact_deriv) for h in h_vals])
        err_fwd2 = np.array([abs(self.forward_diff_o2(x0, h) - exact_deriv) for h in h_vals])
        err_bwd1 = np.array([abs(self.backward_diff_o1(x0, h) - exact_deriv) for h in h_vals])
        err_cen2 = np.array([abs(self.central_diff_o2(x0, h) - exact_deriv) for h in h_vals])

        idx_opt_fwd = int(np.argmin(err_fwd1))
        idx_opt_cen = int(np.argmin(err_cen2))

        return {
            "h": h_vals,
            "exact_deriv": exact_deriv,
            "err_forward_o1": err_fwd1,
            "err_forward_o2": err_fwd2,
            "err_backward_o1": err_bwd1,
            "err_central_o2": err_cen2,
            "h_opt_forward": float(h_vals[idx_opt_fwd]),
            "min_err_forward": float(err_fwd1[idx_opt_fwd]),
            "h_opt_central": float(h_vals[idx_opt_cen]),
            "min_err_central": float(err_cen2[idx_opt_cen]),
        }

    def taylor_approximation(self, x: np.ndarray, order: int) -> np.ndarray:
        """
        Evaluates the Taylor polynomial of T(x) around x = 0 up to the given order (1, 2, or 4).
        Using T^(k)(0) = (-m)^k * (T_b - T_inf) * (sinh(mL)/cosh(mL) for odd k, 1 for even k).
        """
        x_arr = np.asarray(x, dtype=np.float64)
        delta_T = self.model.T_b - self.model.T_inf
        m = self.model.m
        tanh_mL = np.tanh(m * self.model.L)

        # k = 0 term: T(0) = T_b
        approx = np.full_like(x_arr, self.model.T_b, dtype=np.float64)

        if order >= 1:
            # T'(0) = -m * (T_b - T_inf) * tanh(m*L)
            d1 = -m * delta_T * tanh_mL
            approx += d1 * x_arr

        if order >= 2:
            # T''(0) = m^2 * (T_b - T_inf)
            d2 = (m**2) * delta_T
            approx += (d2 / 2.0) * (x_arr**2)

        if order >= 3:
            # T'''(0) = -m^3 * (T_b - T_inf) * tanh(m*L)
            d3 = -(m**3) * delta_T * tanh_mL
            approx += (d3 / 6.0) * (x_arr**3)

        if order >= 4:
            # T^(4)(0) = m^4 * (T_b - T_inf)
            d4 = (m**4) * delta_T
            approx += (d4 / 24.0) * (x_arr**4)

        return approx