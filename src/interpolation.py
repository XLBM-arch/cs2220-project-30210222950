import numpy as np
from src.model import HeatFinModel


class PolynomialInterpolatorSuite:
    """
    Workstream C: Polynomial Interpolation & Runge's Phenomenon Analysis.
    Implements from scratch:
      - Lagrange Polynomial Interpolation
      - Newton Divided-Difference Interpolation
      - Uniform vs. Chebyshev Node Generators on [T_min, T_max]
    """

    def __init__(self, model: HeatFinModel, T_min: float = 250.0, T_max: float = 700.0):
        self.model = model
        self.T_min = T_min
        self.T_max = T_max

    def uniform_nodes(self, degree: int) -> np.ndarray:
        """Generates (degree + 1) equally spaced nodes on [T_min, T_max]."""
        return np.linspace(self.T_min, self.T_max, degree + 1)

    def chebyshev_nodes(self, degree: int) -> np.ndarray:
        """
        Generates (degree + 1) Chebyshev nodes mapped onto [T_min, T_max]:
        t_j = cos((2j + 1) * pi / (2n + 2)),  j = 0, ..., n
        T_j = 0.5*(T_min + T_max) + 0.5*(T_max - T_min)*t_j
        """
        n = degree
        j = np.arange(n + 1)
        t_cheb = np.cos((2.0 * j + 1.0) * np.pi / (2.0 * n + 2.0))
        nodes = 0.5 * (self.T_min + self.T_max) + 0.5 * (self.T_max - self.T_min) * t_cheb
        return np.sort(nodes)

    @staticmethod
    def lagrange_interpolate(x_nodes: np.ndarray, y_nodes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
        """Evaluates the Lagrange interpolating polynomial at points x_eval."""
        x_nodes = np.asarray(x_nodes, dtype=np.float64)
        y_nodes = np.asarray(y_nodes, dtype=np.float64)
        x_eval = np.asarray(x_eval, dtype=np.float64)

        n = len(x_nodes)
        P = np.zeros_like(x_eval, dtype=np.float64)
        for i in range(n):
            basis = np.ones_like(x_eval, dtype=np.float64)
            for j in range(n):
                if i != j:
                    basis *= (x_eval - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
            P += y_nodes[i] * basis
        return P

    @staticmethod
    def newton_divided_differences(x_nodes: np.ndarray, y_nodes: np.ndarray) -> np.ndarray:
        """Builds the divided difference table and returns top-row coefficients."""
        x_nodes = np.asarray(x_nodes, dtype=np.float64)
        n = len(x_nodes)
        table = np.zeros((n, n), dtype=np.float64)
        table[:, 0] = y_nodes

        for j in range(1, n):
            for i in range(n - j):
                table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / (
                    x_nodes[i + j] - x_nodes[i]
                )
        return table[0, :]

    def newton_interpolate(self, x_nodes: np.ndarray, y_nodes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
        """Evaluates the Newton divided-difference polynomial via nested Horner's scheme."""
        coeffs = self.newton_divided_differences(x_nodes, y_nodes)
        x_eval = np.asarray(x_eval, dtype=np.float64)
        n = len(coeffs)

        P = np.full_like(x_eval, coeffs[-1], dtype=np.float64)
        for k in range(n - 2, -1, -1):
            P = P * (x_eval - x_nodes[k]) + coeffs[k]
        return P

    def evaluate_case(self, degree: int, node_type: str = "uniform", n_eval: int = 1000):
        """Evaluates interpolation accuracy and returns dense grid predictions + error metrics."""
        if node_type == "uniform":
            nodes = self.uniform_nodes(degree)
        elif node_type == "chebyshev":
            nodes = self.chebyshev_nodes(degree)
        else:
            raise ValueError("node_type must be 'uniform' or 'chebyshev'")

        y_nodes = self.model.reference_conductivity(nodes)
        T_dense = np.linspace(self.T_min, self.T_max, n_eval)
        k_true = self.model.reference_conductivity(T_dense)

        k_lagrange = self.lagrange_interpolate(nodes, y_nodes, T_dense)
        k_newton = self.newton_interpolate(nodes, y_nodes, T_dense)

        err_abs = np.abs(k_true - k_newton)
        max_err = float(np.max(err_abs))
        rms_err = float(np.sqrt(np.mean(err_abs**2)))
        method_diff = float(np.max(np.abs(k_lagrange - k_newton)))

        return {
            "degree": degree,
            "node_type": node_type,
            "nodes": nodes,
            "y_nodes": y_nodes,
            "T_dense": T_dense,
            "k_true": k_true,
            "k_interp": k_newton,
            "max_error": max_err,
            "rms_error": rms_err,
            "lagrange_newton_diff": method_diff,
        }