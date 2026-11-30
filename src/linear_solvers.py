import time
import numpy as np
from src.model import HeatFinModel


class LinearSystemSolverSuite:
    """
    Workstream A: Discretization and Direct/Iterative Linear Solvers for 1D Fin ODE.
    Implements from scratch:
      - Gaussian Elimination with Partial Pivoting
      - Doolittle LU Factorization with Partial Pivoting
      - Jacobi Iteration
      - Gauss-Seidel & Successive Over-Relaxation (SOR)
    """

    def __init__(self, model: HeatFinModel):
        self.model = model

    def assemble_system(self, N: int):
        """
        Discretizes k_0 * A_c * d^2T/dx^2 - h * P * (T - T_inf) = 0 on N uniform nodes
        x_i = i * dx for i = 0, 1, ..., N-1, where dx = L / (N - 1).
        Boundary conditions:
          - Node 0 (Dirichlet): T_0 = T_b
          - Node N-1 (Insulated tip via ghost node T_N = T_{N-2}):
            2*T_{N-2} - (2 + m^2 * dx^2)*T_{N-1} = -m^2 * dx^2 * T_inf
        """
        dx = self.model.L / (N - 1)
        x = np.linspace(0.0, self.model.L, N)
        alpha = (self.model.m * dx) ** 2

        A = np.zeros((N, N), dtype=np.float64)
        b = np.zeros(N, dtype=np.float64)

        # Dirichlet boundary at x = 0
        A[0, 0] = 1.0
        b[0] = self.model.T_b

        # Interior nodes i = 1, ..., N-2
        for i in range(1, N - 1):
            A[i, i - 1] = 1.0
            A[i, i] = -(2.0 + alpha)
            A[i, i + 1] = 1.0
            b[i] = -alpha * self.model.T_inf

        # Insulated tip boundary at x = L using central-difference ghost node
        A[N - 1, N - 2] = 2.0
        A[N - 1, N - 1] = -(2.0 + alpha)
        b[N - 1] = -alpha * self.model.T_inf

        return x, A, b

    @staticmethod
    def _forward_substitution(L: np.ndarray, b: np.ndarray) -> np.ndarray:
        n = len(b)
        y = np.zeros(n, dtype=np.float64)
        for i in range(n):
            y[i] = b[i] - np.dot(L[i, :i], y[:i])
        return y

    @staticmethod
    def _backward_substitution(U: np.ndarray, y: np.ndarray) -> np.ndarray:
        n = len(y)
        x = np.zeros(n, dtype=np.float64)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i + 1 :], x[i + 1 :])) / U[i, i]
        return x

    def gaussian_elimination_pivoting(self, A: np.ndarray, b: np.ndarray):
        """Direct solver: Gaussian elimination with partial pivoting."""
        t_start = time.perf_counter()
        M = A.astype(np.float64).copy()
        rhs = b.astype(np.float64).copy()
        n = len(rhs)

        for k in range(n - 1):
            pivot_row = k + int(np.argmax(np.abs(M[k:, k])))
            if abs(M[pivot_row, k]) < 1e-15:
                raise ValueError("Matrix is singular or nearly singular.")
            if pivot_row != k:
                M[[k, pivot_row]] = M[[pivot_row, k]]
                rhs[[k, pivot_row]] = rhs[[pivot_row, k]]

            for i in range(k + 1, n):
                factor = M[i, k] / M[k, k]
                M[i, k:] -= factor * M[k, k:]
                rhs[i] -= factor * rhs[k]

        sol = self._backward_substitution(M, rhs)
        elapsed = time.perf_counter() - t_start
        return sol, elapsed

    def lu_factorization_solve(self, A: np.ndarray, b: np.ndarray):
        """Direct solver: PA = LU factorization with partial pivoting."""
        t_start = time.perf_counter()
        n = len(b)
        U = A.astype(np.float64).copy()
        L = np.eye(n, dtype=np.float64)
        P = np.eye(n, dtype=np.float64)

        for k in range(n - 1):
            pivot_row = k + int(np.argmax(np.abs(U[k:, k])))
            if abs(U[pivot_row, k]) < 1e-15:
                raise ValueError("Matrix is singular or nearly singular.")
            if pivot_row != k:
                U[[k, pivot_row]] = U[[pivot_row, k]]
                P[[k, pivot_row]] = P[[pivot_row, k]]
                if k > 0:
                    L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

            for i in range(k + 1, n):
                L[i, k] = U[i, k] / U[k, k]
                U[i, k:] -= L[i, k] * U[k, k:]

        Pb = P @ b.astype(np.float64)
        y = self._forward_substitution(L, Pb)
        sol = self._backward_substitution(U, y)
        elapsed = time.perf_counter() - t_start
        return sol, elapsed, (P, L, U)

    def jacobi(
        self, A: np.ndarray, b: np.ndarray, tol: float = 1e-12, max_iter: int = 50000
    ):
        """Iterative solver: Jacobi method tracking ||A*T - b||_2 per iteration."""
        t_start = time.perf_counter()
        n = len(b)
        T = np.full(n, self.model.T_inf, dtype=np.float64)
        T[0] = self.model.T_b
        D = np.diag(A)
        R = A - np.diagflat(D)

        residuals = []
        for it in range(1, max_iter + 1):
            T_new = (b - R @ T) / D
            res = float(np.linalg.norm(A @ T_new - b, ord=2))
            residuals.append(res)
            T = T_new
            if res < tol:
                break

        elapsed = time.perf_counter() - t_start
        return T, residuals, elapsed

    def sor(
        self,
        A: np.ndarray,
        b: np.ndarray,
        omega: float = 1.0,
        tol: float = 1e-12,
        max_iter: int = 50000,
    ):
        """
        Iterative solver: Gauss-Seidel (omega = 1.0) and
        Successive Over-Relaxation (SOR, omega != 1.0).
        """
        t_start = time.perf_counter()
        n = len(b)
        T = np.full(n, self.model.T_inf, dtype=np.float64)
        T[0] = self.model.T_b

        residuals = []
        for it in range(1, max_iter + 1):
            for i in range(n):
                sigma1 = np.dot(A[i, :i], T[:i])
                sigma2 = np.dot(A[i, i + 1 :], T[i + 1 :])
                T_gs = (b[i] - sigma1 - sigma2) / A[i, i]
                T[i] = (1.0 - omega) * T[i] + omega * T_gs

            res = float(np.linalg.norm(A @ T - b, ord=2))
            residuals.append(res)
            if res < tol:
                break

        elapsed = time.perf_counter() - t_start
        return T, residuals, elapsed