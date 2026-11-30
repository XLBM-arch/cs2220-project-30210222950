import numpy as np


class HeatFinModel:
    """
    1D Steady-State Rectangular Cooling Fin Model (PRJ-01).
    Assigned Student: Tran Huu Danh (ID: 30210222950)
    """

    def __init__(
        self,
        L: float = 0.08,
        t: float = 0.002,
        w: float = 0.05,
        T_b: float = 365.0,
        T_inf: float = 300.0,
        h: float = 65.0,
        k_0: float = 205.0,
        eps: float = 0.85,
        q_flux: float = 4800.0,
    ):
        # Assigned physical & geometric parameters
        self.L = L                  # Fin length [m]
        self.t = t                  # Fin thickness [m]
        self.w = w                  # Fin width [m]
        self.T_b = T_b              # Base temperature [K]
        self.T_inf = T_inf          # Ambient temperature [K]
        self.h = h                  # Convection coefficient [W/(m^2*K)]
        self.k_0 = k_0              # Reference thermal conductivity [W/(m*K)]
        self.eps = eps              # Surface emissivity [-]
        self.q_flux = q_flux        # Nominal surface heat flux [W/m^2]
        self.sigma = 5.670374e-8    # Stefan-Boltzmann constant [W/(m^2*K^4)]

        # Derived geometric & thermal properties
        self.A_c = self.t * self.w                  # Cross-sectional area [m^2]
        self.P = 2.0 * (self.t + self.w)            # Perimeter [m]
        self.m = np.sqrt((self.h * self.P) / (self.k_0 * self.A_c))

    def analytical_temperature(self, x: np.ndarray) -> np.ndarray:
        """
        Closed-form analytical temperature distribution T(x) for an insulated tip:
        T(x) = T_inf + (T_b - T_inf) * cosh(m * (L - x)) / cosh(m * L)
        """
        x_arr = np.asarray(x, dtype=np.float64)
        return self.T_inf + (self.T_b - self.T_inf) * (
            np.cosh(self.m * (self.L - x_arr)) / np.cosh(self.m * self.L)
        )

    def analytical_dT_dx(self, x: np.ndarray) -> np.ndarray:
        """
        Exact first derivative dT/dx of the analytical fin temperature profile:
        dT/dx = -m * (T_b - T_inf) * sinh(m * (L - x)) / cosh(m * L)
        """
        x_arr = np.asarray(x, dtype=np.float64)
        return -self.m * (self.T_b - self.T_inf) * (
            np.sinh(self.m * (self.L - x_arr)) / np.cosh(self.m * self.L)
        )

    def analytical_base_heat_rate(self) -> float:
        """
        Exact heat-transfer rate at the fin base (x = 0):
        q_base = -k_0 * A_c * (dT/dx)|_{x=0}
        """
        dT_dx_0 = float(self.analytical_dT_dx(np.array([0.0]))[0])
        return -self.k_0 * self.A_c * dT_dx_0

    def radiative_convective_residual(self, T: float, q_flux: float = None) -> float:
        """
        Nonlinear surface equilibrium function:
        f(T) = h*(T - T_inf) + eps*sigma*(T^4 - T_inf^4) - q'' = 0
        """
        q_val = self.q_flux if q_flux is None else q_flux
        return (
            self.h * (T - self.T_inf)
            + self.eps * self.sigma * (T**4 - self.T_inf**4)
            - q_val
        )

    def radiative_convective_derivative(self, T: float) -> float:
        """
        Analytical derivative f'(T) for Newton-Raphson solver:
        f'(T) = h + 4 * eps * sigma * T^3
        """
        return self.h + 4.0 * self.eps * self.sigma * (T**3)

    @staticmethod
    def reference_conductivity(T: np.ndarray) -> np.ndarray:
        """
        Reference thermophysical data k_ref(T) [W/(m*K)] over T in [250, 700] K:
        k_ref(T) = 156 * (300 / T)**1.35 + 8 * sin((T - 100) / 90)
        """
        T_arr = np.asarray(T, dtype=np.float64)
        return 156.0 * (300.0 / T_arr) ** 1.35 + 8.0 * np.sin((T_arr - 100.0) / 90.0)