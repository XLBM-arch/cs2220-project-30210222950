# CS 2220 Final Project (PRJ-01): Thermal Management & 1D Steady-State Heat Fin Optimization

- **Student:** Tran Huu Danh (`30210222950`)
- **Course:** CS 2220 — Numerical Methods in Computing (Troy University, Section A)
- **Repository:** https://github.com/XLBM-arch/cs2220-project-30210222950

## Overview
Reproducible, from-scratch Object-Oriented Python implementation solving four numerical computing workstreams for a 1D steady-state rectangular cooling fin ($L = 0.08\text{ m}$, $t = 0.002\text{ m}$, $w = 0.05\text{ m}$, $k_0 = 205\text{ W/(m}\cdot\text{K)}$, $h = 65\text{ W/(m}^2\cdot\text{K)}$, $T_b = 365\text{ K}$, $T_\infty = 300\text{ K}$).

## Repository Structure
- `src/model.py` — `HeatFinModel` physical parameters and analytical benchmarks
- `src/linear_solvers.py` — Workstream A: Gaussian Elimination (Pivoting), PA=LU, Jacobi, Gauss-Seidel, SOR
- `src/root_finders.py` — Workstream B: Bisection, Secant, Newton-Raphson & empirical order estimation
- `src/interpolation.py` — Workstream C: Lagrange & Newton divided-difference interpolation (Uniform vs. Chebyshev)
- `src/differentiation.py` — Workstream D: Finite-difference stencils, step-size U-curve sweep, Taylor series
- `notebooks/main_analysis.ipynb` — End-to-end reproducible execution notebook
- `data/` — Exported Pandas CSV summary tables
- `figures/` — 6 high-resolution (300 DPI) PNG plots + interactive Bokeh HTML dashboard
- `report/CS2220_PRJ01_Report_30210222950.docx` — Complete technical report

## How to Reproduce
1. `pip3 install -r requirements.txt`
2. `python3 -m nbconvert --to notebook --execute notebooks/main_analysis.ipynb --inplace`
