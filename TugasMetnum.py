
# DEMONSTRASI PENYELESAIAN SISTEM PERSAMAAN NON-LINEAR (M06)
# NIM : 21120123140132  → NIMx = 32 mod 4 = 0

import math
import numpy as np
import time

# --------------------------------------------------------------
# Fungsi dan Jacobian
# --------------------------------------------------------------
def f(vec):
    x, y = vec
    return np.array([
        x**2 + x*y - 10,
        y + 3*x*y**2 - 57
    ])

def J(vec):
    x, y = vec
    return np.array([
        [2*x + y, x],
        [3*y**2, 1 + 6*x*y]
    ])

# --------------------------------------------------------------
# Fungsi iterasi g1A & g2A (dari modul M06)
# --------------------------------------------------------------
def g1A(x, y):
    """x_{r+1} = sqrt(10 - x*y)"""
    val = 10 - x*y
    if val < 0:
        return float('nan')
    return math.sqrt(val)

def g2A(x, y):
    """y_{r+1} = (-1 + sqrt(1 + 684*x)) / (6*x)"""
    if abs(x) < 1e-12:
        return float('nan')
    disc = 1 + 684*x
    if disc < 0:
        return float('nan')
    return (-1 + math.sqrt(disc)) / (6*x)

# --------------------------------------------------------------
# 1. Iterasi Titik Tetap (Jacobi)
# --------------------------------------------------------------
def fixed_point_jacobi(x0, y0, tol=1e-6, maxit=100):
    xr, yr = x0, y0
    print("Iterasi Titik Tetap (Jacobi) - g1A & g2A")
    print(f"{'r':>3} {'x':>12} {'y':>12} {'Δx':>12} {'Δy':>12}")
    for r in range(maxit):
        xn = g1A(xr, yr)
        yn = g2A(xr, yr)
        if math.isnan(xn) or math.isnan(yn):
            print("Divergen (NaN pada iterasi)", r)
            break
        dx, dy = abs(xn - xr), abs(yn - yr)
        print(f"{r:3d} {xn:12.6f} {yn:12.6f} {dx:12.6f} {dy:12.6f}")
        if dx < tol and dy < tol:
            print(f"Konvergen pada iterasi ke-{r}, akar: x={xn:.6f}, y={yn:.6f}")
            return xn, yn
        xr, yr = xn, yn
    print("Tidak konvergen (Jacobi).")
    return xr, yr

# --------------------------------------------------------------
# 2. Iterasi Titik Tetap (Seidel)
# --------------------------------------------------------------
def fixed_point_seidel(x0, y0, tol=1e-6, maxit=100):
    xr, yr = x0, y0
    print("\nIterasi Titik Tetap (Seidel) - g1A & g2A")
    print(f"{'r':>3} {'x':>12} {'y':>12} {'Δx':>12} {'Δy':>12}")
    for r in range(maxit):
        # gunakan x_{r+1} segera untuk menghitung y_{r+1}
        xn = g1A(xr, yr)
        yn = g2A(xn, yr)
        if math.isnan(xn) or math.isnan(yn):
            print("Divergen (NaN pada iterasi)", r)
            break
        dx, dy = abs(xn - xr), abs(yn - yr)
        print(f"{r:3d} {xn:12.6f} {yn:12.6f} {dx:12.6f} {dy:12.6f}")
        if dx < tol and dy < tol:
            print(f"Konvergen pada iterasi ke-{r}, akar: x={xn:.6f}, y={yn:.6f}")
            return xn, yn
        xr, yr = xn, yn
    print("Tidak konvergen (Seidel).")
    return xr, yr

# --------------------------------------------------------------
# 3. Newton-Raphson
# --------------------------------------------------------------
def newton_system(x0, y0, tol=1e-6, maxit=50):
    vec = np.array([x0, y0], dtype=float)
    print("\nMetode Newton-Raphson")
    print(f"{'r':>3} {'x':>12} {'y':>12} {'||Δ||∞':>12}")
    for r in range(maxit):
        Fx = f(vec)
        Jx = J(vec)
        delta = np.linalg.solve(Jx, Fx)
        vec_new = vec - delta
        print(f"{r:3d} {vec_new[0]:12.6f} {vec_new[1]:12.6f} {np.linalg.norm(delta, np.inf):12.6f}")
        if np.linalg.norm(delta, np.inf) < tol:
            print(f"Konvergen pada iterasi ke-{r}, akar: x={vec_new[0]:.6f}, y={vec_new[1]:.6f}")
            return vec_new
        vec = vec_new
    print("Tidak konvergen (Newton-Raphson).")
    return vec

# --------------------------------------------------------------
# 4. Metode Secant (Broyden)
# --------------------------------------------------------------
def broyden(x0, y0, tol=1e-6, maxit=100):
    x = np.array([x0, y0], dtype=float)
    B = J(x)
    fx = f(x)
    print("\nMetode Secant (Broyden)")
    print(f"{'r':>3} {'x':>12} {'y':>12} {'||f||∞':>12}")
    for r in range(maxit):
        s = np.linalg.solve(B, -fx)
        x_new = x + s
        fx_new = f(x_new)
        y = fx_new - fx
        B = B + np.outer((y - B @ s), s) / np.dot(s, s)
        print(f"{r:3d} {x_new[0]:12.6f} {x_new[1]:12.6f} {np.linalg.norm(fx_new, np.inf):12.6f}")
        if np.linalg.norm(s, np.inf) < tol:
            print(f"Konvergen pada iterasi ke-{r}, akar: x={x_new[0]:.6f}, y={x_new[1]:.6f}")
            return x_new
        x, fx = x_new, fx_new
    print("Tidak konvergen (Broyden).")
    return x

# --------------------------------------------------------------
# EKSEKUSI SEMUA METODE
# --------------------------------------------------------------
x0, y0 = 1.5, 3.5
tol = 1e-6

start = time.time()
xj, yj = fixed_point_jacobi(x0, y0, tol)
t_jac = time.time() - start

start = time.time()
xs, ys = fixed_point_seidel(x0, y0, tol)
t_sei = time.time() - start

start = time.time()
xn, yn = newton_system(x0, y0, tol)
t_new = time.time() - start

start = time.time()
xb, yb = broyden(x0, y0, tol)
t_sec = time.time() - start

# --------------------------------------------------------------
# RINGKASAN HASIL
# --------------------------------------------------------------
print("\n==================== HASIL AKHIR ====================")
print(f"{'Metode':<25}{'Akar (x,y)':<30}{'Waktu (s)':<15}")
print("-"*65)
print(f"{'Jacobi (g1A,g2A)':<25}{f'({xj:.6f}, {yj:.6f})':<30}{t_jac:<15.6f}")
print(f"{'Seidel (g1A,g2A)':<25}{f'({xs:.6f}, {ys:.6f})':<30}{t_sei:<15.6f}")
print(f"{'Newton-Raphson':<25}{f'({xn:.6f}, {yn:.6f})':<30}{t_new:<15.6f}")
print(f"{'Secant (Broyden)':<25}{f'({xb:.6f}, {yb:.6f})':<30}{t_sec:<15.6f}")
