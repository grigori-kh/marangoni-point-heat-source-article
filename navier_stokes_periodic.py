#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import multiprocessing

# There are too many scenarios in which the following block will not work, due to the fact that
# numpy's variables are loaded in Spyder with the kernel startup, long before first "import numpy"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
# The program uses some other workaround utilizing threadpoolctl

# There is another possible workaround: change ENV variables before launching Python kernel
# (Spyder in the example):
#
# You could run in bash:
# export OPENBLAS_NUM_THREADS=1
# export OMP_NUM_THREADS=1
# export MKL_NUM_THREADS=1
# spyder
# or whatever Python exection you have

# On remote Linux shell, forcing 'fork' was the only way found to make it work in parallel
try:
    multiprocessing.set_start_method('fork', force=True)
except RuntimeError:
    pass

def _physical_core_count_linux():
    try:
        with open('/proc/cpuinfo', 'r') as f:
            entries = f.read().split('\n\n')
        core_ids = set()
        for entry in entries:
            if 'core id' in entry:
                for line in entry.splitlines():
                    if line.strip().startswith('core id'):
                        core_id = line.split(':')[1].strip()
                        core_ids.add(core_id)
        if core_ids:
            return len(core_ids)
    except Exception:
        pass
    try:
        return len(os.sched_getaffinity(0)) // 2
    except Exception:
        return os.cpu_count() or 1

def threads(exe_threads=1):# Resolve number of threads. exe_threads=="CPU_THREADS" or exe_threads=="CPU_CORES" should resolve numbers too.
    if isinstance(exe_threads, str):
        if exe_threads.upper() == "CPU_THREADS":
            exe_threads = os.cpu_count() or 1
        elif exe_threads.upper() == "CPU_CORES":
            exe_threads = _physical_core_count_linux()
        else:
            raise ValueError(f"Invalid alias: {exe_threads}")
    if not isinstance(exe_threads, int) or exe_threads < 1:
        raise ValueError("exe_threads must be a positive integer or alias.")
    return exe_threads

CPU_PROCESSES = threads(exe_threads='CPU_CORES') #one working thread per each physical core
#%% BLAS info;
##This information might be misleading as it gives info on libs from when Spyder installer was built.
##if one modify Python Environment after that, using conda, libs info will still be old
# import numpy as np
# np.show_config()          # NumPy's BLAS info
# import scipy as sc
# sc.show_config()          # SciPy's BLAS info
# seek for "openblas" in output ^^ . Ordinary "blas" means slow reference lib
#%% Regulatory parameters of numerics
from config import (
    DEFAULT_EPSILON,        # A3 regularization: adds +I*EPSILON to the diagonal (1e-9; 1e-8 OK, 1e-7 distorts)
    DEFAULT_THRESHOLD,      # spurious-mode filter: min ratio of lower/upper coefficient energy
    DEFAULT_MATCH_TOL,      # tolerance for matching spectra between N and N+1
    DEFAULT_IMAG_TOL,       # |Im| below this is treated as real
    DEFAULT_ALPHA_VELOCITY, # exponential damping strength, velocity fields (U_r, U_theta, U_phi)
    DEFAULT_P_VELOCITY,     # exponential damping order, velocity fields
    DEFAULT_ALPHA_TEMP,     # exponential damping strength, temperature field (weaker)
    DEFAULT_P_TEMP,         # exponential damping order, temperature field
)
from modes import (
    basis_data,             # Chebyshev basis values + 1st-3rd derivs, shape (npts, N+1, 4); U_theta uses (1+x)*T_j
    smooth_eigvec,          # exponential spectral filter sigma_j = exp(-alpha*(j/N)^(2*p)) on the eigenvector coefficient block
    filter_eigenvalues,     # drops spurious modes: |lambda|<=median, |Re|,|Im|<=N, coefficient-decay ratio
    sort_and_truncate,      # filters, sorts by Re(lambda), normalizes to unit energy and fixes global phase
    match_spectra,          # keeps eigenvalues of set 1 that have a match in set 2 within tol
)
from analysis import (
    PLOT_LABELS,                 # plot labels by language ('English' / 'Russian')
    link_eigenvalues_hungarian,  # link eigenvalues across Ma steps into branches (Hungarian matching, dormancy)
    split_branches_on_step_gap,  # split a branch where consecutive Ma steps jump by more than max_step_gap
    format_symlog,               # symlog axis-tick label formatter
    plot_branch_with_colors,     # plot a branch, splitting real/complex segments with connectors
    plot_branch_segments,        # plot a branch as real (blue) / complex (purple) segments
    plot_coefficients,           # plot |c_j|^2 coefficient decay for the mode nearest target
    plot_eigenfunction,          # plot Re/Im of each field vs theta for the mode nearest target
)
#%%
# print("OPENBLAS_NUM_THREADS =", os.environ.get("OPENBLAS_NUM_THREADS"))
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from sympy.vector import CoordSys3D, gradient, divergence, Laplacian
from custom_display import custom_display, set_display_mode, DisplayMode

set_display_mode(DisplayMode.LATEX)
# Global display mode flag (IntEnum pseudonym)
# DisplayMode.NONE = 1 - no output
# DisplayMode.PPRINT = 2 - SymPy's pprint() - pseudographics
# DisplayMode.DISPLAY = 3 - display (rendered LaTeX in IPython; fallback to printed LaTeX otherwise)
# DisplayMode.LATEX = 4 - print LaTeX code
# DisplayMode.PRINT = 5 - standard print() (string representation)
#%%
m = sp.symbols('m', integer=True) #angular wavenumber

# 1. Spherical coordinate system (keep suffixed coordinates throughout)
Sphere = CoordSys3D('Sphere', transformation='spherical', variable_names=["r", "theta", "phi"])
r, theta, phi = Sphere.r, Sphere.theta, Sphere.phi   # these are the suffixed symbols (e.g. r_N)
t = sp.symbols('t')

# 2. Dependent variables (functions of r, theta, phi, t)
u_r     = sp.Function('u_r')(r, theta, phi, t)
u_theta = sp.Function('u_theta')(r, theta, phi, t)
u_phi   = sp.Function('u_phi')(r, theta, phi, t)
p       = sp.Function('p')(r, theta, phi, t)
T       = sp.Function('T')(r, theta, phi, t)

# Body force and heat source (will be set to zero)
g_r     = sp.Function('g_r')(r, theta, phi, t)
g_theta = sp.Function('g_theta')(r, theta, phi, t)
g_phi   = sp.Function('g_phi')(r, theta, phi, t)
Q       = sp.Function('Q')(r, theta, phi, t)

# Material properties
rho, c_p, χ, ν, Pr, H  = sp.symbols('rho c_p χ ν Pr H', positive=True)

# 3. Construct vector fields
V = u_r * Sphere.i + u_theta * Sphere.j + u_phi * Sphere.k          # velocity
g = g_r * Sphere.i + g_theta * Sphere.j + g_phi * Sphere.k          # body force

# 4. Compute terms of the momentum equation
dv_dt       = V.diff(t)
grad_p      = gradient(p, Sphere)
lap_V       = Laplacian(V).doit()
body_force  = rho * g

# 5. Extract components
dv_dt_r     = dv_dt.dot(Sphere.i)
dv_dt_theta = dv_dt.dot(Sphere.j)
dv_dt_phi   = dv_dt.dot(Sphere.k)

def convective_momentum_components(u_r, u_theta, u_phi, r, theta, phi):
    # Partial derivatives
    u_r_r         = u_r.diff(r)
    u_r_theta     = u_r.diff(theta)
    u_r_phi       = u_r.diff(phi)
    u_theta_r     = u_theta.diff(r)
    u_theta_theta = u_theta.diff(theta)
    u_theta_phi   = u_theta.diff(phi)
    u_phi_r       = u_phi.diff(r)
    u_phi_theta   = u_phi.diff(theta)
    u_phi_phi     = u_phi.diff(phi)
    # Convective + curvature terms
    conv_r = (   u_r * u_r_r + (u_theta / r) * u_r_theta
              + (u_phi / (r * sp.sin(theta))) * u_r_phi
              - (u_theta**2 + u_phi**2) / r              )
    conv_theta = (  u_r * u_theta_r + (u_phi / (r * sp.sin(theta))) * u_theta_phi
                    + (u_theta / r) * u_theta_theta + (u_r * u_theta) / r
                    - (u_phi**2 * sp.cos(theta) / (r * sp.sin(theta)))  )
    conv_phi = (   u_r * u_phi_r + (u_theta / r) * u_phi_theta
                 + (u_phi / (r * sp.sin(theta))) * u_phi_phi + (u_r * u_phi) / r
                 + (u_theta * u_phi * sp.cos(theta) / (r * sp.sin(theta)))       )
    return conv_r, conv_theta, conv_phi

conv_r, conv_theta, conv_phi = convective_momentum_components(u_r, u_theta, u_phi, r, theta, phi)

grad_p_r      = grad_p.dot(Sphere.i)
grad_p_theta  = grad_p.dot(Sphere.j)
grad_p_phi    = grad_p.dot(Sphere.k)
viscous_r     = ν*rho * lap_V.dot(Sphere.i)
viscous_theta = ν*rho * lap_V.dot(Sphere.j)
viscous_phi   = ν*rho * lap_V.dot(Sphere.k)
body_r        = body_force.dot(Sphere.i)
body_theta    = body_force.dot(Sphere.j)
body_phi      = body_force.dot(Sphere.k)

# 6. Assemble momentum equations (scalar form)
eq_r_raw   = (rho * (dv_dt_r + conv_r) + grad_p_r - viscous_r - body_r)
eq_theta_raw = (rho * (dv_dt_theta + conv_theta) + grad_p_theta - viscous_theta - body_theta)
eq_phi_raw = (rho * (dv_dt_phi + conv_phi) + grad_p_phi - viscous_phi - body_phi)

continuity_raw = divergence(V) # 7. Continuity equation

# 8. Thermal energy equation
dT_dt = T.diff(t) + gradient(T,Sphere).dot(V)
lap_T = Laplacian(T).doit()
thermal_raw = (dT_dt - χ * lap_T - Q / (rho * c_p) )

print("Continuity equation:");       custom_display(continuity_raw)
print("\nr‑momentum equation:");     custom_display(eq_r_raw)
print("\nθ‑momentum equation:");     custom_display(eq_theta_raw)
print("\nφ‑momentum equation:");     custom_display(eq_phi_raw)
print("\nThermal energy equation:"); custom_display(thermal_raw)

# 9. Define symbols and functions for the perturbation expansion
epsilon = sp.symbols('epsilon', real=True)
s = sp.symbols('s')
I = sp.I

# Base flow functions (θ only) – use the same theta symbol (suffixed)
Theta1 = sp.Function('Theta1')(theta)
Theta2 = sp.Function('Theta2')(theta)
Theta3 = sp.Function('Theta3')(theta)
Pi     = sp.Function('Pi')(theta)

# Perturbation amplitudes (r, θ) – use r and theta (suffixed)
U_r = sp.Function('U_r')(theta)
U_theta = sp.Function('U_theta')(theta)
U_phi = sp.Function('U_phi')(theta)
P = sp.Function('P')(theta)
tau = sp.Function('tau')(theta)

E = sp.exp(I * m * phi) # Exponential factor

# 10. Construct the full expressions for velocity, pressure, temperature;
# Includes asymptotics sp.sin(theta)**val for regularity at pole theta=0
# Includes perturbation radial part
u_r_exp = Theta1 / r + epsilon * E * sp.sin(theta)**m * r**s * U_r
u_theta_exp = Theta2 / r + epsilon * sp.sin(theta)**(m-1) * E * r**s * U_theta
u_phi_exp = epsilon * sp.sin(theta)**(m-1) * E * r**s * U_phi
p_exp = rho * Pi / r**2 + epsilon * sp.sin(theta)**m * E * r**(s-1) * rho * ν * P
T_exp = Theta3 / r + epsilon * sp.sin(theta)**m * E * H/ν * r**s * tau

g_zero = 0 # Set body force to zero
Q_zero = 0 # Set heat source to zero

# 11. Substitute expansions, expand, collect ε^1, and divide by exponential factor.
def linearize(expr):
    subs = {
        u_r: u_r_exp,
        u_theta: u_theta_exp,
        u_phi: u_phi_exp,
        p: p_exp,
        T: T_exp,
        g_r: g_zero,
        g_theta: g_zero,
        g_phi: g_zero,
        Q: Q_zero       }
    expr_sub = expr.subs(subs).doit()          # substitute and evaluate derivatives
    expr_exp = sp.expand(expr_sub)
    coeff_dict = sp.collect(expr_exp, epsilon, evaluate=False)
    lin_expr = coeff_dict[epsilon] if epsilon in coeff_dict else 0
    lin_expr = (lin_expr / E).simplify() # Divide by the common exponential factor (assuming nonzero)
    return lin_expr

lin_continuity = linearize(continuity_raw)
lin_eq_r       = linearize(eq_r_raw)
lin_eq_theta   = linearize(eq_theta_raw)
lin_eq_phi     = linearize(eq_phi_raw)
lin_thermal    = linearize(thermal_raw)

# 12. Replace suffixed coordinates with plain symbols for output
r_plain, theta_plain, phi_plain = sp.symbols('r theta phi')
subs_plain = {r: r_plain, theta: theta_plain, phi: phi_plain}

lin_continuity = lin_continuity.subs(subs_plain)
lin_eq_r       = lin_eq_r.subs(subs_plain)
lin_eq_theta   = lin_eq_theta.subs(subs_plain)
lin_eq_phi     = lin_eq_phi.subs(subs_plain)
lin_thermal    = lin_thermal.subs(subs_plain)

#%% 13. Output the linearized equations
print("\n\n" + "="*50 + "\nLinearized ODEs (coefficient of ε, after factoring out exp(i m φ)):\n" + "="*50)
print("Linearized continuity equation:");       custom_display(lin_continuity)
print("\nLinearized r‑momentum equation:");     custom_display(lin_eq_r)
print("\nLinearized θ‑momentum equation:");     custom_display(lin_eq_theta)
print("\nLinearized φ‑momentum equation:");     custom_display(lin_eq_phi)
print("\nLinearized thermal energy equation:"); custom_display(lin_thermal)

print("\n" + "-"*50 + "\nBoundary conditions at θ = π/2\n" + "-"*50)
bc_adiabatic = tau.diff(theta).subs(theta, sp.pi/2) # Adiabatic: ∂T/∂θ = 0  →  dτ/dθ = 0
print("1. Adiabatic: dτ/dθ = 0");                             custom_display(bc_adiabatic)
bc_nondef = U_theta.subs(theta, sp.pi/2) # Non-deformability: u_θ = 0  →  U_θ = 0
print("2. Non-deformability: U_θ = 0");                       custom_display(bc_nondef)
U_r_b = U_r.subs(theta, sp.pi/2)
U_theta_prime_b = U_theta.diff(theta).subs(theta, sp.pi/2)
P_b = P.subs(theta, sp.pi/2)
bc_normal = -P_b + 2*(U_theta_prime_b + U_r_b) # Normal stress balance: -P + 2 (U_θ' + U_r) = 0
print("3. Normal stress balance: -P + 2 (U_θ' + U_r) = 0");   custom_display(bc_normal)
U_r_prime_b = U_r.diff(theta).subs(theta, sp.pi/2)
tau_b = tau.subs(theta, sp.pi/2)
bc_tangential_r = U_r_prime_b - s * tau_b # Tangential stress (r-direction): dU_r/dθ = s τ  (from Marangoni effect, using H = ρ ν²/α)
print("4. Tangential stress (r‑direction): dU_r/dθ = s τ");   custom_display(bc_tangential_r)
U_phi_prime_b = U_phi.diff(theta).subs(theta, sp.pi/2)
bc_tangential_phi = U_phi_prime_b - I * m * tau_b # Tangential stress (φ-direction): dU_φ/dθ = i m τ
print("5. Tangential stress (φ‑direction): dU_φ/dθ = i m τ"); custom_display(bc_tangential_phi)

print("\n6. Integral condition (for m=0): constant heat flux through hemisphere") # Integral condition: constancy of heat flux through a hemisphere (for m=0)
integrand = ( Theta3 * U_r + Theta1 * (H/ν) * tau - χ * (H/ν) * s * tau) * sp.sin(theta)
integral_condition = sp.Integral(integrand, (theta, 0, sp.pi/2))
print("The integrand (must integrate to zero):");   custom_display(integrand)
print("i.e.");                                      custom_display(integral_condition)
print("For |m|>0 disregard this integral, it is automatically satisfied")

#%% Simplification
from sympy.simplify.fu import TR6, TR11

print("\n\n" + "="*50 + "\nSimplification...\n" + "="*50)
lin_continuity2, _ = sp.fraction(lin_continuity.cancel())
lin_eq_r2, _ = sp.fraction(lin_eq_r.cancel())
lin_eq_theta2, _ = sp.fraction(lin_eq_theta.cancel())
lin_eq_phi2, _ = sp.fraction(lin_eq_phi.cancel())
lin_thermal2, _ = sp.fraction(lin_thermal.cancel())

lin_continuity2 = sp.expand_mul(lin_continuity2/(r**(s-1)*sp.sin(theta)**(m-1))).subs(subs_plain)
lin_eq_r2 = sp.expand_mul(lin_eq_r2/rho/(r**(s-2)*sp.sin(theta)**(m))).subs(subs_plain)
lin_eq_theta2 = sp.expand_mul(lin_eq_theta2/rho/(r**(s-2)*sp.sin(theta)**(m+1))).subs(subs_plain)
lin_eq_phi2 = sp.expand_mul(lin_eq_phi2/rho/(r**(s-2)*sp.sin(theta)**(m+1))).subs(subs_plain)
lin_thermal2 = sp.expand_mul(lin_thermal2/(r**(s-2)*sp.sin(theta)**(m+2))).subs(subs_plain)

lin_continuity3 = sp.powsimp(lin_continuity2)
lin_eq_r3 = sp.powsimp(lin_eq_r2)
lin_eq_theta3 = sp.expand_mul(TR6(TR11(sp.powsimp(lin_eq_theta2))))
lin_eq_phi3 = sp.expand_mul(TR6(sp.powsimp(lin_eq_phi2)))
lin_thermal3 = TR11(sp.powsimp(lin_thermal2))/2

print("Linearized continuity equation:");                  custom_display(lin_continuity3)
print("Linearized r‑momentum equation:");                  custom_display(lin_eq_r3)
print("Linearized θ‑momentum equation:");                  custom_display(lin_eq_theta3)
print("Linearized φ‑momentum equation:");                  custom_display(lin_eq_phi3)
print("Linearized thermal energy equation:");              custom_display(lin_thermal3)
print("\n" + "-"*50 + "\nBoundary conditions at θ = π/2\n" + "-"*50)
print("Adiabatic BC (θ=π/2): dτ/dθ = 0");                  custom_display(bc_adiabatic)
print("Non-deformability BC (θ=π/2): U_θ = 0");            custom_display(bc_nondef)
print("Normal stress balance BC (θ=π/2):");                custom_display(bc_normal)
print("Tangential stress (r‑direction): dU_r/dθ = s τ");   custom_display(bc_tangential_r)
print("Tangential stress (φ‑direction): dU_φ/dθ = i m τ"); custom_display(bc_tangential_phi)

#%% Change of variable: θ → x = 2 cos θ - 1
print("\n\n" + "="*50 + "\nTransforming all equations and boundary conditions to variable x = 2 cos θ - 1\n" + "="*50)
x = sp.symbols('x', real=True) # new variable x = 2 cos θ - 1
theta_sym = theta_plain

# New versions for all functions dependent on θ. New versions shall depend on x
Theta1_x = sp.Function('Theta1_x')(x)
Theta2_x = sp.Function('Theta2_x')(x)
Theta3_x = sp.Function('Theta3_x')(x)
U_r_x    = sp.Function('U_r_x')(x)
U_theta_x= sp.Function('U_theta_x')(x)
U_phi_x  = sp.Function('U_phi_x')(x)
P_x      = sp.Function('P_x')(x)
tau_x    = sp.Function('tau_x')(x)
func_map = { # Map original function classes to new ones
    sp.Function('Theta1'): Theta1_x.func,
    sp.Function('Theta2'): Theta2_x.func,
    sp.Function('Theta3'): Theta3_x.func,
    sp.Function('U_r'):    U_r_x.func,
    sp.Function('U_theta'):U_theta_x.func,
    sp.Function('U_phi'):  U_phi_x.func,
    sp.Function('P'):      P_x.func,
    sp.Function('tau'):    tau_x.func,    }
# Trig function combos placeholders
sinθ       = sp.Function('sinθ')(x)       # sinθ(x)
sinθ2      = sp.Function('sinθ2')(x)      # sin²θ(x)
sinθ4      = sp.Function('sinθ4')(x)      # sin⁴θ(x)
sinθ6      = sp.Function('sinθ6')(x)      # sin⁶θ(x)
cosθ       = sp.Function('cosθ')(x)       # cosθ(x)
cosθ2      = sp.Function('cosθ2')(x)      # cos²θ(x)
cosθ_sinθ2 = sp.Function('cosθ_sinθ2')(x) # cosθ(x)*sin²θ(x)

def transform_to_x(expr): #Convert an expression in theta to an expression in x.
    expr = expr.subs({sp.sin(theta_sym)**2: sinθ2, sp.cos(theta_sym)**2: cosθ2}) # Replace trig squares
    expr = expr.subs({sp.sin(theta_sym): sinθ, sp.cos(theta_sym): cosθ}) # Replace single trig functions
    derivs = expr.atoms(sp.Derivative)# Replace derivatives
    subs_dict = {}
    for d in derivs: # Replace derivatives using chain rule:
        if d.variables == (theta_sym,): # First derivative with respect to theta
            f = d.expr
            if f.func in func_map:
                new_f = func_map[f.func](x)
                dx_dtheta = -2 * sinθ
                subs_dict[d] = dx_dtheta * sp.Derivative(new_f, x)
        elif d.variables == (theta_sym, theta_sym): # Second derivative with respect to theta
            f = d.expr
            if f.func in func_map:
                new_f = func_map[f.func](x)
                dx_dtheta = -2 * sinθ
                d2x_dtheta2 = -2 * cosθ
                subs_dict[d] = (dx_dtheta**2) * sp.Derivative(new_f, (x,2)) + d2x_dtheta2 * sp.Derivative(new_f, x)
    expr = expr.subs(subs_dict)
    for f in func_map: # Replace the original functions themselves with their x-versions
        expr = expr.replace(f(theta_sym), func_map[f](x))
    return expr

# Apply to the five linearized equations
lin_continuity_x = sp.expand_mul(transform_to_x(lin_continuity3))
lin_eq_r_x       = sp.expand_mul(transform_to_x(lin_eq_r3))
lin_eq_theta_x   = sp.expand_mul(transform_to_x(lin_eq_theta3))
lin_eq_phi_x     = sp.expand_mul(transform_to_x(lin_eq_phi3))
lin_thermal_x    = sp.expand_mul(transform_to_x(lin_thermal3))

print("\nTransformed equations in x (placeholders: sinθ, sinθ2, cosθ, cosθ2):")
print("\nContinuity:");       custom_display(lin_continuity_x)
print("\nr‑momentum:");       custom_display(lin_eq_r_x)
print("\nθ‑momentum:");       custom_display(lin_eq_theta_x)
print("\nφ‑momentum:");       custom_display(lin_eq_phi_x)
print("\nThermal energy:");   custom_display(lin_thermal_x)

print("\n" + "-"*50 + "\nBoundary conditions in x (evaluated at x = -1)\n" + "-"*50)
# Define the BCs using the x‑dependent functions. d/dθ = -2 sinθ d/dx ; x = -1: sinθ = 1
bc_adiabatic_x      = tau_x.diff(x)                            # adiabatic
bc_nondef_x         = U_theta_x                                # non‑deformability
bc_normal_x         = 2 * U_r_x - 4 * U_theta_x.diff(x) - P_x  # normal stress
bc_tangential_r_x   = 2 * U_r_x.diff(x) + s * tau_x            # tangential r
bc_tangential_phi_x = 2 * U_phi_x.diff(x) + I * m * tau_x      # tangential φ

# Evaluate at the boundary: substitute sinθ = 1
print("1. Adiabatic: dτ/dθ = 0  →");                            custom_display(sp.Eq(bc_adiabatic_x,0))
print("2. Non-deformability: U_θ = 0  →");                      custom_display(sp.Eq(bc_nondef_x,0))
print("3. Normal stress: 2(dU_θ/dθ + U_r) - P = 0  →");         custom_display(sp.Eq(bc_normal_x,0))
print("4. Tangential stress (r‑direction): dU_r/dθ = s τ  →");  custom_display(sp.Eq(bc_tangential_r_x,0))
print("5. Tangential stress (φ‑direction): dU_φ/dθ = i m τ  →");custom_display(sp.Eq(bc_tangential_phi_x,0))
print("\n(All derivatives are with respect to x and evaluated at x = -1; sinθ(x=-1)=1. )")

#%% Substitute base flow representations
print("\n\n" + "="*50 + "\nSubstituting base flow representations:")
print("  Theta1 = ν * F1(x)")
print("  Theta2 = ν * sinθ(x) * F2(x)")
print("  Theta3 = H * F3(x) \n" + "="*50)

# Define new base flow functions of x (placeholders)
F1 = sp.Function('F1')(x)
F2 = sp.Function('F2')(x)
F3 = sp.Function('F3')(x)
F4 = sp.Function('F4')(x)
F5 = sp.Function('F5')(x)
F6 = sp.Function('F6')(x)

subs_base = { # Substitutions for Theta1_x, Theta2_x, Theta3_x
    Theta1_x: ν * F1,
    Theta2_x: ν * sinθ * F2,
    Theta3_x: H * F3,       }
lin_continuity_x2   = lin_continuity_x.subs(subs_base)
lin_eq_r_x2         = lin_eq_r_x.subs(subs_base)
lin_eq_theta_x2     = lin_eq_theta_x.subs(subs_base)
lin_eq_phi_x2       = lin_eq_phi_x.subs(subs_base)
lin_thermal_x2      = lin_thermal_x.subs(subs_base)

print("\nContinuity:");           custom_display(lin_continuity_x2)
print("\nr‑momentum:");           custom_display(lin_eq_r_x2)
print("\nθ‑momentum:");           custom_display(lin_eq_theta_x2)
print("\nφ‑momentum:");           custom_display(lin_eq_phi_x2)
print("\nThermal energy:");       custom_display(lin_thermal_x2)
print("Boundary conditions remain as they were - no base flow terms are present in them")

#%% Simplification: factor ν and H, replace sin²θ
print("\n\n" + "="*50 + "\nSimplifying equations:")
print("  - Factor ν out of momentum equations")
print("  - Factor H out of thermal equation")
print("  - Replace sinθ(x)² with sinθ2(x) \n" + "="*50)

# Replace sinθ**2 with sinθ2 in all ODEs (already have base flow substitutions)
sin2_subs = {sinθ**2: sinθ2}
lin_continuity_x4   = lin_continuity_x2.subs(sin2_subs)
lin_eq_r_x3         = lin_eq_r_x2.subs(sin2_subs)
lin_eq_theta_x3     = lin_eq_theta_x2
lin_eq_theta_x3     = lin_eq_theta_x3.doit().subs(sin2_subs).expand().subs(sin2_subs)
lin_eq_phi_x3       = lin_eq_phi_x2.subs(sin2_subs)
lin_thermal_x3      = lin_thermal_x2.subs(sin2_subs)

# Function to factor ν out of derivatives (for momentum equations)
def cancel_nu_in_derivatives(expr):
    for d in expr.atoms(sp.Derivative):
        arg = d.expr
        if arg.has(ν) and arg.is_Mul and ν in arg.args:
            other_factors = [f for f in arg.args if f != ν]
            new_arg = sp.Mul(*other_factors)
            new_d = ν * sp.Derivative(new_arg, *d.variables)
            expr = expr.subs(d, new_d)
    return expr

lin_thermal_x4    = sp.simplify(lin_thermal_x3 / H) #Factor H out of thermal eqn.
# Factor ν out of momentum equations
lin_eq_r_nu       = sp.expand(lin_eq_r_x3 / ν)
lin_eq_r_nu       = cancel_nu_in_derivatives(lin_eq_r_nu)
lin_eq_r_x4       = sp.cancel(lin_eq_r_nu)
lin_eq_theta_nu   = sp.expand(lin_eq_theta_x3 / ν)
lin_eq_theta_nu   = cancel_nu_in_derivatives(lin_eq_theta_nu)
lin_eq_theta_x4   = sp.cancel(lin_eq_theta_nu)
lin_eq_phi_nu     = sp.expand(lin_eq_phi_x3 / ν)
lin_eq_phi_nu     = cancel_nu_in_derivatives(lin_eq_phi_nu)
lin_eq_phi_x4     = sp.cancel(lin_eq_phi_nu)

# Apply sin²θ replacement to boundary conditions
bc_adiabatic_x4        = bc_adiabatic_x.subs(sin2_subs)
bc_nondef_x4           = bc_nondef_x.subs(sin2_subs)
bc_normal_x4           = bc_normal_x.subs(sin2_subs)
bc_tangential_r_x4     = bc_tangential_r_x.subs(sin2_subs)
bc_tangential_phi_x4   = bc_tangential_phi_x.subs(sin2_subs)

# Print the simplified equations
print("\nSimplified equations (after factoring and sin²θ replacement):")
print("\nContinuity (no factoring applied):");  custom_display(lin_continuity_x4)
print("\nr‑momentum (divided by ν):");          custom_display(lin_eq_r_x4)
print("\nθ‑momentum (divided by ν):");          custom_display(lin_eq_theta_x4)
print("\nφ‑momentum (divided by ν):");          custom_display(lin_eq_phi_x4)
print("\nThermal energy (divided by H):");      custom_display(lin_thermal_x4)

print("\nBoundary conditions (x=-1) with sin²θ replaced:")
print("1. Adiabatic:");                         custom_display(bc_adiabatic_x4)
print("2. Non-deformability:");                 custom_display(bc_nondef_x4)
print("3. Normal stress:");                     custom_display(bc_normal_x4)
print("4. Tangential stress (r‑direction):");   custom_display(bc_tangential_r_x4)
print("5. Tangential stress (φ‑direction):");   custom_display(bc_tangential_phi_x4)

#%% Additional simplifications:: sinθ2² → sinθ4, and ν → χ·Pr (only applicable in thermal eq)
print("\n\n" + "="*50 + "\nAdditional simplifications:")
print("  - Replace sinθ2(x)² with sinθ4(x) in all ODEs")
print("  - In thermal equation: replace ν with χ·Pr and factor out χ \n" + "="*50)

sin4_subs = {sinθ2**2: sinθ4} # Substitution dictionary for sinθ2**2
lin_continuity_x5 = lin_continuity_x4.subs(sin4_subs)
lin_eq_r_x5       = lin_eq_r_x4.subs(sin4_subs)
lin_eq_theta_x5   = lin_eq_theta_x4.subs(sin4_subs).doit()
lin_eq_theta_x5   = sp.expand_mul(lin_eq_theta_x5)
lin_eq_phi_x5     = lin_eq_phi_x4.subs(sin4_subs)
lin_thermal_x5    = sp.cancel(lin_thermal_x4.subs(sin4_subs).subs(ν,χ*Pr) / χ) # In thermal equation: replace ν with χ·Pr and factor out χ

# Print the final equations
print("\nFinal ODEs with sinθ4 and (for thermal) χ factored out:")
print("\nContinuity:");                                        custom_display(lin_continuity_x5)
print("\nr‑momentum:");                                        custom_display(lin_eq_r_x5)
print("\nθ‑momentum:");                                        custom_display(lin_eq_theta_x5)
print("\nφ‑momentum:");                                        custom_display(lin_eq_phi_x5)
print("\nThermal energy (ν replaced by χ·Pr, divided by χ):");custom_display(lin_thermal_x5)
print("Boundary conditions remain as they were")

#%% Additional simplification: derivatives and trig identities
print("\n\n" + "="*50 + "\nAdditional simplifications:")
print("  - Introduce F4 = dF1/dx, F5 = dF2/dx, F6 = dF3/dx")
print("  - Replace sinθ * d(sinθ)/dx with -cosθ/2")
print("  - Introduce cosθ_sinθ2 = cosθ * sinθ2 \n" + "="*50)

# Function to apply simplifications to an expression
def simplify_theta_eq(expr):
    expr = expr.subs({ # Replace derivatives of F1, F2, F3
        sp.Derivative(F1, x): F4,
        sp.Derivative(F2, x): F5,
        sp.Derivative(F3, x): F6  })
    # Replace sinθ * Derivative(sinθ, x) with -cosθ/2. Iterate over additive terms
    terms = sp.Add.make_args(expr)
    new_terms = []
    for term in terms:
        if term.is_Mul: # Check if term contains sinθ and Derivative(sinθ, x)
            sinθ_factors = [f for f in term.args if f == sinθ]
            dsinθ_factors = [f for f in term.args if f.is_Derivative and f.args[0] == sinθ and f.variables == (x,)]
            if sinθ_factors and dsinθ_factors: # There is exactly one sinθ and one derivative in this term
                rest = term
                for f in sinθ_factors + dsinθ_factors: rest = rest / f
                new_term = rest * (-cosθ / 2)# Remove them and multiply the rest by -cosθ/2
                new_terms.append(new_term)
            else: new_terms.append(term)
        else: new_terms.append(term)
    expr = sp.Add(*new_terms)
    expr = expr.subs(cosθ * sinθ2, cosθ_sinθ2)
    return expr

# Apply to all equations (using the final versions from previous step)
lin_continuity_x6 = simplify_theta_eq(lin_continuity_x5)
lin_eq_r_x6       = simplify_theta_eq(lin_eq_r_x5)
lin_eq_theta_x6   = simplify_theta_eq(lin_eq_theta_x5)
lin_eq_phi_x6     = simplify_theta_eq(lin_eq_phi_x5)
lin_thermal_x6    = simplify_theta_eq(lin_thermal_x5)

print("\nContinuity:");                          custom_display(lin_continuity_x6)
print("\nr‑momentum:");                          custom_display(lin_eq_r_x6)
print("\nθ‑momentum:");                          custom_display(lin_eq_theta_x6)
print("\nφ‑momentum:");                          custom_display(lin_eq_phi_x6)
print("\nThermal energy:");                      custom_display(lin_thermal_x6)
print("\nBoundary conditions (x=-1) with sin²θ replaced:")
print("1. Adiabatic:");                          custom_display(bc_adiabatic_x4)
print("2. Non-deformability:");                  custom_display(bc_nondef_x4)
print("3. Normal stress:");                      custom_display(bc_normal_x4)
print("4. Tangential stress (r‑direction):");    custom_display(bc_tangential_r_x4)
print("5. Tangential stress (φ‑direction):");    custom_display(bc_tangential_phi_x4)

#%%
A, v = sp.symbols('A v', real=True)
v_expr = (x + 3)/2                     # v = (x+3)/2  <=>  x = 2v-3
lam = sp.sqrt(1 + A)                   # for A > -1
mu  = sp.sqrt(-(1 + A))                # for A < -1
phi = (mu/2) * sp.log(v)

# ---------- U(v, A) ----------
U_gt = (A/(2*v)) * (v**lam - 1) / ((1 + lam) - (1 - lam)*v**lam)
U_eq = -sp.log(v) / (4*v * (1 - sp.Rational(1,2)*sp.log(v)))
U_lt = (A/(2*v)) * sp.sin(phi) / (mu*sp.cos(phi) - sp.sin(phi))
U_pw = sp.Piecewise(  (U_gt, A > -1),  (U_eq, sp.Eq(A, -1)),  (U_lt, A < -1)  )
dU_dv = A/(4*v**2) - U_pw**2 # dU/dv (given by the differential equation)
d2U_dv2 = -A/(2*v**3) - 2*U_pw * dU_dv # d²U/dv² (differentiate dU/dv)

# ---------- F(v, A) ----------
F_gt = ((1 + lam)*v**((1 - lam)/2) - (1 - lam)*v**((1 + lam)/2)) / (2*lam)
F_eq = sp.sqrt(v) * (1 - sp.Rational(1,2)*sp.log(v))
F_lt = sp.sqrt(v) * (sp.cos(phi) - sp.sin(phi)/mu)
F_pw = sp.Piecewise(   (F_gt, A > -1),   (F_eq, sp.Eq(A, -1)),  (F_lt, A < -1)   )

# ---------- dF/dv (analytical derivatives) ----------
dF_gt = (A/(4*lam)) * (v**((lam - 1)/2) - v**(-(1 + lam)/2))
dF_eq = -sp.log(v) / (4*sp.sqrt(v))
dF_lt = A * sp.sin(phi) / (2*mu*sp.sqrt(v))
dF_dv_pw = sp.Piecewise(   (dF_gt, A > -1),   (dF_eq, sp.Eq(A, -1)),  (dF_lt, A < -1)   )

# F1 = 4*(1-v)*U + 2*v*(2-v)*dU_dv
F1_expr_v = 4*(1 - v)*U_pw + 2*v*(2 - v)*dU_dv
F1_expr = F1_expr_v.subs(v, v_expr)

# F2 = 2*U
F2_expr_v = 2*U_pw
F2_expr = F2_expr_v.subs(v, v_expr)

# F3 = A * F**(-2*Pr)
F3_expr_v = A * F_pw**(-2*Pr)
F3_expr = F3_expr_v.subs(v, v_expr)

# F4 = dF1/dx = -2U + 2(2-2v)U' + v(2-v)U''
F4_expr_v = -2*U_pw + 2*(2 - 2*v)*dU_dv + v*(2 - v)*d2U_dv2
F4_expr = F4_expr_v.subs(v, v_expr)

# F5 = dF2/dx = dU/dv
F5_expr_v = dU_dv
F5_expr = F5_expr_v.subs(v, v_expr)

# F6 = dF3/dx = -Pr * A * F**(-2*Pr-1) * dF/dv
F6_expr_v = -Pr * A * F_pw**(-2*Pr - 1) * dF_dv_pw
F6_expr = F6_expr_v.subs(v, v_expr)

# ---------- Trigonometric functions of θ in terms of x ----------
# Using: cosθ = v-1 = (x+1)/2, sinθ = sqrt((x+3)(1-x))/2
sinθ_expr = sp.sqrt((x+3)*(1-x))/2
sinθ2_expr = ((x+3)*(1-x))/4
sinθ4_expr = ((x+3)*(1-x))**2/16
sinθ6_expr = sinθ2_expr * sinθ4_expr
cosθ_expr = (x+1)/2
cosθ2_expr = (x+1)**2/4
cosθ_sinθ2_expr = (x+1)*(x+3)*(1-x)/8

# Numeric versions of base flow and trigonometric functions (for fast evaluation)
F1_num = sp.lambdify((x, A), F1_expr, modules='numpy')
F2_num = sp.lambdify((x, A), F2_expr, modules='numpy')
F3_num = sp.lambdify((x, A, Pr), F3_expr, modules='numpy')
F4_num = sp.lambdify((x, A), F4_expr, modules='numpy')
F5_num = sp.lambdify((x, A), F5_expr, modules='numpy')
F6_num = sp.lambdify((x, A, Pr), F6_expr, modules='numpy')
sinθ_num = sp.lambdify(x, sinθ_expr, modules='numpy')
sinθ2_num = sp.lambdify(x, sinθ2_expr, modules='numpy')
sinθ4_num = sp.lambdify(x, sinθ4_expr, modules='numpy')
sinθ6_num = sp.lambdify(x, sinθ6_expr, modules='numpy')
cosθ_num  = sp.lambdify(x, cosθ_expr, modules='numpy')
cosθ2_num  = sp.lambdify(x, cosθ2_expr, modules='numpy')
cosθ_sinθ2_num = sp.lambdify(x, cosθ_sinθ2_expr, modules='numpy')
#%% Pressure elimination
print("\n\n" + "="*50 + "\nEliminating pressure using φ‑momentum equation (m ≠ 0)\n" + "="*50)

# The five equations (already in final simplified form)
eq_cont  = lin_continuity_x6
eq_r     = lin_eq_r_x6
eq_theta = lin_eq_theta_x6
eq_phi   = lin_eq_phi_x6
eq_therm = lin_thermal_x6

# Solve φ‑momentum for P (assuming m ≠ 0, sinθ2 ≠ 0)
P_sol = sp.solve(eq_phi, P_x)[0]   # P_x is the pressure function

print("\nExpression for P(x) (from φ‑momentum):")
custom_display(sp.Eq(P_x, P_sol))

# Substitute into the other equations
eq_cont_noP  = eq_cont.subs(P_x, P_sol)
eq_r_noP     = eq_r.subs(P_x, P_sol)
eq_theta_noP = eq_theta.subs(P_x, P_sol)
eq_therm_noP = eq_therm.subs(P_x, P_sol)   # thermal eq contains no P, but keep for completeness

# The θ‑momentum also contains P'(x). Compute derivative of P_sol and substitute.
P_deriv = sp.diff(P_sol, x)
eq_theta_noP = eq_theta_noP.subs(sp.Derivative(P_x, x), P_deriv)

# Optional: simplify the results
eq_cont_noP  = sp.simplify(eq_cont_noP)
eq_r_noP     = sp.expand_mul(sp.simplify(m*eq_r_noP))
eq_theta_noP = sp.expand_mul(sp.simplify(sinθ2*eq_theta_noP)*m*sinθ2)
eq_theta_noP = eq_theta_noP.subs(cosθ_sinθ2,cosθ*sinθ2).subs(sinθ4,sinθ2*sinθ2)
eq_theta_noP = sp.cancel(eq_theta_noP/sinθ2)
eq_theta_noP = sp.expand_mul(eq_theta_noP.subs(cosθ**2,1-sinθ2))
eq_theta_noP = sp.cancel(eq_theta_noP/sinθ2)
eq_therm_noP = sp.simplify(eq_therm_noP)

print("\n" + "-"*50 + "\nNew system after eliminating P (m ≠ 0):\n" + "-"*50)
print("\nContinuity equation (no P):");            custom_display(eq_cont_noP)
print("\nr‑momentum equation (no P):");            custom_display(eq_r_noP)
print("\nθ‑momentum equation (no P):");            custom_display(eq_theta_noP)
print("\nThermal energy equation (unchanged):");   custom_display(eq_therm_noP)

#%% Boundary conditions at x = -1 (after pressure elimination)
print("\n" + "="*50 + "\nBoundary conditions at x = -1 (algebraic constraints)\n" + "="*50)

# Original BC expressions (without substitution of x)
bc_adiabatic_expr   = bc_adiabatic_x4          # dτ/dx
bc_nondef_expr      = bc_nondef_x4             # U_θ
bc_normal_expr      = bc_normal_x4             # -P + 2U_r - 4 dU_θ/dx
bc_tang_r_expr      = bc_tangential_r_x4       # s τ + 2 dU_r/dx
bc_tang_phi_expr    = bc_tangential_phi_x4     # i m τ + 2 dU_phi/dx

bc_normal_with_P = bc_normal_expr.subs(P_x, P_sol) # For normal stress, substitute the expression for P from φ‑momentum

# Explicit expressions for the trigonometric placeholders in terms of x (These were defined
# earlier in the code; we reuse them here.)
trig_explicit = {
    sinθ: sinθ_expr,
    sinθ2: sinθ2_expr,
    sinθ4: sinθ4_expr,
    sinθ6: sinθ6_expr,
    cosθ: cosθ_expr,
    cosθ2: cosθ2_expr,
    cosθ_sinθ2: cosθ_sinθ2_expr     }
# Original BC expressions (before substitution of x)
bc_adiabatic_expr   = bc_adiabatic_x4
bc_nondef_expr      = bc_nondef_x4
bc_normal_expr      = bc_normal_x4.subs(P_x, P_sol)   # pressure already eliminated
bc_tang_r_expr      = bc_tangential_r_x4
bc_tang_phi_expr    = bc_tangential_phi_x4

# Replace trigonometric placeholders with x‑dependent formulas, evaluate at x = -1, simplify
def bc_at_m1(expr):
    expr_trig = expr.subs(trig_explicit).doit()          # apply explicit formulas
    expr_at_m1 = expr_trig.subs(x, -1).simplify()
    num, den = sp.fraction(expr_at_m1) #If the result is a fraction, keep only the numerator (eq. = 0)
    if den != 1: expr_at_m1 = num
    return expr_at_m1

bc_adiabatic   = bc_at_m1(bc_adiabatic_expr)
bc_nondef      = bc_at_m1(bc_nondef_expr)
bc_normal      = bc_at_m1(bc_normal_expr)
bc_normal      = sp.expand_mul(bc_normal)
bc_tang_r      = bc_at_m1(bc_tang_r_expr)
bc_tang_phi    = bc_at_m1(bc_tang_phi_expr)

# Print the final algebraic boundary conditions
print("1. Adiabatic:");                                  custom_display(sp.Eq(bc_adiabatic, 0))
print("2. Non‑deformability:");                          custom_display(sp.Eq(bc_nondef, 0))
print("3. Normal stress (after pressure elimination):"); custom_display(sp.Eq(bc_normal, 0))
print("4. Tangential stress (r‑direction):");            custom_display(sp.Eq(bc_tang_r, 0))
print("5. Tangential stress (φ‑direction):");            custom_display(sp.Eq(bc_tang_phi, 0))

print("\nNotes:")
print("  - All unknowns (U_r, U_θ, U_φ, τ) and their derivatives are evaluated at x = -1.")
print("  - Derivatives appear as Subs(Derivative(...), x, -1), which will become algebraic quantities in the collocation system.")
print("  - The base flow functions F1, F2, … are evaluated at x = -1 (known numbers).")
#%% Simplify θ‑momentum by substituting derivatives of known functions
print("\n" + "="*50 + "\nSimplifying equations by substituting derivatives of sinθ2, cosθ, etc.\n" + "="*50)

# Define the derivative objects that appear in the equations
d_sinθ2      = sp.Derivative(sinθ2, x)
d_cosθ       = sp.Derivative(cosθ, x)
d_cosθ_sinθ2 = sp.Derivative(cosθ * sinθ2, x)
d_sinθ2_sq   = sp.Derivative(sinθ2**2, x)

# Substitution rules (from the chain rule for the mapping x = 2 cosθ - 1)
subs_deriv = {
    d_sinθ2:      -cosθ,                        # d(sin²θ)/dx = -cosθ
    d_cosθ:       sp.Rational(1,2),             # d(cosθ)/dx = 1/2
    d_cosθ_sinθ2: sinθ2/2 - cosθ2,              # d(cosθ·sin²θ)/dx = sin²θ/2 - cos²θ
    d_sinθ2_sq:   -2 * cosθ_sinθ2,              # d(sin⁴θ)/dx = -2 cosθ·sin²θ
    sp.Derivative(F1, x): F4,                   # F1' = F4
    sp.Derivative(F2, x): F5,                   # F2' = F5
    sp.Derivative(F3, x): F6,  }                # F3' = F6
# Apply to all equations
eq_cont_simple  = eq_cont_noP.subs(subs_deriv).doit()
eq_cont_simple  = sp.expand(eq_cont_simple)
eq_r_simple     = eq_r_noP.subs(subs_deriv).doit()
eq_r_simple     = sp.expand(eq_r_simple)
eq_theta_simple = eq_theta_noP.subs(subs_deriv).doit()
eq_theta_simple = sp.expand(eq_theta_simple)
eq_therm_simple = eq_therm_noP.subs(subs_deriv).doit()
eq_therm_simple = sp.expand(eq_therm_simple)


# ------------------------------------------------------------------------
# Parse ODEs and BCs into term lists
# ------------------------------------------------------------------------
# Mapping from function class to index
unknown_classes = [U_r_x.func, U_theta_x.func, U_phi_x.func, tau_x.func]
class_to_idx = {cls: i for i, cls in enumerate(unknown_classes)}
def parse_linear_expr(expr):
    """
    expr: a SymPy expression that is linear in the unknowns and their derivatives, and polynomial in s.
    Returns list of tuples (s_pow, var_idx, deriv_order, coeff_expr) where s_pow is 0,1,2,3 (int), coeff_expr contains no unknowns.
    """
    terms = []
    expr = sp.expand(expr)
    s_dict = sp.collect(expr, s, evaluate=False)
    for s_pow_sym, subexpr in s_dict.items():
        if subexpr == 0:  continue
        # Determine integer power
        if s_pow_sym == 1:       p = 0
        elif s_pow_sym == s:     p = 1
        elif s_pow_sym == s**2:  p = 2
        elif s_pow_sym == s**3:  p = 3
        else:  continue   # ignore higher powers (should not occur)
        # subexpr is a sum of terms
        for term in sp.Add.make_args(subexpr):
            derivs = [d for d in term.atoms(sp.Derivative) if d.expr.func in unknown_classes]
            if len(derivs) == 1:
                d = derivs[0]
                var = d.expr
                var_idx = class_to_idx[var.func]
                order = len(d.variables)
                coeff = term / d
                coeff = sp.simplify(coeff)
                terms.append((p, var_idx, order, coeff))
            elif len(derivs) == 0:
                unknowns_in_term = [f for f in term.atoms(sp.Function) if f.func in unknown_classes]
                if len(unknowns_in_term) == 1:
                    var = unknowns_in_term[0]
                    var_idx = class_to_idx[var.func]
                    order = 0
                    coeff = term / var
                    coeff = sp.simplify(coeff)
                    terms.append((p, var_idx, order, coeff))
                else:
                    raise ValueError(
                        f"Term with no derivative must contain exactly one unknown, "
                        f"got {len(unknowns_in_term)}: {term}"
                    )
            else:
                raise ValueError(
                    f"Term contains multiple derivatives of unknowns, "
                    f"unsupported by linear parser: {term}"
                )
    return terms

# Parse the four ODEs (make sure they are the final versions)
ode_cont_terms   = parse_linear_expr(eq_cont_simple)
ode_r_terms      = parse_linear_expr(eq_r_simple)
ode_theta_terms  = parse_linear_expr(eq_theta_simple)
ode_therm_terms  = parse_linear_expr(eq_therm_simple)

# Parse boundary conditions (evaluated at x=-1, but we keep symbolic form for parsing)
bc_normal_terms  = parse_linear_expr(bc_normal_with_P)   # already contains P eliminated
bc_tang_r_terms  = parse_linear_expr(bc_tangential_r_x4)
bc_tang_phi_terms= parse_linear_expr(bc_tangential_phi_x4)
bc_adiabatic_terms = parse_linear_expr(bc_adiabatic_x4) # Parse the adiabatic BC

# ------------------------------------------------------------------------
# Lambdify all unique coefficient expressions for fast evaluation
# ------------------------------------------------------------------------
# Collect all coeff_expr from all term lists
all_coeffs = set()
for lst in [ode_cont_terms, ode_r_terms, ode_theta_terms, ode_therm_terms,
            bc_normal_terms, bc_tang_r_terms, bc_tang_phi_terms, bc_adiabatic_terms]:
    for (p, vi, ordr, coeff) in lst:    all_coeffs.add(coeff)

# Create symbols for the known functions and parameters
F1s, F2s, F3s, F4s, F5s, F6s = sp.symbols('F1 F2 F3 F4 F5 F6')
sinθ2s, sinθ4s, sinθ6s, cosθs, cosθ2s, cosθ_sinθ2s = sp.symbols('sinθ2 sinθ4 sinθ6 cosθ cosθ2 cosθ_sinθ2')
Pr_sym = sp.symbols('Pr')
m_sym  = sp.symbols('m')

def replace_func_calls(expr):
    subs = {
        F1: F1s,
        F2: F2s,
        F3: F3s,
        F4: F4s,
        F5: F5s,
        F6: F6s,
        sinθ2: sinθ2s,
        sinθ4: sinθ4s,
        sinθ6: sinθ6s,
        cosθ: cosθs,
        cosθ2: cosθ2s,
        cosθ_sinθ2: cosθ_sinθ2s,
        Pr: Pr_sym    }
    return expr.subs(subs)

coeff_funcs = {}
for coeff in all_coeffs:
    coeff_sym = replace_func_calls(coeff)
    func = sp.lambdify((x, A, Pr_sym, m_sym, F1s, F2s, F3s, F4s, F5s, F6s,
                        sinθ2s, sinθ4s, sinθ6s, cosθs, cosθ2s, cosθ_sinθ2s),
                        coeff_sym, modules='numpy')
    coeff_funcs[coeff] = func
#%% save_eigenvalues()
def save_eigenvalues(filename, eigvals, sort_by='real'):#Save eigenvalues to a text file
    eigvals = np.asarray(eigvals)
    if     sort_by == 'real':  idx = np.argsort(eigvals.real) #sort by real part
    elif   sort_by == 'imag':  idx = np.argsort(eigvals.imag) #OR sort by imag part
    else:  raise ValueError("sort_by must be 'real' or 'imag'")
    sorted_vals = eigvals[idx]
    with open(filename, 'w') as f:
        f.write("# Eigenvalues (real, imag)\n")
        for val in sorted_vals:   f.write(f"{val.real: .8e} {val.imag: .8e}\n")
    print(f"Saved {len(eigvals)} eigenvalues to {filename}")
# save_eigenvalues('eigenvalues.txt', eigvals)
#%% save_eigenvalues_with_ratio()
def save_eigenvalues_with_ratio(filename, eigvals, eigvecs, sort_by='real'):
    """
    Save eigenvalues and coefficient energy ratios to a text file.

    Columns: real, imag, ratio_U_r, ratio_U_theta, ratio_U_phi, ratio_tau
    Sorted by real part (default) or imaginary part.

    Parameters
    ----------
    filename : str
        Output file name.
    eigvals : (n_evals,) complex ndarray
        Finite eigenvalues.
    eigvecs : (3M, n_evals) complex ndarray
        Corresponding eigenvectors (from linearisation).
    sort_by : str, optional
        'real' or 'imag'.
    """
    n_evals = len(eigvals)
    if n_evals == 0:  print("No eigenvalues to save.");  return

    # Recover N from eigenvector size
    M_total = eigvecs.shape[0]
    M_coeff = M_total // 3                     # number of coefficients (4*(N+1))
    N = M_coeff // 4 - 1                       # number of basis functions per variable
    L = N + 1                                  # coefficients per field
    mid = (L + 1) // 2                         # number of lower modes (ceil)

    slices = [# Precompute slices for each field (U_r, U_theta, U_phi, tau respectively)
        slice(0, L),
        slice(L, 2*L),
        slice(2*L, 3*L),
        slice(3*L, 4*L)      ]

    ratios = np.zeros((n_evals, 4))# Prepare array for ratios
    for i in range(n_evals):
        c = eigvecs[:M_coeff, i]                # coefficient vector
        for j, slc in enumerate(slices):
            coeffs = c[slc]
            lower = coeffs[:mid]
            upper = coeffs[mid:]
            lower_norm = np.sum(np.abs(lower)**2)
            upper_norm = np.sum(np.abs(upper)**2)
            ratio = lower_norm / upper_norm if upper_norm > 1e-30 else 1e30
            ratios[i, j] = ratio

    # Sort by chosen column
    if   sort_by == 'real':  idx = np.argsort(eigvals.real)
    elif sort_by == 'imag':  idx = np.argsort(eigvals.imag)
    else:                    raise ValueError("sort_by must be 'real' or 'imag'")

    with open(filename, 'w') as f:
        f.write("# real  imag  ratio_U_r  ratio_U_theta  ratio_U_phi  ratio_tau\n")
        for i in idx:
            ev = eigvals[i]
            line = f"{ev.real: .8e} {ev.imag: .8e}"
            for r in ratios[i]:    line += f" {r: .4e}"
            f.write(line + "\n")
    print(f"Saved {n_evals} eigenvalues (with coefficient ratios) to {filename}")
# save_eigenvalues_with_ratio('eigenvalues_ratios.txt', eigvals, eigvecs)
#%%

# 1. Symbolic variables: v positive, A real (can be negative), P positive
# v = sp.symbols('v', real=True, positive=True)
# A = sp.symbols('A', real=True)
# P = sp.symbols('P', real=True, positive=True)

# =================================================================
# 2. Symbolic definitions of F(v,A) and U(v,A) using Piecewise
# =================================================================
λ = sp.sqrt(1 + A)       # used for A > -1
μ = sp.sqrt(-(1 + A))    # used for A < -1

F_expr = sp.Piecewise(
    (   ((1 + λ) * v**((1 - λ)/2) - (1 - λ) * v**((1 + λ)/2)) / (2 * λ),   A > -1       ),
    (   sp.sqrt(v) * (1 - sp.log(v)/2),                                    sp.Eq(A, -1) ), # A == -1
    (   sp.sqrt(v) * (sp.cos(μ*sp.log(v)/2) - sp.sin(μ*sp.log(v)/2) / μ),  A < -1       )   )
U_expr = sp.Piecewise(
    (   (A/(2*v)) * (v**λ - 1) / ((1 + λ) - (1 - λ) * v**λ),           A > -1       ),
    (   -sp.log(v) / (4 * v * (1 - sp.log(v)/2)),                          sp.Eq(A, -1) ), # A == -1
    (   (A/(2*v)) * sp.sin(μ*sp.log(v)/2) / (μ * sp.cos(μ*sp.log(v)/2) - sp.sin(μ*sp.log(v)/2)), A < -1   )  )

# Create separate lambdified functions for each branch
branches_F = F_expr.args      # list of (expr, cond)
branches_U = U_expr.args

F_funcs = []
U_funcs = []
for (f_expr, cond), (u_expr, _) in zip(branches_F, branches_U):
    F_funcs.append(sp.lambdify((v, A), f_expr, modules='numpy'))
    U_funcs.append(sp.lambdify((v, A), u_expr, modules='numpy'))

import mpmath as mp
# Create mpmath‑compatible lambdified functions for F and U (do this once, at module level,
# next to the existing numpy versions)
F_mp_funcs = []
U_mp_funcs = []
for (f_expr, cond), (u_expr, _) in zip(branches_F, branches_U):
    F_mp_funcs.append(sp.lambdify((v, A), f_expr, modules='mpmath'))
    U_mp_funcs.append(sp.lambdify((v, A), u_expr, modules='mpmath'))

def integrand_safe(v_val, A_val, P_val): #Integrand function for fast numerical integration using scipy.quad
    if A_val > -1:     idx = 0
    elif A_val < -1:   idx = 2
    else:              idx = 1 # if A_val == -1
    F_val = F_funcs[idx](v_val, A_val)
    U_val = U_funcs[idx](v_val, A_val)
    return ( A_val * P_val * F_val ** (-2*P_val) * ( 1 - A_val*P_val/2 + A_val*P_val/v_val - 2*P_val*v_val*(2 - v_val) * U_val**2  + 4*P_val*(1 - v_val) * U_val ) )
def integrand_safe_mp(v, A, P): #mpmath version of integrand_safe — works with mp.mpf numbers for extended prec..
    if A > -1:     idx = 0
    elif A < -1:   idx = 2
    else:          idx = 1 # if A_val == -1
    F = F_mp_funcs[idx](v, A)
    U = U_mp_funcs[idx](v, A)
    return ((1 - A*P/2 + A*P/v  - 2*P*v*(2-v)* U**2 + 4*P*(1-v)*U) * A*P*F**(-2*P) )

from scipy.integrate import quad
def compute_integral_Fvar(A_val, P_val): #compute integral connecting Ma=integral(integrand(A),v=1..2), including extended prec. case
    if (A_val < -1) or (P_val>100): # arbitrary‑precision path for A ≤ -1
        mp.mp.dps = 30   # 30 digits is more than enough
        A_mp = mp.mpf(A_val)
        P_mp = mp.mpf(P_val)
        result = mp.quad(lambda v: integrand_safe_mp(v, A_mp, P_mp), [1, 2])
        return float(result)
    else:
        res, _ = quad(integrand_safe, 1, 2, args=(A_val, P_val)) # fast double‑precision path, always safe
        return res

#%% find_a() - Root-finding: A(Ma, Pr)
from scipy.optimize import brentq
def find_a(Ma, Pr, tol=1e-12, maxiter=100):
    """
    Solve A from Ma = compute_integral(A, Pr) using Brent's method.

    Parameters
    ----------
    Ma : float
        Marangoni number.
    Pr : float
        Prandtl number.
    tol : float, optional
        Tolerance for the root.
    maxiter : int, optional
        Maximum number of iterations.

    Returns
    -------
    A : float
        The solution A such that compute_integral(A, Pr) = Ma.
    """
    if Ma == 0.0: return 0.0
    A_min = -15.3455          # lower bound from problem statement
    A_max = 1e6               # safe upper bound

    def g(A):   # Define the function whose root we want
        return compute_integral_Fvar(A, Pr) - Ma

    if Ma > 0: # bracket: left=0 (g<0), right = Ma/Pr (g>0 because cubic term > 0)
        right = Ma / Pr
        if right < 1e-12:   right = 1e-12
        if right > A_max:   return Ma / Pr      # fallback linear approximation
        left = 0.0
        g_left = -Ma
        g_right = g(right)
        if g_right <= 0:  # In case of numerical issues, expand right if needed
            while g_right <= 0 and right < A_max:   right *= 2;   g_right = g(right)
            if g_right <= 0:   return Ma / Pr
    else:   # Ma < 0
        # bracket: left = max(A_min+eps, Ma/Pr) (g<0), right = 0 (g>0)
        left = Ma / Pr
        if left < A_min:   left = A_min + 1e-12
        right = 0.0
        g_left = g(left)
        g_right = -Ma
        if g_left >= 0: # need more negative left
            while g_left >= 0 and left > A_min + 1e-8:
                left = left * 2     # makes it more negative
                if left < A_min + 1e-8:   left = A_min + 1e-8;    break
                g_left = g(left)
            if g_left >= 0:  return left   # fallback

    try:
        root = brentq(g, left, right, xtol=tol, maxiter=maxiter) # Use Brent's method
    except ValueError:
        root = Ma / Pr # Fallback to linear approximation
    return root
#%%
# ---------- mpmath versions of the base‑flow functions ----------
# recreate lambdified functions with modules='mpmath'
F1_mp = sp.lambdify((x, A), F1_expr, modules='mpmath')
F2_mp = sp.lambdify((x, A), F2_expr, modules='mpmath')
F3_mp = sp.lambdify((x, A, Pr), F3_expr, modules='mpmath')
F4_mp = sp.lambdify((x, A), F4_expr, modules='mpmath')
F5_mp = sp.lambdify((x, A), F5_expr, modules='mpmath')
F6_mp = sp.lambdify((x, A, Pr), F6_expr, modules='mpmath')

sinθ_mp  = sp.lambdify(x, sinθ_expr, modules='mpmath')
sinθ2_mp = sp.lambdify(x, sinθ2_expr, modules='mpmath')
sinθ4_mp = sp.lambdify(x, sinθ4_expr, modules='mpmath')
sinθ6_mp = sp.lambdify(x, sinθ6_expr, modules='mpmath')
cosθ_mp  = sp.lambdify(x, cosθ_expr, modules='mpmath')
cosθ2_mp = sp.lambdify(x, cosθ2_expr, modules='mpmath')
cosθ_sinθ2_mp = sp.lambdify(x, cosθ_sinθ2_expr, modules='mpmath')

def eval_funcs_mp(x_vals, A_mp, Pr_mp):
    # Evaluate all required base‑flow and trigonometric functions at collocation points using
    # mpmath, returning lists of mp.mpf.
    out = {}
    out['F1'] = [F1_mp(xi, A_mp) for xi in x_vals]
    out['F2'] = [F2_mp(xi, A_mp) for xi in x_vals]
    out['F3'] = [F3_mp(xi, A_mp, Pr_mp) for xi in x_vals]
    out['F4'] = [F4_mp(xi, A_mp) for xi in x_vals]
    out['F5'] = [F5_mp(xi, A_mp) for xi in x_vals]
    out['F6'] = [F6_mp(xi, A_mp, Pr_mp) for xi in x_vals]
    out['sinθ2'] = [sinθ2_mp(xi) for xi in x_vals]
    out['sinθ4'] = [sinθ4_mp(xi) for xi in x_vals]
    out['sinθ6'] = [sinθ6_mp(xi) for xi in x_vals]
    out['cosθ']  = [cosθ_mp(xi) for xi in x_vals]
    out['cosθ2'] = [cosθ2_mp(xi) for xi in x_vals]
    out['cosθ_sinθ2'] = [cosθ_sinθ2_mp(xi) for xi in x_vals]
    return out

# ------------------------------------------------------------------
# Mpmath versions of the coefficient functions (for use in add_terms_mp)
# ------------------------------------------------------------------
# We need a dictionary coeff_funcs_mp similar to coeff_funcs.
# Build it by lambdifying each symbolic coefficient with modules='mpmath'.
coeff_funcs_mp = {}
for coeff in all_coeffs:
    coeff_sym = replace_func_calls(coeff)          # same symbolic expression
    func = sp.lambdify((x, A, Pr_sym, m_sym, F1s, F2s, F3s, F4s, F5s, F6s,
                        sinθ2s, sinθ4s, sinθ6s, cosθs, cosθ2s, cosθ_sinθ2s),
                        coeff_sym, modules='mpmath')
    coeff_funcs_mp[coeff] = func

# Mpmath matrix assembly (used when A is large)
#%% _assemble_fp()
from scipy.linalg import eig
def _assemble_fp(N, A_val, Pr, m, regularize=True, epsilon=DEFAULT_EPSILON, grid_cont='radau_minus', grid_ns='radau_minus', grid_therm='radau_minus'):
    """
    Assemble A0..A3 using double-precision numpy.

    Parameters
    ----------
    grid_cont : str
        Grid kind for the continuity equation.
    grid_ns : str
        Grid kind for the Navier-Stokes equations (radial + theta momentum).
    grid_therm : str
        Grid kind for the thermal energy equation.

    Returns
    -------
    A0, A1, A2, A3 : (M, M) complex ndarray
    """
    def resolve_grid(spec, N):
        if isinstance(spec, str):
            return make_grid(spec, N)
        elif isinstance(spec, tuple) and len(spec) == 2:
            kind, params = spec
            return make_grid(kind, N, **params)
        else:
            raise TypeError(f"Grid spec must be str or (str, dict), got {spec!r}")

    # Collocation points for each group of equations
    # x_cont  = make_grid(grid_cont, N)
    # x_ns    = make_grid(grid_ns, N)
    # x_therm = make_grid(grid_therm, N)
    x_cont = resolve_grid(grid_cont, N)
    x_ns = resolve_grid(grid_ns, N)
    x_therm = resolve_grid(grid_therm, N)

    basis_cont  = [basis_data(x_cont,  N, iv) for iv in range(4)]
    basis_ns    = [basis_data(x_ns,    N, iv) for iv in range(4)]
    basis_therm = [basis_data(x_therm, N, iv) for iv in range(4)]
    basis_bc    = [basis_data(np.array([-1.0]), N, iv) for iv in range(4)]

    funcs_cont  = eval_funcs(x_cont,  A_val, Pr)
    funcs_ns    = eval_funcs(x_ns,    A_val, Pr)
    funcs_therm = eval_funcs(x_therm, A_val, Pr)
    funcs_bc    = eval_funcs(np.array([-1.0]), A_val, Pr)

    M = 4 * (N + 1)
    A0 = np.zeros((M, M), dtype=complex)
    A1 = np.zeros((M, M), dtype=complex)
    A2 = np.zeros((M, M), dtype=complex)
    A3 = np.zeros((M, M), dtype=complex)

    if regularize:
        n_ode_rows = 4 * N
        for i in range(n_ode_rows):
            A3[i, i] += epsilon

    def add_terms(terms, point_idx, point_x, basis_data_list, funcs_dict, row):
        args = (point_x, A_val, Pr, m,
                funcs_dict['F1'][point_idx],
                funcs_dict['F2'][point_idx],
                funcs_dict['F3'][point_idx],
                funcs_dict['F4'][point_idx],
                funcs_dict['F5'][point_idx],
                funcs_dict['F6'][point_idx],
                funcs_dict['sinθ2'][point_idx],
                funcs_dict['sinθ4'][point_idx],
                funcs_dict['sinθ6'][point_idx],
                funcs_dict['cosθ'][point_idx],
                funcs_dict['cosθ2'][point_idx],
                funcs_dict['cosθ_sinθ2'][point_idx])
        for (p, var_idx, order, coeff_expr) in terms:
            coeff_val = coeff_funcs[coeff_expr](*args)
            basis = basis_data_list[var_idx][point_idx]
            col_start = var_idx * (N + 1)
            for j in range(N + 1):
                val = basis[j, order]
                if   p == 0:  A0[row, col_start + j] += coeff_val * val
                elif p == 1:  A1[row, col_start + j] += coeff_val * val
                elif p == 2:  A2[row, col_start + j] += coeff_val * val
                elif p == 3:  A3[row, col_start + j] += coeff_val * val

    row = 0
    for i, xpt in enumerate(x_cont):
        add_terms(ode_cont_terms, i, xpt, basis_cont, funcs_cont, row); row += 1
    for i, xpt in enumerate(x_ns):
        add_terms(ode_r_terms, i, xpt, basis_ns, funcs_ns, row); row += 1
    for i, xpt in enumerate(x_ns):
        add_terms(ode_theta_terms, i, xpt, basis_ns, funcs_ns, row); row += 1
    for i, xpt in enumerate(x_therm):
        add_terms(ode_therm_terms, i, xpt, basis_therm, funcs_therm, row); row += 1

    bc_idx = 0
    add_terms(bc_normal_terms,    bc_idx, -1.0, basis_bc, funcs_bc, row); row += 1
    add_terms(bc_tang_r_terms,    bc_idx, -1.0, basis_bc, funcs_bc, row); row += 1
    add_terms(bc_tang_phi_terms,  bc_idx, -1.0, basis_bc, funcs_bc, row); row += 1
    add_terms(bc_adiabatic_terms, bc_idx, -1.0, basis_bc, funcs_bc, row); row += 1

    return A0, A1, A2, A3
#%% _assemble_mp()
def _assemble_mp(N, A_val, Pr, m, regularize=True, epsilon=DEFAULT_EPSILON, grid_cont='radau_minus', grid_ns='radau_minus', grid_therm='radau_minus'):
    """
    Assemble A0..A3 using mpmath, then scale them to double precision.

    Returns
    -------
    A0_np, A1_np, A2_np, A3_np : (M, M) complex ndarray
    scale : float
    """
    mp.mp.dps = 30
    A_mp  = mp.mpf(A_val)
    Pr_mp = mp.mpf(Pr)
    m_mp  = mp.mpf(m)

    def resolve_grid(spec, N):
        if isinstance(spec, str):
            return make_grid(spec, N)
        elif isinstance(spec, tuple) and len(spec) == 2:
            kind, params = spec
            return make_grid(kind, N, **params)
        else:
            raise TypeError(f"Grid spec must be str or (str, dict), got {spec!r}")

    # Collocation points for each group of equations
    # x_cont  = make_grid(grid_cont, N)
    # x_ns    = make_grid(grid_ns, N)
    # x_therm = make_grid(grid_therm, N)
    x_cont = resolve_grid(grid_cont, N)
    x_ns = resolve_grid(grid_ns, N)
    x_therm = resolve_grid(grid_therm, N)

    x_cont_mp  = [mp.mpf(x) for x in x_cont]
    x_ns_mp    = [mp.mpf(x) for x in x_ns]
    x_therm_mp = [mp.mpf(x) for x in x_therm]

    basis_cont  = [basis_data(x_cont,  N, iv) for iv in range(4)]
    basis_ns    = [basis_data(x_ns,    N, iv) for iv in range(4)]
    basis_therm = [basis_data(x_therm, N, iv) for iv in range(4)]
    basis_bc    = [basis_data(np.array([-1.0]), N, iv) for iv in range(4)]

    funcs_cont  = eval_funcs_mp(x_cont_mp,  A_mp, Pr_mp)
    funcs_ns    = eval_funcs_mp(x_ns_mp,    A_mp, Pr_mp)
    funcs_therm = eval_funcs_mp(x_therm_mp, A_mp, Pr_mp)
    funcs_bc    = eval_funcs_mp([mp.mpf('-1.0')], A_mp, Pr_mp)

    M = 4 * (N + 1)
    A0_mp = mp.zeros(M, M)
    A1_mp = mp.zeros(M, M)
    A2_mp = mp.zeros(M, M)
    A3_mp = mp.zeros(M, M)

    if regularize:
        n_ode_rows = 4 * N
        eps_mp = mp.mpf(epsilon)
        for i in range(n_ode_rows):
            A3_mp[i, i] = eps_mp

    def add_terms_mp(terms, point_idx, point_x, basis_data_list, funcs_dict, row):
        args = (point_x, A_mp, Pr_mp, m_mp,
                funcs_dict['F1'][point_idx],
                funcs_dict['F2'][point_idx],
                funcs_dict['F3'][point_idx],
                funcs_dict['F4'][point_idx],
                funcs_dict['F5'][point_idx],
                funcs_dict['F6'][point_idx],
                funcs_dict['sinθ2'][point_idx],
                funcs_dict['sinθ4'][point_idx],
                funcs_dict['sinθ6'][point_idx],
                funcs_dict['cosθ'][point_idx],
                funcs_dict['cosθ2'][point_idx],
                funcs_dict['cosθ_sinθ2'][point_idx])
        for (p, var_idx, order, coeff_expr) in terms:
            coeff_val = coeff_funcs_mp[coeff_expr](*args)
            basis = basis_data_list[var_idx][point_idx]
            col_start = var_idx * (N + 1)
            for j in range(N + 1):
                val_mp = mp.mpf(str(basis[j, order]))
                if   p == 0:  A0_mp[row, col_start + j] += coeff_val * val_mp
                elif p == 1:  A1_mp[row, col_start + j] += coeff_val * val_mp
                elif p == 2:  A2_mp[row, col_start + j] += coeff_val * val_mp
                elif p == 3:  A3_mp[row, col_start + j] += coeff_val * val_mp

    row = 0
    for i, xpt in enumerate(x_cont_mp):
        add_terms_mp(ode_cont_terms, i, xpt, basis_cont, funcs_cont, row); row += 1
    for i, xpt in enumerate(x_ns_mp):
        add_terms_mp(ode_r_terms, i, xpt, basis_ns, funcs_ns, row); row += 1
    for i, xpt in enumerate(x_ns_mp):
        add_terms_mp(ode_theta_terms, i, xpt, basis_ns, funcs_ns, row); row += 1
    for i, xpt in enumerate(x_therm_mp):
        add_terms_mp(ode_therm_terms, i, xpt, basis_therm, funcs_therm, row); row += 1

    bc_idx = 0
    x_bc = mp.mpf('-1.0')
    add_terms_mp(bc_normal_terms,    bc_idx, x_bc, basis_bc, funcs_bc, row); row += 1
    add_terms_mp(bc_tang_r_terms,    bc_idx, x_bc, basis_bc, funcs_bc, row); row += 1
    add_terms_mp(bc_tang_phi_terms,  bc_idx, x_bc, basis_bc, funcs_bc, row); row += 1
    add_terms_mp(bc_adiabatic_terms, bc_idx, x_bc, basis_bc, funcs_bc, row); row += 1

    # Scaling factor
    max_A = mp.mpf('0')
    for mat in (A0_mp, A1_mp, A2_mp, A3_mp):
        for i in range(M):
            for j in range(M):
                if mat[i, j] != 0:
                    max_A = max(max_A, abs(mat[i, j]))
    if max_A == 0:
        max_A = mp.mpf(1)
    s = (mp.mpf('1e300') / max_A) if (max_A > 1e300 or max_A == mp.inf) else mp.mpf(1)

    def scale_matrix(mat):
        out = mp.matrix(M, M)
        for i in range(M):
            for j in range(M):
                out[i, j] = s * mat[i, j]
        return out

    A0_np = np.array(scale_matrix(A0_mp).tolist(), dtype=complex)
    A1_np = np.array(scale_matrix(A1_mp).tolist(), dtype=complex)
    A2_np = np.array(scale_matrix(A2_mp).tolist(), dtype=complex)
    A3_np = np.array(scale_matrix(A3_mp).tolist(), dtype=complex)

    return A0_np, A1_np, A2_np, A3_np, float(s)
#%% assemble_matrices()
def assemble_matrices(N, A_val, Pr, m,
                      regularize=True, epsilon=DEFAULT_EPSILON,
                      precision='auto',
                      grid_cont='radau_minus',
                      grid_ns='radau_minus',
                      grid_therm='radau_minus'):
    """
    Assemble the four polynomial matrices A0..A3 for the linearized problem.

    Parameters
    ----------
    precision : {'auto', 'fp', 'mp'}
    grid_cont, grid_ns, grid_therm : str
        Grid kinds for continuity, Navier-Stokes, thermal equation.
        See make_grid() for valid values.

    Returns
    -------
    A0, A1, A2, A3 : (M, M) complex ndarray
    scale : float
    """
    if precision == 'auto':
        precision = 'mp' if (A_val > 1e5 or A_val < -1e5) else 'fp'

    if precision == 'fp':
        A0, A1, A2, A3 = _assemble_fp(
            N, A_val, Pr, m, regularize, epsilon,
            grid_cont=grid_cont, grid_ns=grid_ns, grid_therm=grid_therm
        )
        scale = 1.0
    elif precision == 'mp':
        A0, A1, A2, A3, scale = _assemble_mp(
            N, A_val, Pr, m, regularize, epsilon,
            grid_cont=grid_cont, grid_ns=grid_ns, grid_therm=grid_therm
        )
    else:
        raise ValueError(f"Unknown precision: {precision!r}")

    return A0, A1, A2, A3, scale
#%% build_companion()
def build_companion(A0, A1, A2, A3):
    """
    Build the linearized companion matrices C_left, C_right from A0..A3.

    The polynomial eigenvalue problem is
        (A0 + s A1 + s^2 A2 + s^3 A3) c = 0
    linearized as
        C_left v = s C_right v
    with v = (c, s c, s^2 c)^T.
    """
    M = A0.shape[0]
    Z = np.zeros((M, M), dtype=complex)
    I = np.eye(M, dtype=complex)

    C_left = np.block([[Z, I, Z],
                       [Z, Z, I],
                       [-A0, -A1, -A2]])
    C_right = np.block([[I, Z, Z],
                        [Z, I, Z],
                        [Z, Z, A3]])
    return C_left, C_right
#%% compute_spectrum()
def compute_spectrum(N, Pr, m, Ma=None, A=None,
                     regularize=True, epsilon=DEFAULT_EPSILON,
                     precision='auto',
                     grid_cont='radau_minus',
                     grid_ns='radau_minus',
                     grid_therm='radau_minus'):
    """
    Compute the spectrum of the linearized problem.

    Parameters
    ----------
    grid_cont, grid_ns, grid_therm : str
        Grid kinds for continuity, Navier-Stokes (radial + theta), thermal.
        Valid values: 'radau_minus', 'radau_plus', 'gauss', 'lobatto'.

    Returns
    -------
    evals, evecs, A0, A1, A2, A3
    """
    if (Ma is None and A is None) or (Ma is not None and A is not None):
        raise ValueError("Exactly one of 'Ma' or 'A' must be provided.")

    if Ma is not None:
        if not isinstance(Ma, (int, float)) or isinstance(Ma, complex):
            raise TypeError("Ma must be a real number.")
        A_val = find_a(Ma, Pr)
    else:
        if not isinstance(A, (int, float)) or isinstance(A, complex):
            raise TypeError("A must be a real number.")
        A_val = A

    A0, A1, A2, A3, scale = assemble_matrices(
        N, A_val, Pr, m,
        regularize=regularize, epsilon=epsilon, precision=precision,
        grid_cont=grid_cont, grid_ns=grid_ns, grid_therm=grid_therm
    )
    C_left, C_right = build_companion(A0, A1, A2, A3)

    # C_left/C_right are fresh from build_companion, safe to overwrite in-place
    evals, evecs = eig(C_left, C_right, overwrite_a=True, overwrite_b=True, check_finite=False)
    finite = np.isfinite(evals)
    evals = evals[finite]
    evecs = evecs[:, finite]

    return evals, evecs, A0, A1, A2, A3
#%% eval_funcs() - Return dictionary of precomputed numpy arrays for all needed functions at points x_vals.
def eval_funcs(x_vals, A, Pr):
    out = {}
    with np.errstate(invalid='ignore'): #suppress warning (sqrt(negative) since piecewise evals all branches)
        out['F1'] = F1_num(x_vals, A)                     # numpy array
        out['F2'] = F2_num(x_vals, A)
        out['F3'] = F3_num(x_vals, A, Pr)
        out['F4'] = F4_num(x_vals, A)
        out['F5'] = F5_num(x_vals, A)
        out['F6'] = F6_num(x_vals, A, Pr)
    out['sinθ2'] = sinθ2_num(x_vals)
    out['sinθ4'] = sinθ4_num(x_vals)
    out['sinθ6'] = sinθ6_num(x_vals)
    out['cosθ']  = cosθ_num(x_vals)
    out['cosθ2'] = cosθ2_num(x_vals)
    out['cosθ_sinθ2'] = cosθ_sinθ2_num(x_vals)
    return out
#%% make_grid()
def make_grid(kind, N, **params):
    """
    Return N collocation points for the given grid kind on [-1, 1].

    Parameters
    ----------
    kind : str
        'radau_minus'  : Gauss-Radau, includes x = -1
        'radau_plus'   : Gauss-Radau, includes x = +1
        'gauss'        : Gauss-Chebyshev (all points interior)
        'lobatto'      : Gauss-Lobatto (includes both x = -1 and x = +1)
        'gauss_jacobi' : Gauss-Jacobi (roots of P_N^(alpha,beta))
        'mapped_cheb'  : Chebyshev base grid + exponential mapping
    N : int
        Number of points.
    **params
        Extra parameters for the new kinds:

        gauss_jacobi:
            alpha : float, default 0.0
                Jacobi weight exponent (1-x)^alpha. alpha > beta concentrates
                nodes near x = +1.
            beta : float, default 0.0
                Jacobi weight exponent (1+x)^beta. beta > alpha concentrates
                nodes near x = -1.
            Both must satisfy alpha > -1, beta > -1.

        mapped_cheb:
            side : str, default 'minus'
                'minus' -> concentrate nodes near x = -1
                'plus'  -> concentrate nodes near x = +1
            beta : float, default 3.0
                Mapping intensity. beta = 0 -> identity map (base grid unchanged).
                Larger beta -> stronger concentration near the chosen endpoint.
                Recommended range: 1 <= beta <= 10. For very large beta
                (>~20) the mapping is numerically extreme and not useful.
            base : str, default 'lobatto'
                Base Chebyshev grid kind, passed recursively to make_grid.
                Typical choices: 'lobatto', 'gauss', 'radau_minus', 'radau_plus'.

    Returns
    -------
    x : (N,) ndarray
    """
    if kind == 'radau_minus':  # -1 included, N points
        return -np.cos(2.0 * np.pi * np.arange(N) / (2 * N - 1))
    elif kind == 'radau_plus':  # +1 included, N points
        return np.cos(2.0 * np.pi * np.arange(N) / (2 * N - 1))
    elif kind == 'gauss':  # roots of T_N, no endpoints
        return np.cos((2.0 * np.arange(N) + 1.0) * np.pi / (2 * N))
    elif kind == 'lobatto':  # includes both endpoints
        if N == 1:
            return np.array([0.0])
        return np.cos(np.arange(N) * np.pi / (N - 1))

    elif kind == 'gauss_jacobi':
        alpha = float(params.get('alpha', 0.0))
        beta  = float(params.get('beta',  0.0))
        if alpha <= -1.0 or beta <= -1.0:
            raise ValueError(
                f"gauss_jacobi requires alpha > -1 and beta > -1, "
                f"got alpha={alpha}, beta={beta}"
            )
        from scipy.special import roots_jacobi
        x, _ = roots_jacobi(N, alpha, beta)   # increasing order, x[0] near -1
        return x[::-1]                         # flip to match cos-based convention

    elif kind == 'mapped_cheb':
        side = params.get('side', 'minus')
        beta = float(params.get('beta', 3.0))
        base = params.get('base', 'lobatto')

        if beta < 0.0:
            raise ValueError(f"mapped_cheb: beta must be >= 0, got {beta}")
        if beta > 20.0:
            print(f"Warning: mapped_cheb beta = {beta} is very large; "
                  f"mapping is numerically extreme.")

        xi = make_grid(base, N)   # base grid on [-1, 1]

        denom = np.exp(2.0 * beta) - 1.0
        if denom <= 0.0: # beta == 0 -> identity map
            return xi.copy()

        if side == 'minus': # Concentrate nodes near x = -1
            x = -1.0 + 2.0 * (np.exp(beta * (xi + 1.0)) - 1.0) / denom # phi(xi) = -1 + 2 * (exp(beta*(xi+1)) - 1) / (exp(2*beta) - 1)
        elif side == 'plus': # Concentrate nodes near x = +1
            x = 1.0 - 2.0 * (np.exp(beta * (1.0 - xi)) - 1.0) / denom # phi(xi) = 1 - 2 * (exp(beta*(1-xi)) - 1) / (exp(2*beta) - 1)
        else:
            raise ValueError(  f"mapped_cheb: side must be 'minus' or 'plus', got {side!r}"  )
        return x

    else:
        raise ValueError(f"Unknown grid kind: {kind!r}")
#%% save_sweep()
def save_sweep(A_vals, real_vals, imag_vals, imag_tol=DEFAULT_IMAG_TOL, real_file='sweep_real.txt', complex_file='sweep_complex.txt', header='A    Re(s)    Im(s)'):
    """
    Save eigenvalues to two files: real‑like (|Im| < imag_tol) and complex.

    Parameters
    ----------
    A_vals, real_vals, imag_vals : ndarray
        Flattened arrays from compute_sweep (must be same length).
    imag_tol : float, optional
        Threshold for considering imaginary part as zero.
    real_file, complex_file : str
        Output filenames.
    """

    min_len = min(len(A_vals), len(real_vals), len(imag_vals)) # Ensure arrays have same length (truncate to shortest)
    if min_len == 0:  print("No data to save.");  return
    A_vals = A_vals[:min_len]
    real_vals = real_vals[:min_len]
    imag_vals = imag_vals[:min_len]
    mask_real = np.abs(imag_vals) < imag_tol
    mask_complex = ~mask_real
    idx = np.argsort(A_vals) # Sort by A only (simple argsort)

    if np.any(mask_real):
        data_real = np.column_stack((A_vals[idx][mask_real[idx]], real_vals[idx][mask_real[idx]], imag_vals[idx][mask_real[idx]]))
        np.savetxt(real_file, data_real, header=header, fmt='%.8e')
        print(f"Saved {len(data_real)} real‑like eigenvalues to {real_file}")

    if np.any(mask_complex):
        data_complex = np.column_stack((A_vals[idx][mask_complex[idx]], real_vals[idx][mask_complex[idx]], imag_vals[idx][mask_complex[idx]]))
        np.savetxt(complex_file, data_complex, header=header, fmt='%.8e')
        print(f"Saved {len(data_complex)} complex eigenvalues to {complex_file}")
#%% load_sweep()
def load_sweep(real_file='sweep_real.txt', complex_file='sweep_complex.txt', sort_by_A=True):
    """
    Load eigenvalues saved by save_sweep from two files (real and complex).

    Parameters
    ----------
    real_file, complex_file : str
        Filenames for the real‑like and complex eigenvalues.
    sort_by_A : bool, optional
        If True, sort the combined data by A. Default True.

    Returns
    -------
    A_vals, real_vals, imag_vals : ndarray
        Combined arrays (possibly sorted by A).
    """
    # Load both files (skip comment lines starting with '#')
    try:
        data_real = np.loadtxt(real_file, comments='#')
    except (OSError, IOError):
        data_real = np.empty((0, 3))
    try:
        data_complex = np.loadtxt(complex_file, comments='#')
    except (OSError, IOError):
        data_complex = np.empty((0, 3))

    # Combine
    if data_real.shape[1] == 3 and data_complex.shape[1] == 3:   data = np.vstack([data_real, data_complex])
    elif data_real.shape[1] == 3:                                data = data_real
    elif data_complex.shape[1] == 3:                             data = data_complex
    else:                                                        data = np.empty((0, 3))

    if data.size == 0:
        print("No data loaded.")
        return np.array([]), np.array([]), np.array([])

    A_vals = data[:, 0]
    real_vals = data[:, 1]
    imag_vals = data[:, 2]
    if sort_by_A:
        idx = np.argsort(A_vals)
        A_vals = A_vals[idx]
        real_vals = real_vals[idx]
        imag_vals = imag_vals[idx]
    return A_vals, real_vals, imag_vals
#%% _process_ma_with_idx() - Helper function to process a single Ma value (must be pickleable at module level)
from functools import partial
def _process_ma_with_idx(indexed_item, Pr, N_positive, N_negative, m, regularize, epsilon,
                         threshold, max_real_abs, find_A_tol, find_A_maxiter,
                         match_tol=DEFAULT_MATCH_TOL,
                         linthresh=10.0,
                         Ma_parity_min=0.0, Ma_parity_max=0.0,
                         grid_cont='radau_minus',
                         grid_ns='radau_minus',
                         grid_therm='radau_minus'):
    """
    Process one Ma value in a worker process.

    N selection
    -----------
    N_positive is used for Ma > +linthresh, N_negative for Ma <= +linthresh.
    This keeps the cheaper (smaller) basis on the range [-inf, +linthresh],
    where extra resolution is not needed, and switches to the larger basis
    only for strongly positive Ma.

    Parity filter
    -------------
    The N / (N+1) parity comparison is applied only when
        Ma_parity_min < Ma_parity_max
    and
        min(Ma_parity_min, Ma_parity_max) <= Ma <= max(Ma_parity_min, Ma_parity_max).
    If Ma_parity_min == Ma_parity_max, the parity filter is disabled everywhere.

    Notes
    -----
    This function is intentionally silent: progress reporting is handled by the
    caller via tqdm. No locks, no counters, no prints here.
    """
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        orig_idx, Ma_val = indexed_item
        A_val = find_a(Ma_val, Pr, tol=find_A_tol, maxiter=find_A_maxiter)

        if A_val is None:
            return orig_idx, []

        # ---------- N selection ----------
        N_eff = N_positive if Ma_val > linthresh else N_negative

        # ---------- parity condition ----------
        if Ma_parity_min == Ma_parity_max:
            use_parity = False
        else:
            lo, hi = (Ma_parity_min, Ma_parity_max) if Ma_parity_min < Ma_parity_max \
                     else (Ma_parity_max, Ma_parity_min)
            use_parity = (lo <= Ma_val <= hi)

        # ---------- spectrum for N_eff ----------
        evals_N, evecs_N, *_ = compute_spectrum(
            N_eff, Pr, m, A=A_val,
            regularize=regularize, epsilon=epsilon,
            grid_cont=grid_cont, grid_ns=grid_ns, grid_therm=grid_therm
        )

        # ---------- optional parity match with N_eff+1 ----------
        if use_parity:
            evals_N1, evecs_N1, *_ = compute_spectrum(
                N_eff + 1, Pr, m, A=A_val,
                regularize=regularize, epsilon=epsilon,
                grid_cont=grid_cont, grid_ns=grid_ns, grid_therm=grid_therm
            )
            evals_common, evecs_common = match_spectra(
                evals_N, evecs_N, evals_N1, evecs_N1, tol=match_tol
            )
        else:
            evals_common, evecs_common = evals_N, evecs_N

        # ---------- coefficient filter and sort ----------
        evecs_common_smooth = smooth_eigvec(evecs_common)
        evals_filt, evecs_filt = filter_eigenvalues(
            evals_common, evecs_common_smooth, threshold=threshold
        )
        evals_sorted, _ = sort_and_truncate(evals_filt, evecs_filt, max_real_abs)

        result = [(Ma_val, ev.real, ev.imag) for ev in evals_sorted]

    return orig_idx, result


#%% compute_sweep_ma()
def compute_sweep_ma(Ma_min, Ma_max, N, Pr, m, regularize=True, epsilon=DEFAULT_EPSILON,
                     linthresh=10, n_steps=250, n_linear=100, threshold=DEFAULT_THRESHOLD,
                     max_real_abs=9000.0, find_A_tol=1e-12, find_A_maxiter=100,
                     cpu_threads=1, match_tol=DEFAULT_MATCH_TOL,
                     N_positive=None, N_negative=None,
                     Ma_parity_min=0.0, Ma_parity_max=0.0,
                     grid_cont=None, grid_ns=None, grid_therm=None,
                     progress=True):
    """
    Sweep over Ma values with linear spacing for |Ma| < linthresh and log spacing
    for |Ma| > linthresh.

    N selection
    -----------
    N_positive is used for Ma > +linthresh, N_negative for Ma <= +linthresh.
    If either is None, the base N is used for that side.

    Parity filter
    -------------
    The N / (N+1) parity comparison is applied only within the Ma range
    [Ma_parity_min, Ma_parity_max] (order does not matter).
    If Ma_parity_min == Ma_parity_max (the default), no parity filter is applied.
    Both bounds may be set to +/- np.inf to enable the parity filter everywhere.

    Parameters
    ----------
    Ma_parity_min, Ma_parity_max : float
        Inclusive bounds for the parity-filter range. Default 0.0, 0.0
        (parity filter disabled).
    grid_cont, grid_ns, grid_therm : str, tuple or None
        Collocation grid specs. None means use the compute_spectrum default.
    progress : bool, optional
        If True, display a tqdm progress bar (both in sequential and parallel
        modes). Default True.
    """
    if n_linear > n_steps:
        n_linear = n_steps
        print(f"Warning: n_linear > n_steps, set to {n_steps}")

    # Resolve N for positive and negative sides
    N_pos = N_positive if N_positive is not None else N
    N_neg = N_negative if N_negative is not None else N

    # Resolve grid specs (None -> default 'radau_minus')
    grid_cont_eff  = grid_cont  if grid_cont  is not None else 'radau_minus'
    grid_ns_eff    = grid_ns    if grid_ns    is not None else 'radau_minus'
    grid_therm_eff = grid_therm if grid_therm is not None else 'radau_minus'

    # ---------- build Ma range ----------
    Ma_list = []
    linear_low = max(Ma_min, -linthresh)
    linear_high = min(Ma_max, linthresh)
    has_linear = linear_low < linear_high
    if has_linear:
        Ma_list.extend(np.linspace(linear_low, linear_high, n_linear))
    else:
        n_linear = 0
    n_remaining = n_steps - n_linear
    if n_remaining < 0:
        n_remaining = 0
    has_left = Ma_min < -linthresh
    has_right = Ma_max > linthresh
    if has_left and has_right:
        left_start = abs(Ma_min); left_end = linthresh
        right_start = linthresh;   right_end = Ma_max
        left_log_len  = np.log10(left_start)  - np.log10(left_end)  if left_start  > left_end  else 0
        right_log_len = np.log10(right_end)   - np.log10(right_start) if right_end  > right_start else 0
        total_log_len = left_log_len + right_log_len
        if total_log_len > 0:
            n_left  = int(round(n_remaining * left_log_len / total_log_len))
            n_right = n_remaining - n_left
        else:
            n_left = n_remaining // 2
            n_right = n_remaining - n_left
    elif has_left:
        n_left, n_right = n_remaining, 0
    elif has_right:
        n_left, n_right = 0, n_remaining
    else:
        n_left = n_right = 0
    if has_left and n_left > 0:
        left_start = abs(Ma_min); left_end = linthresh
        if left_start > left_end:
            log_vals = np.logspace(np.log10(left_end), np.log10(left_start), n_left, endpoint=False)
            Ma_list.extend(-log_vals[::-1])
    if has_right and n_right > 0:
        right_start = linthresh; right_end = Ma_max
        if right_end > right_start:
            log_vals = np.logspace(np.log10(right_start), np.log10(right_end), n_right, endpoint=True)
            if len(log_vals) > 0 and abs(log_vals[0] - linthresh) < 1e-12:
                log_vals = log_vals[1:]
            Ma_list.extend(log_vals)
    Ma_range = np.unique(np.sort(Ma_list))
    total = len(Ma_range)

    # ---------- helper for parity condition ----------
    def _use_parity(Ma_val):
        if Ma_parity_min == Ma_parity_max:
            return False
        lo, hi = (Ma_parity_min, Ma_parity_max) if Ma_parity_min < Ma_parity_max \
                 else (Ma_parity_max, Ma_parity_min)
        return lo <= Ma_val <= hi

    # ---------- sequential execution ----------
    if cpu_threads == 1:
        all_Ma, all_real, all_imag = [], [], []
        iterator = enumerate(Ma_range)
        if progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, total=total, desc="Sweep Ma")

        for i, Ma_val in iterator:
            A_val = find_a(Ma_val, Pr, tol=find_A_tol, maxiter=find_A_maxiter)
            if A_val is None:
                continue

            N_eff = N_pos if Ma_val > linthresh else N_neg

            evals_N, evecs_N, *_ = compute_spectrum(
                N_eff, Pr, m, A=A_val,
                regularize=regularize, epsilon=epsilon,
                grid_cont=grid_cont_eff, grid_ns=grid_ns_eff, grid_therm=grid_therm_eff
            )
            if _use_parity(Ma_val):
                evals_N1, evecs_N1, *_ = compute_spectrum(
                    N_eff + 1, Pr, m, A=A_val,
                    regularize=regularize, epsilon=epsilon,
                    grid_cont=grid_cont_eff, grid_ns=grid_ns_eff, grid_therm=grid_therm_eff
                )
                evals_common, evecs_common = match_spectra(
                    evals_N, evecs_N, evals_N1, evecs_N1, tol=match_tol
                )
            else:
                evals_common, evecs_common = evals_N, evecs_N

            evecs_common_smooth = smooth_eigvec(evecs_common)
            evals_filt, evecs_filt = filter_eigenvalues(
                evals_common, evecs_common_smooth, threshold=threshold
            )
            evals_sorted, _ = sort_and_truncate(evals_filt, evecs_filt, max_real_abs)

            for ev in evals_sorted:
                all_Ma.append(Ma_val)
                all_real.append(ev.real)
                all_imag.append(ev.imag)

        return np.array(all_Ma), np.array(all_real), np.array(all_imag)

    # ---------- parallel execution ----------
    indexed_ma = list(enumerate(Ma_range))
    striped_indices = []
    for start in range(cpu_threads):
        striped_indices.extend(range(start, len(indexed_ma), cpu_threads))
    indexed_ma_striped = [indexed_ma[i] for i in striped_indices]

    process_func_striped = partial(
        _process_ma_with_idx,
        Pr=Pr, N_positive=N_pos, N_negative=N_neg, m=m,
        regularize=regularize, epsilon=epsilon,
        threshold=threshold, max_real_abs=max_real_abs,
        find_A_tol=find_A_tol, find_A_maxiter=find_A_maxiter,
        match_tol=match_tol,
        linthresh=linthresh,
        Ma_parity_min=Ma_parity_min, Ma_parity_max=Ma_parity_max,
        grid_cont=grid_cont_eff, grid_ns=grid_ns_eff, grid_therm=grid_therm_eff,
    )

    # tqdm.contrib.concurrent.process_map handles Pool + progress bar
    from tqdm.contrib.concurrent import process_map
    results_striped = process_map(
        process_func_striped,
        indexed_ma_striped,
        max_workers=cpu_threads,
        chunksize=1,
        desc="Sweep Ma",
        disable=not progress,
    )

    # tqdm.comtrib.concurrent returns results in the order of input iterator,
    # so each element is already (orig_idx, res) in striped order.
    results_ordered = [None] * len(indexed_ma)
    for orig_idx, res in results_striped:
        results_ordered[orig_idx] = res

    all_Ma, all_real, all_imag = [], [], []
    for res in results_ordered:
        for Ma_val, re_val, im_val in res:
            all_Ma.append(Ma_val)
            all_real.append(re_val)
            all_imag.append(im_val)

    return np.array(all_Ma), np.array(all_real), np.array(all_imag)
#%% residuals()
def residuals(eigvals, eigvecs, A, Pr, m,
              target=0.0+0.0j,
              grid_points=None,
              plot_res=True,
              print_mean_square=False,
              grid_cont='radau_minus',
              grid_ns='radau_minus',
              grid_therm='radau_minus',
              language='English',
              save_file=None):
    """
    Compute and (optionally) plot residuals of the linearized ODE system
    for the eigenvector whose eigenvalue is closest to `target`.

    The eigenvector is normalized before computing residuals:
      1. Energy integral ∫ (|u_r|² + |u_φ|² + |u_θ|²) sin θ dθ = 1 over θ ∈ [0, π/2].
      2. Global phase rotation such that Im(u_r(θ=0)) = 0.

    Residuals are normalized by the RMS magnitude of the individual terms
    in each equation. This makes the RMS values comparable across equations
    even when their coefficients differ by orders of magnitude.

    Parameters
    ----------
    eigvals : (n_evals,) complex ndarray
    eigvecs : (3M, n_evals) complex ndarray
    A, Pr, m : float, float, int
        Physical parameters.
    target : complex or float, optional
        Target eigenvalue. If complex, closest in complex plane;
        if real, closest real part.
    grid_points : int or None, optional
        Number of points on the dense evaluation grid. If None,
        uses round(N * π²), at least 10.
    plot_res : bool, optional
        If True, plot |residual| vs x for each equation. Default True.
        Note: plotted values are normalized residuals.
    print_mean_square : bool, optional
        If True, print diagnostic messages and RMS residuals.
        Default False.
    grid_cont : str or (str, dict), optional
        Collocation grid kind used for the continuity equation.
        Used only to draw vertical markers on the plot.
        Default 'radau_minus'.
    grid_ns : str or (str, dict), optional
        Collocation grid kind used for the Navier-Stokes equations
        (radial + theta momentum). Default 'radau_minus'.
    grid_therm : str or (str, dict), optional
        Collocation grid kind used for the thermal energy equation.
        Default 'radau_minus'.
    language : str, optional
        Plot label language: 'English' (default) or 'Russian'.
        Only affects the figure, not the printed output.
    save_file : str, optional
        If not None and plot_res is True, the figure is also saved to
        this filename.

    Returns
    -------
    overall_rms : float
        RMS of normalized residuals across all four equations.
    rms_cont : float
        Normalized RMS of the continuity equation.
    rms_r : float
        Normalized RMS of the radial momentum equation.
    rms_theta : float
        Normalized RMS of the theta momentum equation.
    rms_therm : float
        Normalized RMS of the thermal energy equation.
    """
    if len(eigvals) == 0:
        if print_mean_square:
            print("No eigenvalues provided.")
        return np.nan, np.nan, np.nan, np.nan, np.nan

    M_total = eigvecs.shape[0]
    M_coeff = M_total // 3                     # number of coefficients (4*(N+1))
    N = M_coeff // 4 - 1                       # number of basis functions per variable

    if grid_points is None:  # Set grid_points if not provided
        grid_points = int(round(N * np.pi * np.pi))
        grid_points = max(10, grid_points)

    # ---------- Select eigenvalue ----------
    is_complex_target = isinstance(target, complex)
    if is_complex_target:
        distances = np.abs(eigvals - target)
        idx = np.argmin(distances)
        selected_eval = eigvals[idx]
        dist_info = f"|λ - target| = {distances[idx]:.3e}"
    else:
        real_distances = np.abs(eigvals.real - target)
        idx = np.argmin(real_distances)
        selected_eval = eigvals[idx]
        dist_info = f"|Re(λ) - target| = {real_distances[idx]:.3e}"

    s = selected_eval
    vec = eigvecs[:, idx]
    if print_mean_square:
        print(f"Selected eigenvalue: {s:.6f}  ({dist_info})")

    c = vec[:M_coeff].copy()

    # ---------- Normalisation ----------
    theta_norm = np.linspace(0, np.pi/2, grid_points)
    x_norm = 2 * np.cos(theta_norm) - 1
    basis_norm = [basis_data(x_norm, N, iv) for iv in range(4)]

    vel_norm = {}
    for var_idx in range(3):
        coeffs = c[var_idx*(N+1):(var_idx+1)*(N+1)]
        basis = basis_norm[var_idx]
        values = np.sum(coeffs[None, :] * basis[:, :, 0], axis=1)
        vel_norm[var_idx] = values

    energy = (np.abs(vel_norm[0])**2 + np.abs(vel_norm[1])**2 + np.abs(vel_norm[2])**2) * np.sin(theta_norm)
    I = np.trapezoid(energy, theta_norm)

    if I > 1e-30:
        norm_factor = 1.0 / np.sqrt(I)
        c *= norm_factor
        if print_mean_square:
            print(f"Normalisation: I = {I:.6e}, scaling factor = {norm_factor:.6e}")
    else:
        if print_mean_square:
            print("Warning: energy integral is zero; no scaling applied.")

    # Phase correction: Im(u_r(θ=0)) = 0
    x_one = np.array([1.0])
    basis_one = basis_data(x_one, N, 0)
    coeffs_u_r = c[0*(N+1):1*(N+1)]
    u_r_theta0 = np.sum(coeffs_u_r * basis_one[0, :, 0])

    if abs(u_r_theta0) > 1e-12:
        phase = np.angle(u_r_theta0)
        phase_factor = np.exp(-1j * phase)
        c *= phase_factor
        if print_mean_square:
            print(f"Phase correction: φ = {phase:.6e}, multiplier = exp(-i·{phase:.6e})")
    else:
        if print_mean_square:
            print("u_r(θ=0) ≈ 0; phase correction not applied.")

    # ---------- Residual computation ----------
    x_grid = np.linspace(-1, 1, grid_points)
    basis_grid = [basis_data(x_grid, N, iv) for iv in range(4)]

    field = {}
    for var_idx in range(4):
        coeffs = c[var_idx*(N+1):(var_idx+1)*(N+1)]
        basis = basis_grid[var_idx]
        f = np.zeros((grid_points, 4), dtype=complex)
        for order in range(4):
            f[:, order] = np.sum(coeffs[None, :] * basis[:, :, order], axis=1)
        field[var_idx] = f

    funcs_grid = eval_funcs(x_grid, A, Pr)
    equations = {
        'Continuity':      ode_cont_terms,
        'Radial momentum': ode_r_terms,
        'Theta momentum':  ode_theta_terms,
        'Thermal energy':  ode_therm_terms
    }

    residuals_dict = {name: np.zeros(grid_points, dtype=complex) for name in equations}
    # Term-magnitude arrays: sum of |coeff_val * s^p * field_val| per point
    term_scale_dict = {name: np.zeros(grid_points, dtype=float) for name in equations}

    for i in range(grid_points):
        x = x_grid[i]
        args = (x, A, Pr, m,
                funcs_grid['F1'][i], funcs_grid['F2'][i], funcs_grid['F3'][i],
                funcs_grid['F4'][i], funcs_grid['F5'][i], funcs_grid['F6'][i],
                funcs_grid['sinθ2'][i], funcs_grid['sinθ4'][i], funcs_grid['sinθ6'][i],
                funcs_grid['cosθ'][i], funcs_grid['cosθ2'][i], funcs_grid['cosθ_sinθ2'][i])
        for eq_name, terms in equations.items():
            total = 0.0j
            scale_local = 0.0
            for (p, var_idx, order, coeff_expr) in terms:
                coeff_val = coeff_funcs[coeff_expr](*args)
                field_val = field[var_idx][i, order]
                term = coeff_val * (s**p) * field_val
                total += term
                scale_local += np.abs(term)
            residuals_dict[eq_name][i] = total
            term_scale_dict[eq_name][i] = scale_local

    # ---------- RMS values (normalized by equation scale) ----------
    eq_scale = {}
    for name in equations:
        scale_arr = term_scale_dict[name]
        sc = float(np.sqrt(np.mean(scale_arr**2)))
        eq_scale[name] = sc if sc > 1e-300 else 1.0

    rms_cont  = float(np.sqrt(np.mean(np.abs(residuals_dict['Continuity'])**2)))      / eq_scale['Continuity']
    rms_r     = float(np.sqrt(np.mean(np.abs(residuals_dict['Radial momentum'])**2))) / eq_scale['Radial momentum']
    rms_theta = float(np.sqrt(np.mean(np.abs(residuals_dict['Theta momentum'])**2)))  / eq_scale['Theta momentum']
    rms_therm = float(np.sqrt(np.mean(np.abs(residuals_dict['Thermal energy'])**2)))  / eq_scale['Thermal energy']

    overall_rms = float(np.sqrt((rms_cont**2 + rms_r**2 + rms_theta**2 + rms_therm**2) / 4.0))

    # ---------- Plot ----------
    if plot_res:
        # Collocation points per equation (for vertical markers)
        def _resolve(spec):
            if isinstance(spec, str):
                return make_grid(spec, N)
            elif isinstance(spec, tuple) and len(spec) == 2:
                kind, params = spec
                return make_grid(kind, N, **params)
            else:
                raise TypeError(f"Grid spec must be str or (str, dict), got {spec!r}")

        x_coll_map = {
            'Continuity':      _resolve(grid_cont),
            'Radial momentum': _resolve(grid_ns),
            'Theta momentum':  _resolve(grid_ns),
            'Thermal energy':  _resolve(grid_therm),
        }

        labels = PLOT_LABELS[language]
        eq_name_keys = {'Continuity': 'eq_continuity',
                        'Radial momentum': 'eq_radial_momentum',
                        'Theta momentum': 'eq_theta_momentum',
                        'Thermal energy': 'eq_thermal_energy'}
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
        for ax, (name, res) in zip(axes, residuals_dict.items()):
            norm_res = np.abs(res) / eq_scale[name]
            ax.semilogy(x_grid, norm_res)
            ax.set_xlabel('x')
            ax.set_ylabel(labels['residual_ylabel'])
            ax.set_title(f"{labels[eq_name_keys[name]]}  λ={s:.6f}  N={N}")
            ax.grid(True)
            for xc in x_coll_map[name]:
                ax.axvline(xc, color='r', linestyle='--', alpha=0.5, linewidth=0.8)
        plt.suptitle(labels['residuals_title'].format(s=s, A=A, Pr=Pr, m=m))
        plt.tight_layout()
        if save_file is not None:
            plt.savefig(save_file)
        plt.show()

    # ---------- Optional print of RMS ----------
    if print_mean_square:
        print("\nMean-square residuals (RMS, normalized by equation scale):")
        print(f"  Continuity:      {rms_cont:.3e}")
        print(f"  Radial momentum: {rms_r:.3e}")
        print(f"  Theta momentum:  {rms_theta:.3e}")
        print(f"  Thermal energy:  {rms_therm:.3e}")
        print(f"  Overall:         {overall_rms:.3e}")

    return overall_rms, rms_cont, rms_r, rms_theta, rms_therm

#%% make_filename()  - Helper function to generate filename based on N_positive, N_negative
def make_filename(Pr, m, N_positive, N_negative, suffix, parity_tag=''):
    """
    parity_tag : str
        ''                  -> no parity filter anywhere (default)
        '_parity'           -> parity filter enabled (any range)
        '_parity_-1e4_1e4'  -> parity filter in [Ma_min, Ma_max]
    """
    base = (f'Pr={Pr}_m={m}_N={N_positive}' if N_positive == N_negative
            else f'Pr={Pr}_m={m}_Npos={N_positive}_Nneg={N_negative}')
    return f'{base}{parity_tag}_{suffix}.txt'
def parity_tag(Ma_parity_min, Ma_parity_max):
    # if Ma_parity_min == Ma_parity_max:
    #    return ''
    # lo, hi = sorted([Ma_parity_min, Ma_parity_max])
    # return f'_parity_{lo:.3g}_{hi:.3g}'
    return ''
#%% Scatter plot comparison between two N configurations; m=1 is calculated here, m>1 in other cells
import time
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
if __name__ == '__main__':
    Pr_val = 7
    m_val = 3
    language = 'English'  # 'English' or 'Russian'
    labels = PLOT_LABELS[language]
    save_file = None  # if not None, save the figure to this filename

    Ma_min = -1e8 #min Ma
    Ma_max = 1e8 #max Ma
    linthresh = 10 #Ma axis from -linthresh to +linthresh is linear, logarithmic elsewhere. Used for both point computations and plotting
    n_steps = 1400 #point of Ma to compute
    n_linear = 900 #point of Ma to compute within the linear range from -linthresh to +linthresh

    # Set different N for positive and negative Ma for each sweep
    N1_positive = 65
    N1_negative = 65
    N2_positive = 64
    N2_negative = 64

    # Generate file names for sweep 1 and sweep 2
    real_file1 = make_filename(Pr_val, m_val, N1_positive, N1_negative, 'real')
    complex_file1 = make_filename(Pr_val, m_val, N1_positive, N1_negative, 'complex')
    real_file2 = make_filename(Pr_val, m_val, N2_positive, N2_negative, 'real')
    complex_file2 = make_filename(Pr_val, m_val, N2_positive, N2_negative, 'complex')

    # ---- Sweep 1 ----
    if os.path.exists(real_file1) and os.path.exists(complex_file1):
        print(f"Loading existing sweep for N_pos={N1_positive}, N_neg={N1_negative}...")
        Ma1, r1, i1 = load_sweep(real_file=real_file1, complex_file=complex_file1)
    else:
        print(f"Computing sweep for N_pos={N1_positive}, N_neg={N1_negative}...")
        start_time = time.time()
        Ma1, r1, i1 = compute_sweep_ma(
            cpu_threads=CPU_PROCESSES,
            Ma_min=Ma_min, Ma_max=Ma_max,
            threshold=DEFAULT_THRESHOLD,
            N=N1_positive,               # fallback, will be ignored if N_positive/N_negative are given
            N_positive=N1_positive,
            N_negative=N1_negative,
            Pr=Pr_val, m=m_val,
            linthresh=linthresh, n_steps=n_steps, n_linear=n_linear,
            # grid_cont='radau_minus',
            # grid_ns='radau_minus',
            # grid_therm='radau_minus',
            grid_cont=('gauss_jacobi', {'alpha': 0.3, 'beta': -0.6}),
            grid_ns=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
            grid_therm=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
        )
        end_time = time.time()
        print(f"It took {end_time-start_time:.2f} seconds to compute")
    sort_idx = np.argsort(Ma1)
    Ma1 = Ma1[sort_idx]
    r1 = r1[sort_idx]
    i1 = i1[sort_idx]
    unique_Ma1, step_indices1 = np.unique(Ma1, return_inverse=True)
    step_of_ma1 = {ma: idx for idx, ma in enumerate(unique_Ma1)}
    if not os.path.exists(real_file1) or not os.path.exists(complex_file1):
        save_sweep(Ma1, r1, i1, imag_tol=DEFAULT_IMAG_TOL, real_file=real_file1, complex_file=complex_file1, header='Ma    Re(s)    Im(s)')

    # ---- Sweep 2 ----
    if os.path.exists(real_file2) and os.path.exists(complex_file2):
        print(f"Loading existing sweep for N_pos={N2_positive}, N_neg={N2_negative}...")
        Ma2, r2, i2 = load_sweep(real_file=real_file2, complex_file=complex_file2)
    else:
        print(f"Computing sweep for N_pos={N2_positive}, N_neg={N2_negative}...")
        start_time = time.time()
        Ma2, r2, i2 = compute_sweep_ma(
            cpu_threads=CPU_PROCESSES,
            Ma_min=Ma_min, Ma_max=Ma_max,
            threshold=DEFAULT_THRESHOLD,
            N=N2_positive,
            N_positive=N2_positive,
            N_negative=N2_negative,
            Pr=Pr_val, m=m_val,
            linthresh=linthresh, n_steps=n_steps, n_linear=n_linear,
            # grid_cont='radau_minus',
            # grid_ns='radau_minus',
            # grid_therm='radau_minus',
            grid_cont=('gauss_jacobi', {'alpha': 0.3, 'beta': -0.6}),
            grid_ns=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
            grid_therm=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
        )
        end_time = time.time()
        print(f"It took {end_time-start_time:.2f} seconds to compute")
    sort_idx = np.argsort(Ma2)
    Ma2 = Ma2[sort_idx]
    r2 = r2[sort_idx]
    i2 = i2[sort_idx]
    unique_Ma2, step_indices2 = np.unique(Ma2, return_inverse=True)
    step_of_ma2 = {ma: idx for idx, ma in enumerate(unique_Ma2)}
    if not os.path.exists(real_file2) or not os.path.exists(complex_file2):
        save_sweep(Ma2, r2, i2, imag_tol=DEFAULT_IMAG_TOL, real_file=real_file2, complex_file=complex_file2, header='Ma    Re(s)    Im(s)')

    max_dist = 0.1

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(-3, 2)
    ax.set_yscale('symlog', linthresh=10)
    ax.set_ylim(-1000000, 1000000)

    yticks = [-1e7, -3e6, -1e6, -3e5, -1e5, -1e4, -1e3, -100, -10, 0, 10, 100, 1e3, 1e4, 1e5, 3e5, 1e6, 3e6, 1e7]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_symlog))
    ax.grid(True, which='major', linestyle='--', alpha=0.5, axis='both')
    ax.grid(True, which='minor', linestyle=':',  alpha=0.2, axis='both')

    mask_real1 = np.abs(i1) < DEFAULT_IMAG_TOL
    ax.scatter(r1[mask_real1], Ma1[mask_real1], c='blue', marker='o', s=8, alpha=0.4, label=f'N_pos={N1_positive}, N_neg={N1_negative} {labels["real"]}')
    ax.scatter(r1[~mask_real1], Ma1[~mask_real1], c='purple', marker='o', s=8, alpha=0.4, label=f'N_pos={N1_positive}, N_neg={N1_negative} {labels["complex"]}')
    mask_real2 = np.abs(i2) < DEFAULT_IMAG_TOL
    ax.scatter(r2[mask_real2], Ma2[mask_real2], facecolors='none', edgecolors='red', marker='s', s=16, alpha=0.4, label=f'N_pos={N2_positive}, N_neg={N2_negative} {labels["real"]}')
    ax.scatter(r2[~mask_real2], Ma2[~mask_real2], facecolors='none', edgecolors='orange', marker='s', s=16, alpha=0.4,  label=f'N_pos={N2_positive}, N_neg={N2_negative} {labels["complex"]}')
    ax.legend()

    if save_file is not None:
        plt.savefig(save_file)
    plt.show()

#%% Plotting clean Figure
if __name__ == '__main__':
    max_dist = 0.4
    max_step_gap = 7   # allow at most one missing step between consecutive points
    language = 'English'  # 'English' or 'Russian'
    labels = PLOT_LABELS[language]
    save_file = None  # if not None, save the figure to this filename

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(-1.0, 0.0)
    # integer_xticks = np.arange(-6, 6)   # integers from -6 to 5, adjust if needed
    ax.set_yscale('symlog', linthresh=10)
    ax.set_ylim(-1000000, 1000000)

    # ax.set_xticks(integer_xticks)
    yticks = [-1e7, -3e6, -1e6, -3e5, -1e5, -1e4, -1e3, -100, -10, -5,  0, 5, 10, 100, 1e3, 1e4, 1e5, 3e5, 1e6, 3e6, 1e7]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_symlog))
    ax.grid(True, which='major', linestyle='--', alpha=0.5, axis='both')
    ax.grid(True, which='minor', linestyle=':', alpha=0.2, axis='both')

    # Link ALL eigenvalues (real and complex together) using Hungarian algorithm
    branches_all = link_eigenvalues_hungarian(Ma1, r1, i1, max_dist, max_skip=1)
    print(f"Number of returned branches: {len(branches_all)}")
    lengths = [len(br['Ma']) for br in branches_all]
    print(f"Branch lengths: min={min(lengths) if lengths else 0}, max={max(lengths) if lengths else 0}, mean={np.mean(lengths) if lengths else 0}")

    branches_all = split_branches_on_step_gap(branches_all, step_of_ma1, max_step_gap=max_step_gap) # Remove false long connections by splitting at large Ma step jumps

    for br in branches_all:
        plot_branch_segments(ax, br)

    legend_elements = [ # Legend
        Line2D([0], [0], color='blue', lw=1, label=f'N={N1_positive} {labels["real"]}'),
        Line2D([0], [0], color='purple', lw=1, linestyle='--', label=f'N={N1_positive} {labels["complex"]}'),
    ]
    ax.legend(handles=legend_elements)
    if save_file is not None:
        plt.savefig(save_file)
    plt.show()
#%% Define configurations for each m
Ma_min = -1e8
Ma_max = 1e8
linthresh = 10
configs = [
    {'m': 1,  'N_positive': 80, 'N_negative': 50, 'n_steps':1300, 'n_linear': 900,
     'Ma_min': -1e8, 'Ma_max': 1e8, 'Ma_parity_min': 1e8, 'Ma_parity_max': 1e8},
    {'m': 2,  'N_positive': 80, 'N_negative': 50, 'n_steps': 350, 'n_linear': 50,
     'Ma_min': -1e8, 'Ma_max': 1e8, 'Ma_parity_min': -1e8, 'Ma_parity_max': 1e8},
    {'m': 3,  'N_positive': 80, 'N_negative': 50, 'n_steps': 350, 'n_linear': 50,
     'Ma_min': -1e8, 'Ma_max': 1e8, 'Ma_parity_min': -1e8, 'Ma_parity_max': 1e8},
    {'m': 4,  'N_positive': 80, 'N_negative': 50, 'n_steps': 350, 'n_linear': 50,
     'Ma_min': -1e8, 'Ma_max': 1e8, 'Ma_parity_min': -1e8, 'Ma_parity_max': 1e8},
    {'m': 5, 'N_positive': 80, 'N_negative': 50, 'n_steps': 350, 'n_linear': 50,
     'Ma_min': -1e8, 'Ma_max': 1e8, 'Ma_parity_min': -1e8, 'Ma_parity_max': 1e8},
    {'m': 6, 'N_positive': 80, 'N_negative': 50, 'n_steps': 350, 'n_linear': 50,
     'Ma_min': -1e8, 'Ma_max': 1e8, 'Ma_parity_min': -1e8, 'Ma_parity_max': 1e8},
]
#%% Compute multiple m's with per‑m parameters

Pr_val = 12400
cpu_threads = CPU_PROCESSES

if __name__ == '__main__':
    all_data = {}

    for cfg in configs:
        m_val = cfg['m']
        N_pos = cfg['N_positive']
        N_neg = cfg['N_negative']
        n_steps = cfg['n_steps']
        n_linear = cfg['n_linear']
        Ma_min = cfg['Ma_min']
        Ma_max = cfg['Ma_max']
        Ma_parity_min = cfg.get('Ma_parity_min', 0.0)
        Ma_parity_max = cfg.get('Ma_parity_max', 0.0)

        real_file = make_filename(Pr_val, m_val, N_pos, N_neg, 'real')
        complex_file = make_filename(Pr_val, m_val, N_pos, N_neg, 'complex')

        if os.path.exists(real_file) and os.path.exists(complex_file):
            print(f"Loading existing sweep for m={m_val}, N_pos={N_pos}, N_neg={N_neg}...")
            Ma, r, i = load_sweep(real_file=real_file, complex_file=complex_file)
        else:
            print(f"Computing sweep for m={m_val}, N_pos={N_pos}, N_neg={N_neg}...")
            start_time = time.time()
            Ma, r, i = compute_sweep_ma(
                cpu_threads=cpu_threads,
                Ma_min=Ma_min, Ma_max=Ma_max,
                Ma_parity_min=Ma_parity_min, Ma_parity_max=Ma_parity_max,
                N=N_pos,
                N_positive=N_pos,
                N_negative=N_neg,
                Pr=Pr_val, m=m_val,
                linthresh=linthresh,
                n_steps=n_steps, n_linear=n_linear,
                grid_cont=('gauss_jacobi', {'alpha': 0.3, 'beta': -0.6}),
                grid_ns=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
                grid_therm=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
            )
            end_time = time.time()
            print(f"It took {end_time - start_time:.2f} seconds to compute")
            save_sweep(Ma, r, i, imag_tol=DEFAULT_IMAG_TOL, real_file=real_file, complex_file=complex_file, header='Ma    Re(s)    Im(s)')

        sort_idx = np.argsort(Ma)
        Ma = Ma[sort_idx]
        r = r[sort_idx]
        i = i[sort_idx]

        key = (m_val, N_pos, N_neg)
        all_data[key] = {'Ma': Ma, 'r': r, 'i': i}

        n_pts = len(Ma)
        n_real = np.sum(np.abs(i) < DEFAULT_IMAG_TOL)
        print(f"m={m_val}, N_pos={N_pos}, N_neg={N_neg}: "
              f"{n_pts} total points, {n_real} real, {n_pts - n_real} complex")

    print("\nAll datasets are ready.")
#%% Plotting clean figure with different m's (per‑m N_pos/N_neg and Ma ranges)
if __name__ == '__main__':
    Pr_val = 14.5

    max_dist = 0.4
    max_step_gap = 7
    max_skip = 2
    language = 'English'  # 'English' or 'Russian'
    labels = PLOT_LABELS[language]
    save_file = None  # if not None, save the figure to this filename

    # Circled mode numbers 1..8 (the list in Sec. III.C). One flat list, each
    # entry: (number, Pr values to show it on, [(Re(q), Ma), ...]).
    # Omit a Pr value to skip a number on that map; give several coordinates
    # to place the same number more than once. Edit this list to reposition.
    SHOW_MODE_NUMBERS = True
    MODE_LABELS = [
        (1, (7, 14.5, 12400), [(-0.1, 1.5)]),
        (1, (7, 14.5, 12400), [(-0.8, 7.5)]),
        (1, (7, 14.5, 12400), [(-1.01, 0)]),
        (2, (7, 70), [(-0.7, 10000)]),
        (2, (40, 14.5), [(-0.6, 10000)]),
        (3, (12400,10000), [(-0.55, 20)]),
        (3, (7, 14.5), [(-0.3, 20)]),
        (4, (10000, 12400), [(-0.2, -100)]),
        (4, (7, 14.5), [(-0.3, -100)]),
        (5, (7, 14.5, 12400), [(-0.1, -1000)]),
        (6, (7, 14.5, 12400), [(-0.2, -10000)]),
        (6, (7, 14.5, 12400), [(-0.1, -30000)]),
        (6, (10000, 12400), [(-0.2, -100000)]),
        (6, (7, 14.5), [(-0.0, -3000)]),
        (7, (7, 14.5, 12400), [(-0.7, 30)]),
        (7, (7, 14.5, 12400), [(-0.8, 100)]),
        (7, (7, 14.5, 12400), [(-0.9, 300)]),
        (8, (7, 8), [(-0.1, 3000)]),
        (8, (7, 8), [(0.0, 10000)]),
        (8, (7, 14.5), [(-0.1, 100000)]),
        (8, (14.5, 15), [(0.0, 3000)]),
        (8, (15, 14.5), [(-0.5, 100000)]),
    ]

    colors  = ['blue', 'red', 'green', 'orange', 'cyan', 'magenta', 'black', 'brown', 'purple', 'gray', 'olive', 'pink']
    markers = [None, 'o', 's', '^', 'D', 'v', 'p']  # per-m markers, b/w distinguishable; m=1: line only

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.set_xlabel('Re(q)')
    ax.set_ylabel('Ma', rotation=0)

    ax.set_xlim(-1.15, 0.05)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))

    linthresh_value = 10
    ax.set_yscale('symlog', linthresh=linthresh_value)
    yticks = [-1e5, -1e4, -1e3, -100, -10, -5, 0, 5, 10, 100, 1e3, 1e4, 1e5, 3e5]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(format_symlog))
    y_min, y_max = min(yticks), max(yticks)
    ax.set_ylim(y_min, y_max)

    ax2 = ax.twinx()
    ax2.set_yscale('symlog', linthresh=linthresh_value)
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(yticks)
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{find_a(x, Pr_val):.5g}'))
    ax2.set_ylabel('A', rotation=0)
    ax2.grid(False)
    ax2.tick_params(axis='y', labelsize=7)

    ax.xaxis.set_label_coords(0.5, 0.03)
    ax.yaxis.set_label_coords(0.02, 0.5)
    ax2.yaxis.set_label_coords(0.98, 0.5)

    ax.grid(True, which='major', linestyle='--', alpha=0.5, axis='both')
    ax.grid(True, which='minor', linestyle=':', alpha=0.2, axis='both')

    # Create separate legend handles
    legend_mode_handles = [
        Line2D([0], [0], color='black', lw=1.5, linestyle='-.', label=labels['multipolar_mode']),
        Line2D([0], [0], color='black', lw=1.0, linestyle='-', label=labels['log_spiral'])
    ]

    legend_m_handles = []

    print("Plotting m configurations from configs list")

    for idx, cfg in enumerate(configs):
        m_val = cfg['m']
        N_pos = cfg['N_positive']
        N_neg = cfg['N_negative']
        col = colors[idx % len(colors)]

        real_file = make_filename(Pr_val, m_val, N_pos, N_neg, 'real')
        complex_file = make_filename(Pr_val, m_val, N_pos, N_neg, 'complex')

        if not (os.path.exists(real_file) and os.path.exists(complex_file)):
            print(f"Files for m={m_val} not found, skipping: {real_file}, {complex_file}")
            continue

        print(f"Processing m={m_val}  N_pos={N_pos} N_neg={N_neg}...")
        Ma, r, i = load_sweep(real_file=real_file, complex_file=complex_file)

        sort_idx = np.argsort(Ma)
        Ma = Ma[sort_idx]
        r = r[sort_idx]
        i = i[sort_idx]

        unique_Ma, _ = np.unique(Ma, return_inverse=True)
        step_of_ma = {ma_val: idx for idx, ma_val in enumerate(unique_Ma)}

        branches = link_eigenvalues_hungarian(Ma, r, i, max_dist, max_skip=max_skip)
        branches = split_branches_on_step_gap(branches, step_of_ma, max_step_gap=max_step_gap)

        mk = markers[idx % len(markers)]
        for br in branches:
            plot_branch_with_colors(ax, br, color_real=col, color_complex=col, marker=mk, markevery=10)

        legend_m_handles.append(Line2D([0], [0], color=col, lw=2, linestyle='-', marker=mk, label=f'm={m_val}'))

    # Circled mode numbers; edit MODE_LABELS above to add/skip/reposition.
    if SHOW_MODE_NUMBERS:
        for n, pr_values, positions in MODE_LABELS:
            if Pr_val not in pr_values:
                continue
            for x_val, ma_val in positions:
                ax.annotate(
                    str(n), xy=(x_val, ma_val),
                    ha='center', va='center', fontsize=10, color='black',
                    bbox=dict(boxstyle='circle,pad=0.45', facecolor='white',
                              edgecolor='black', linewidth=1.2),
                    zorder=10,
                )

    # Place mode type legend in upper right
    def _data_anchor(x, ma):  # data coords -> axes fraction for bbox_to_anchor
        return ax.transAxes.inverted().transform(ax.transData.transform((x, ma)))

    # Single legend; matplotlib fills columns left-to-right, so the list is
    # [mode1, mode2, m1..m6]: col 1 = mode type, cols 2-4 = m (color + marker)
    legend_handles = legend_mode_handles + legend_m_handles
    # Curve-free pocket between m=1's thin upper and dash-dot lower branches
    ax.legend(handles=legend_handles, loc='center', ncol=4, fontsize=8, frameon=False,
              bbox_to_anchor=_data_anchor(-0.5, -5), borderaxespad=0.)

    plt.subplots_adjust(right=0.9)
    if save_file is not None:
        plt.savefig(save_file)
    plt.show()
#%%
if __name__ == '__main__':
    Pr_val = 12400
    Ma_val = 1e6
    m_val = 2
    A_val=find_a(Ma_val, Pr_val)
    N=50
#%% After defining all term lists and coefficient functions globally, compute the spectrum for a specific set of parameters:
if __name__ == '__main__':
    eigvals, eigvecs, A0, A1, A2, A3 = compute_spectrum(N=N, Pr=Pr_val, m=m_val, Ma=Ma_val, regularize=True)
    print(f"Number of finite eigenvalues: {len(eigvals)}")
    evals_filt, evecs_filt = filter_eigenvalues(eigvals, eigvecs)
    print(f"Kept {len(evals_filt)} out of {len(eigvals)} eigenvalues.")
    evals_sorted, evecs_sorted = sort_and_truncate(evals_filt, evecs_filt)
    smooth_eigvecs = smooth_eigvec(evecs_sorted)
    # print("Real\t\tImag")
    # for val in evals_sorted:
    #    print(f"{val.real:.4f}\t{val.imag:+.4f}j")
    print(f"Kept {len(evals_sorted)} eigenvalues after sorting/truncation.")
    residuals(evals_sorted, evecs_sorted, A_val, Pr_val, m_val, target=-0.5, print_mean_square=True, plot_res=False)
#%% After defining all term lists and coefficient functions globally, compute spectrum with parity consistency: use N and N+1, keep only eigenvalues present in both.
if __name__ == '__main__':
    # Compute spectra for N and N+1
    Pr_val = 12400
    Ma_val = 10
    m_val = 1
    N=80
    beta_N=1.4
    # adaptive beta=beta(N) has low efficiency, better just keep beta_N=1.4 fixed
    # beta_N=1.4+0.3*np.log(N/41)
    # beta_N=1.4+2.0*(np.pow(N,1/3)-np.pow(41,1/3))
    eigvals_N, eigvecs_N, *_ = compute_spectrum(N=N, Pr=Pr_val, m=m_val, Ma=Ma_val, regularize=True,
                                                # grid_cont='radau_minus',
                                                # grid_ns='radau_minus',
                                                # grid_therm='radau_minus',
                                                grid_cont=('gauss_jacobi', {'alpha': 0.3, 'beta': -0.6}),
                                                grid_ns=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
                                                grid_therm=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
                                                )
    eigvals_N1, eigvecs_N1, *_ = compute_spectrum(N=N+1, Pr=Pr_val, m=m_val, Ma=Ma_val, regularize=True,
                                                  # grid_cont='radau_minus',
                                                  # grid_ns='radau_minus',
                                                  # grid_therm='radau_minus',
                                                  grid_cont=('gauss_jacobi', {'alpha': 0.3, 'beta': -0.6}),
                                                  grid_ns=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
                                                  grid_therm=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
                                                  )
    # eigvals_common, eigvecs_common = match_spectra(eigvals_N, eigvecs_N, eigvals_N1, eigvecs_N1, tol=DEFAULT_MATCH_TOL)
    eigvals_common, eigvecs_common = eigvals_N, eigvecs_N
    print(f"Number of common finite eigenvalues: {len(eigvals_common)}")
    evals_filt, evecs_filt = filter_eigenvalues(eigvals_common, eigvecs_common) # Apply coefficient-based filter
    # evals_filt, evecs_filt = eigvals_N, eigvecs_N
    print(f"Kept {len(evals_filt)} out of {len(eigvals_common)} after coefficient filter.")
    evals_sorted, evecs_sorted = sort_and_truncate(evals_filt, evecs_filt) # Sort and truncate by real part
    # print("Real\t\tImag")
    # for val in evals_sorted:
    #    print(f"{val.real:.4f}\t{val.imag:+.4f}j")
    smooth_eigvecs = smooth_eigvec(evecs_sorted) # Smooth eigenvectors (if desired)
    print(f"Kept {len(evals_sorted)} eigenvalues after sorting/truncation.")
    A_val = find_a(Ma_val, Pr_val)   # if not already defined
    residuals(evals_sorted, smooth_eigvecs, A_val, Pr_val, m_val, target=-0.3, print_mean_square=True, plot_res=True,
              # grid_cont='radau_minus',
              # grid_ns='radau_minus',
              # grid_therm='radau_minus',
              grid_cont=('gauss_jacobi', {'alpha': 0.3, 'beta': -0.6}),
              grid_ns=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
              grid_therm=('gauss_jacobi', {'alpha': -0.4, 'beta': 1.2}),
              )

    plot_coefficients(evals_sorted, smooth_eigvecs, target=-0.3)

    plot_eigenfunction(evals_sorted, smooth_eigvecs, A_val, Pr_val, m_val, target=-0.3)

#%% Save matrices to file (real and imaginary parts separately)
if __name__ == '__main__':
    M = 4 * (N+1)                     # total degrees of freedom
    def write_matrix_to_file(f, mat, name):
        """Write real and imaginary parts of matrix `mat` to open file `f`."""
        f.write(f"\n# {name} - real part (shape {mat.shape})\n")
        np.savetxt(f, mat.real, fmt='%12.6f', delimiter=' ') # Use fixed-point format with 6 digits after decimal, 12 total characters
        f.write(f"\n# {name} - imaginary part (shape {mat.shape})\n")
        np.savetxt(f, mat.imag, fmt='%12.6f', delimiter=' ')

    output_filename = 'matrices.txt'
    with open(output_filename, 'w') as f:
        f.write("# Matrices of the polynomial eigenvalue problem\n")
        f.write(f"# N = {N}, M = {M} (total DOF)\n")
        f.write("# Format: fixed point, 6 digits after decimal\n")
        write_matrix_to_file(f, A0, 'A0')
        write_matrix_to_file(f, A1, 'A1')
        write_matrix_to_file(f, A2, 'A2')
        write_matrix_to_file(f, A3, 'A3')

    print(f"Matrices written to {output_filename}")
    cond_A0 = np.linalg.cond(A0)
    cond_A1 = np.linalg.cond(A1)
    cond_A2 = np.linalg.cond(A2)
    cond_A3 = np.linalg.cond(A3)
    print(f"N={N}, cond(A0)={cond_A0:.2e}, cond(A1)={cond_A1:.2e}, cond(A2)={cond_A2:.2e},cond(A3)={cond_A3:.2e}")
