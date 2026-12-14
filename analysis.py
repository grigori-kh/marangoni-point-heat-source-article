#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analysis.py - post-sweep analysis and visualization of computed eigenmodes.

Branch building (link_eigenvalues_hungarian, split_branches_on_step_gap),
branch plotting (plot_branch_with_colors, plot_branch_segments, format_symlog),
and mode plotting (plot_coefficients, plot_eigenfunction).

Dependencies: numpy, scipy.optimize.linear_sum_assignment,
config.DEFAULT_IMAG_TOL, modes.basis_data. One-way; the core re-imports
these names. residuals() stays in the core (reads derivation globals).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

from config import DEFAULT_IMAG_TOL
from modes import basis_data

# Plot labels by language. Variable names (U_r, U_theta, U_phi, tau, theta,
# x, A, Ma, m, Pr, lambda) and math expressions stay unchanged in both.
PLOT_LABELS = {
    'English': {
        'coeff_index': 'Coefficient index j',
        'coeff_decay_title': 'Coefficient decay for q = {eval:.6f} N={N}',
        'amplitude': 'Amplitude',
        'eigenfunctions_title': 'Eigenfunctions for q = {s:.6f}  (N={N})',
        'residual_ylabel': '|residual| / scale',
        'residuals_title': 'Residuals for λ = {s:.6f}   A={A:.4g}, Pr={Pr}, m={m}',
        'eq_continuity': 'Continuity',
        'eq_radial_momentum': 'Radial momentum',
        'eq_theta_momentum': 'Theta momentum',
        'eq_thermal_energy': 'Thermal energy',
        'real': '(real)',
        'complex': '(complex)',
        'mode_type': 'Mode type',
        'multipolar_mode': 'multipolar mode',
        'log_spiral': 'log spiral',
    },
    'Russian': {
        'coeff_index': 'Индекс коэффициента j',
        'coeff_decay_title': 'Затухание коэффициентов для собственного значения q = {eval:.6f} N={N}',
        'amplitude': 'Амплитуда',
        'eigenfunctions_title': 'Собственные функции для q = {s:.6f}  (N={N})',
        'residual_ylabel': '|невязка| / масштаб',
        'residuals_title': 'Невязки для λ = {s:.6f}   A={A:.4g}, Pr={Pr}, m={m}',
        'eq_continuity': 'Непрерывность',
        'eq_radial_momentum': 'Радиальный импульс',
        'eq_theta_momentum': 'Импульс (θ)',
        'eq_thermal_energy': 'Тепловая энергия',
        'real': '(действ.)',
        'complex': '(комплексн.)',
        'mode_type': 'Тип режима',
        'multipolar_mode': 'многопольный режим',
        'log_spiral': 'логарифмическая спираль',
    },
}

#%% link_eigenvalues_hungarian()
def link_eigenvalues_hungarian(Ma_arr, real_arr, imag_arr, max_dist, max_skip=2, invalid_cost=1e9):
    """
    Link eigenvalues into continuous branches using optimal one-to-one
    matching between consecutive Ma steps, with dormant branch support.

    Branches that are inactive for more than max_skip steps are considered
    finished and are not removed, but they will no longer be matched.
    """
    # Ensure sorted by Ma
    sort_idx = np.argsort(Ma_arr)
    Ma_arr = Ma_arr[sort_idx]
    real_arr = real_arr[sort_idx]
    imag_arr = imag_arr[sort_idx]

    unique_Ma, counts = np.unique(Ma_arr, return_counts=True)

    # Group points by unique Ma value
    ma_groups = []
    start = 0
    for cnt in counts:
        s = real_arr[start:start+cnt] + 1j * imag_arr[start:start+cnt]
        ma_groups.append((unique_Ma[len(ma_groups)], s))
        start += cnt

    active_branches = []   # list of (branch_list, last_step)
    finished_branches = [] # list of branch_list (no last_step needed)

    for step_idx, (ma_val, s_arr) in enumerate(ma_groups):
        current_step = step_idx

        # If no active branches, start new ones for all current eigenvalues
        if not active_branches:
            for s_val in s_arr:
                active_branches.append(([(ma_val, s_val)], current_step))
            continue

        # Previous endpoints (only from active branches)
        prev_pts_complex = np.array([br[-1][1] for br, _ in active_branches])
        prev_pts_2d = np.column_stack((prev_pts_complex.real,
                                       prev_pts_complex.imag))
        prev_last_step = np.array([last for _, last in active_branches])

        current_2d = np.column_stack((s_arr.real, s_arr.imag))
        n_prev = len(prev_pts_2d)
        n_curr = len(s_arr)

        # Cost matrix: only consider branches not too old
        cost = np.full((n_prev, n_curr), invalid_cost, dtype=float)
        for i in range(n_prev):
            if current_step - prev_last_step[i] > max_skip:
                continue  # branch too old; will be moved to finished
            diff = current_2d - prev_pts_2d[i]
            dist = np.hypot(diff[:, 0], diff[:, 1])
            valid = dist <= max_dist
            cost[i, valid] = dist[valid]

        # Optimal assignment
        row_ind, col_ind = linear_sum_assignment(cost)

        used_prev = set()
        used_curr = set()

        # Extend matched branches
        for i, j in zip(row_ind, col_ind):
            if cost[i, j] <= max_dist:
                br, _ = active_branches[i]
                br.append((ma_val, s_arr[j]))
                active_branches[i] = (br, current_step)
                used_prev.add(i)
                used_curr.add(j)

        # Start new branches for unmatched current points
        for j in range(n_curr):
            if j not in used_curr:
                active_branches.append(([(ma_val, s_arr[j])], current_step))

        # Move branches that are too old to finished list
        still_active = []
        for br, last in active_branches:
            if current_step - last > max_skip:
                finished_branches.append(br)
            else:
                still_active.append((br, last))
        active_branches = still_active

    # After all steps, move remaining active branches to finished
    finished_branches.extend(br for br, _ in active_branches)

    # Convert finished branches to dict format
    result = []
    for br in finished_branches:
        if len(br) < 2:
            continue
        ma_br = np.array([p[0] for p in br])
        real_br = np.array([p[1].real for p in br])
        imag_br = np.array([p[1].imag for p in br])
        result.append({'Ma': ma_br, 'real': real_br, 'imag': imag_br})

    return result

#%% split_branches_on_step_gap()
def split_branches_on_step_gap(branches, step_of_ma, max_step_gap=2):
    """
    Splits each branch into sub-branches when the step index difference
    between consecutive points exceeds max_step_gap.
    """
    new_branches = []
    for br in branches:
        # Ensure branch is sorted by Ma
        sort_idx = np.argsort(br['Ma'])
        br_sorted = {
            'Ma': br['Ma'][sort_idx],
            'real': br['real'][sort_idx],
            'imag': br['imag'][sort_idx]
        }
        # Map each point's Ma to its step index
        step_idx = np.array([step_of_ma[ma] for ma in br_sorted['Ma']])
        gaps = np.where(np.diff(step_idx) > max_step_gap)[0] # Find places where step index jumps
        start = 0
        for gap in gaps:
            end = gap + 1   # include the point before the gap
            new_branches.append({
                'Ma': br_sorted['Ma'][start:end],
                'real': br_sorted['real'][start:end],
                'imag': br_sorted['imag'][start:end]
            })
            start = end
        # Last segment
        new_branches.append({
            'Ma': br_sorted['Ma'][start:],
            'real': br_sorted['real'][start:],
            'imag': br_sorted['imag'][start:]
        })
    return new_branches

#%% format_symlog() - Helper function for axis labels on plots
def format_symlog(x, pos):
    if abs(x) < 1e-12:
        return '0'
    if abs(x) >= 1e6 or (abs(x) <= 1e-6 and x != 0):
        return f'{x:.1e}'
    else:
        return f'{x:g}'

#%% plot_branch_with_colors()
def plot_branch_with_colors(ax, branch, color_real, color_complex, tol=DEFAULT_IMAG_TOL, marker=None, markevery=None):
    """
    Plot a branch, splitting at real/complex transitions, and add
    short connector lines between adjacent segments to close gaps.

    `marker`/`markevery` add markers to the lines (useful to tell curves
    apart in black-and-white prints); None leaves plain lines.
    """
    sort_idx = np.argsort(branch['Ma'])
    Ma_br   = branch['Ma'][sort_idx]
    real_br = branch['real'][sort_idx]
    imag_br = branch['imag'][sort_idx]

    real_mask = np.abs(imag_br) < tol
    change_idx = np.where(np.diff(real_mask.astype(int)) != 0)[0] + 1
    segments = np.split(np.arange(len(Ma_br)), change_idx)

    for seg in segments:
        if len(seg) == 0:
            continue
        seg_is_real = real_mask[seg[0]]
        x = real_br[seg]
        y = Ma_br[seg]
        if seg_is_real:
            ax.plot(x, y, color=color_real, linewidth=1.5, linestyle='-.', marker=marker, markevery=markevery)
        else:
            ax.plot(x, y, color=color_complex, linewidth=0.8, marker=marker, markevery=markevery)

    for i in range(len(segments) - 1):
        seg1 = segments[i]
        seg2 = segments[i + 1]
        if len(seg1) == 0 or len(seg2) == 0:
            continue
        idx1 = seg1[-1]
        idx2 = seg2[0]
        if idx2 == idx1 + 1:
            if real_mask[idx1] or real_mask[idx2]:
                ax.plot([real_br[idx1], real_br[idx2]],
                        [Ma_br[idx1], Ma_br[idx2]],
                        color=color_real, linewidth=1.5, linestyle='-.', marker=marker, markevery=markevery)
            else:
                ax.plot([real_br[idx1], real_br[idx2]],
                        [Ma_br[idx1], Ma_br[idx2]],
                        color=color_complex, linewidth=0.8, marker=marker, markevery=markevery)

#%% plot_branch_segments()
def plot_branch_segments(ax, branch, tol=DEFAULT_IMAG_TOL): # Plot each branch, splitting into real/complex segments
    """
    Plot a branch, splitting at real/complex transitions, and add
    short connector lines between adjacent segments to close gaps.
    """
    # Ensure sorted by Ma
    sort_idx = np.argsort(branch['Ma'])
    Ma_br   = branch['Ma'][sort_idx]
    real_br = branch['real'][sort_idx]
    imag_br = branch['imag'][sort_idx]

    real_mask = np.abs(imag_br) < tol
    # Find indices where the real/complex mask changes
    change_idx = np.where(np.diff(real_mask.astype(int)) != 0)[0] + 1
    segments = np.split(np.arange(len(Ma_br)), change_idx)

    for seg in segments:
        if len(seg) == 0:
            continue
        seg_is_real = real_mask[seg[0]]
        x = real_br[seg]
        y = Ma_br[seg]
        if seg_is_real:
            ax.plot(x, y, color='blue', linewidth=0.8)
        else:
            ax.plot(x, y, color='purple', linewidth=0.8, linestyle='--')

    # Add connectors between adjacent segments
    for i in range(len(segments) - 1):
        seg1 = segments[i]
        seg2 = segments[i + 1]
        if len(seg1) == 0 or len(seg2) == 0:
            continue
        # These should be consecutive indices if split at change points
        idx1 = seg1[-1]
        idx2 = seg2[0]
        if idx2 == idx1 + 1:
            # Draw a short line from last point of seg1 to first point of seg2
            # Use the style of the first segment (or second, your choice)
            if real_mask[idx1] or real_mask[idx2]:
                ax.plot([real_br[idx1], real_br[idx2]], [Ma_br[idx1], Ma_br[idx2]], color='blue', linewidth=0.8)
            else:
                ax.plot([real_br[idx1], real_br[idx2]], [Ma_br[idx1], Ma_br[idx2]], color='purple', linewidth=0.8, linestyle='--')

#%% plot_coefficients()
def plot_coefficients(eigvals, eigvecs, target=0.0+0.0j, title=None, language='English', save_file=None):
    """
    Plot |coefficient|^2 vs index for each field for the eigenvector whose eigenvalue is closest to `target`.

    If `target` is complex, the nearest eigenvalue in the complex plane is selected.
    If `target` is real (int or float), the eigenvalue with the smallest absolute difference
    between its real part and `target` is selected.

    `language` selects the plot label language: 'English' (default) or 'Russian'.
    `save_file` : if not None, the figure is also saved to this filename.
    """
    labels = PLOT_LABELS[language]

    # Determine if target is complex or real
    is_complex_target = isinstance(target, complex)  # includes np.complex128

    if is_complex_target:
        distances = np.abs(eigvals - target)
        idx = np.argmin(distances)
        selected_eval = eigvals[idx]
        distance_label = f"|λ - target| = {distances[idx]:.3e}"
    else:
        # Real target: find eigenvalue with real part closest to target
        real_distances = np.abs(eigvals.real - target)
        idx = np.argmin(real_distances)
        selected_eval = eigvals[idx]
        distance_label = f"|Re(λ) - target| = {real_distances[idx]:.3e}"

    print(f"Selected eigenvalue: {selected_eval:.6f}  ({distance_label})")

    # Recover N from eigenvector size
    vec = eigvecs[:, idx]
    M_total = len(vec)
    M_coeff = M_total // 3                     # number of coefficients (4*(N+1))
    N = M_coeff // 4 - 1                       # number of basis functions per variable
    L = N + 1
    c = vec[:M_coeff]
    coeffs = {
        'U_r':     c[0:L],
        'U_theta': c[L:2*L],
        'U_phi':   c[2*L:3*L],
        'tau':     c[3*L:4*L]
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()
    fields = list(coeffs.keys())
    for i, field in enumerate(fields):
        ax = axes[i]
        coeff = coeffs[field]
        ax.semilogy(np.abs(coeff)**2, 'o-', markersize=4)
        ax.set_xlabel(labels['coeff_index'])
        ax.set_ylabel(r'$|c_j|^2$')
        ax.set_title(field)
        ax.grid(True, linestyle='--', alpha=0.6)
    plt.suptitle(title or labels['coeff_decay_title'].format(eval=selected_eval, N=N))
    plt.tight_layout()
    if save_file is not None:
        plt.savefig(save_file)
    plt.show()
    return idx, coeffs

#%% plot_eigenfunction()
def plot_eigenfunction(eigvals, eigvecs, A, Pr, m, target=0.0+0.0j, grid_points=None, language='English', save_file=None):
    """
    Plot real and imaginary parts of each eigenfunction versus θ (0 ≤ θ ≤ π/2).

    The mapping between x and θ is x = 2*cos(θ) - 1.
    The eigenvector is selected using the same logic as in residuals():
    if target is complex, choose eigenvalue closest in complex plane;
    if target is real, choose eigenvalue with real part closest to target.

    Normalisation:
      1. Scale all components so that
           ∫_0^{π/2} (|u_r|² + |u_φ|² + |u_θ|²) sin θ dθ = 1.
      2. Multiply by a global phase factor so that Im(u_r(θ=0)) = 0.

    Parameters
    ----------
    eigvals : (n_evals,) complex ndarray
        All computed eigenvalues.
    eigvecs : (3M, n_evals) complex ndarray
        Corresponding eigenvectors.
    A, Pr, m : float, float, int
        Physical parameters (unused, kept for consistency).
    target : complex or float, optional
        Target eigenvalue value. Default 0.0+0.0j.
    grid_points : int, optional
        Number of θ points. If None, set to round(N * π²).
    language : str, optional
        Plot label language: 'English' (default) or 'Russian'.
    save_file : str, optional
        If not None, the figure is also saved to this filename.
    """
    if len(eigvals) == 0:
        print("No eigenvalues provided.")
        return

    # Determine N from eigenvector size
    M_total = eigvecs.shape[0]
    M_coeff = M_total // 3                     # 4*(N+1)
    N = M_coeff // 4 - 1

    # Set number of θ points
    if grid_points is None:
        grid_points = int(round(N * np.pi * np.pi))
        grid_points = max(10, grid_points)

    # Select eigenvector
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
    print(f"Selected eigenvalue: {s:.6f}  ({dist_info})")

    c = vec[:M_coeff] # Coefficient vector (first M_coeff entries)

    # θ grid and corresponding x grid
    theta_grid = np.linspace(0, np.pi/2, grid_points)
    x_grid = 2 * np.cos(theta_grid) - 1

    basis_grid = [basis_data(x_grid, N, iv) for iv in range(4)] # Precompute basis values on x_grid for each variable
    field_names = ['U_r', 'U_theta', 'U_phi', 'tau'] # Field names

    # Reconstruct fields (function values only)
    fields = {}   # fields[var_idx] = complex array on grid
    for var_idx in range(4):
        coeffs = c[var_idx*(N+1):(var_idx+1)*(N+1)]
        basis = basis_grid[var_idx]          # shape (grid_points, N+1, 4)
        values = np.sum(coeffs[None, :] * basis[:, :, 0], axis=1)
        fields[var_idx] = values

    # --- Normalisation step 1: energy integral = 1 ---
    # Indices: 0 = U_r, 1 = U_theta, 2 = U_phi, 3 = tau
    energy = (np.abs(fields[0])**2 + np.abs(fields[1])**2 + np.abs(fields[2])**2) * np.sin(theta_grid)
    I = np.trapezoid(energy, theta_grid)  # integrate over θ from 0 to π/2

    if I > 1e-30:
        norm_factor = 1.0 / np.sqrt(I)
        for var_idx in range(4):
            fields[var_idx] *= norm_factor
        print(f"Normalisation: I = {I:.6e}, scaling factor = {norm_factor:.6e}")
    else:
        print("Warning: energy integral is zero; no scaling applied.")

    # --- Normalisation step 2: Im(u_r(θ=0)) = 0 ---
    # θ=0 corresponds to x=1, first element in the grid
    u_r_at_0 = fields[0][0]
    if abs(u_r_at_0) > 1e-12:
        phase = np.angle(u_r_at_0)
        phase_factor = np.exp(-1j * phase)
        for var_idx in range(4):
            fields[var_idx] *= phase_factor
        print(f"Phase correction: φ = {phase:.6e}, multiplier = exp(-i·{phase:.6e})")
    else:
        print("u_r(θ=0) ≈ 0; phase correction not applied (Im already 0).")

    # Plot
    labels = PLOT_LABELS[language]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for i, var_idx in enumerate(range(4)):
        ax = axes[i]
        field_vals = fields[var_idx]
        ax.plot(theta_grid, field_vals.real, label='Re', linewidth=1.5)
        ax.plot(theta_grid, field_vals.imag, label='Im', linewidth=1.5, linestyle='--')
        ax.set_xlabel('θ')
        ax.set_ylabel(labels['amplitude'])
        ax.set_title(field_names[var_idx])
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend()

    plt.suptitle(labels['eigenfunctions_title'].format(s=s, N=N))
    plt.tight_layout()
    if save_file is not None:
        plt.savefig(save_file)
    plt.show()

