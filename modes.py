#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
modes.py - eigenvector post-processing: basis evaluation and spurious-mode cleanup.

Functions: basis_data, smooth_eigvec, filter_eigenvalues, sort_and_truncate,
match_spectra. Pure numpy; constants come from config.py.
"""
import numpy as np

from config import (
    DEFAULT_THRESHOLD, DEFAULT_MATCH_TOL,
    DEFAULT_ALPHA_VELOCITY, DEFAULT_P_VELOCITY,
    DEFAULT_ALPHA_TEMP, DEFAULT_P_TEMP,
)

#%% basis_data() + Precompute basis values and derivatives at all needed points
def basis_data(points, N, var_idx):
    """
    For a given set of points, return array of shape (len(points), N+1, 4)
    where last axis holds (value, 1st deriv, 2nd deriv, 3rd deriv) for each basis function j at each point.

    Uses Chebyshev recurrence:
        T_0 = 1,  T_1 = x,  T_{j+1} = 2x T_j - T_{j-1}
        T'_0 = 0, T'_1 = 1, T'_{j+1} = 2 T_j + 2x T'_j - T'_{j-1}
        T''_{j+1}  = 4 T'_j  + 2x T''_j  - T''_{j-1}
        T'''_{j+1} = 6 T''_j + 2x T'''_j - T'''_{j-1}

    If var_idx == 1 (U_theta), basis is (1+x) * T_j(x).
    """
    x = np.asarray(points, dtype=float)
    npt = len(x)

    T    = np.zeros((npt, N + 1))
    Td   = np.zeros((npt, N + 1))
    Tdd  = np.zeros((npt, N + 1))
    Tddd = np.zeros((npt, N + 1))

    T[:, 0] = 1.0
    if N >= 1:
        T[:, 1]    = x
        Td[:, 1]   = 1.0

    for j in range(1, N):
        T[:, j+1]    = 2.0 * x * T[:, j]      - T[:, j-1]
        Td[:, j+1]   = 2.0 * T[:, j] + 2.0 * x * Td[:, j]    - Td[:, j-1]
        Tdd[:, j+1]  = 4.0 * Td[:, j] + 2.0 * x * Tdd[:, j]  - Tdd[:, j-1]
        Tddd[:, j+1] = 6.0 * Tdd[:, j] + 2.0 * x * Tddd[:, j] - Tddd[:, j-1]

    data = np.zeros((npt, N + 1, 4))
    if var_idx == 1:  # U_theta: (1+x) * T_j(x)
        opx = (1.0 + x)[:, None]
        data[:, :, 0] = opx * T
        data[:, :, 1] = T + opx * Td
        data[:, :, 2] = 2.0 * Td + opx * Tdd
        data[:, :, 3] = 3.0 * Tdd + opx * Tddd
    else:  # U_r, U_phi, tau: T_j(x)
        data[:, :, 0] = T
        data[:, :, 1] = Td
        data[:, :, 2] = Tdd
        data[:, :, 3] = Tddd
    return data

#%% smooth_eigvec()
def smooth_eigvec(evecs,
                  alpha_velocity=DEFAULT_ALPHA_VELOCITY,
                  p_velocity=DEFAULT_P_VELOCITY,
                  alpha_temp=DEFAULT_ALPHA_TEMP,
                  p_temp=DEFAULT_P_TEMP):
    """
    Apply exponential spectral filter to the coefficient part of eigenvectors.

    The eigenvectors are assumed to have length 3M, where M = 4*(N+1),
    coming from the linearization of a cubic polynomial eigenvalue problem.
    Only the first M components correspond to the Chebyshev coefficients;
    they are filtered. The remaining 2M components (λc and λ²c) are left
    unchanged.

    Two independent filter settings are used:
      - Velocity fields (U_r, U_theta, U_phi, field indices 0..2) use
        (alpha_velocity, p_velocity).
      - Temperature field (tau, field index 3) uses (alpha_temp, p_temp).

    The filter applied to coefficient j of field k is

        sigma_j = exp(-alpha_k * (j / N) ** (2 * p_k)),

    where N is the number of basis functions per field (L - 1). The
    parameter alpha controls the strength of the damping, and p controls
    the sharpness of the cutoff at high j.

    Parameters
    ----------
    evecs : (3M, n_evals) complex ndarray
        Eigenvectors as returned by eig(C_left, C_right).
    alpha_velocity : float, optional
        Filter strength parameter for the three velocity fields.
        Default is DEFAULT_ALPHA_VELOCITY.
    p_velocity : int, optional
        Filter order for the three velocity fields.
        Default is DEFAULT_P_VELOCITY.
    alpha_temp : float, optional
        Filter strength parameter for the temperature field tau.
        Default is DEFAULT_ALPHA_TEMP.
    p_temp : int, optional
        Filter order for the temperature field tau.
        Default is DEFAULT_P_TEMP.

    Returns
    -------
    filtered_evecs : (3M, n_evals) complex ndarray
        Eigenvectors with filtered coefficient blocks. The blocks for
        lambda*c and lambda^2*c are left untouched, as they are not
        independent degrees of freedom.
    """
    n_rows, n_evals = evecs.shape

    # Check that the size corresponds to cubic linearization (3M)
    if n_rows % 3 != 0:
        raise ValueError("Eigenvector length must be divisible by 3 for cubic linearization.")

    M = n_rows // 3          # number of Chebyshev coefficients (4*(N+1))
    if M % 4 != 0:
        raise ValueError("M must be divisible by 4 (one block per variable).")

    L = M // 4               # coefficients per field
    N = L - 1                # number of basis functions

    # Build the filters for velocity and temperature fields separately
    j = np.arange(L)  # 0..N
    sigma_velocity = np.exp(-alpha_velocity * (j / N) ** (2 * p_velocity))
    sigma_temp     = np.exp(-alpha_temp     * (j / N) ** (2 * p_temp))

    # Assemble the full-length weight vector in field order:
    #   field 0: U_r        -> velocity
    #   field 1: U_theta    -> velocity
    #   field 2: U_phi      -> velocity
    #   field 3: tau        -> temperature
    sigma = np.concatenate([sigma_velocity, sigma_velocity, sigma_velocity, sigma_temp])

    # Copy eigenvectors and apply filtering to the first M rows
    # (the coefficient block). The remaining 2M rows correspond to
    # lambda*c and lambda^2*c and are left unchanged.
    filtered = np.copy(evecs)
    filtered[:M, :] *= sigma[:, None]   # broadcasting over columns

    return filtered

#%% def filter_eigenvalues()
def filter_eigenvalues(eigvals, eigvecs, threshold=DEFAULT_THRESHOLD, min_fields_ok=3):
    """
    Filter eigenvalues/eigenvectors:
      1. Keep only eigenvalues with |λ| ≤ median(|λ|)
      2. Keep only eigenvalues with |Re(λ)| ≤ N and |Im(λ)| ≤ N
      3. For each eigenvector, check coefficient decay in each field (first N/4 vs next N/4).
         A mode is kept if at least `min_fields_ok` fields pass the ratio test.

    Parameters
    ----------
    eigvals, eigvecs : as before
    threshold : float, optional
        Minimum allowed ratio (lower/upper) for a field to be considered "good".
    min_fields_ok : int, optional
        Minimum number of fields (out of 4) that must pass the ratio test for a mode to be kept.
        Default is 3.
    """
    if len(eigvals) == 0:
        return np.array([]), np.array([]).reshape(eigvecs.shape[0], 0)

    # --- Primary filter: |λ| ≤ median ---
    abs_vals = np.abs(eigvals)
    median_abs = np.median(abs_vals)
    keep_median = abs_vals <= median_abs
    eigvals_med = eigvals[keep_median]
    eigvecs_med = eigvecs[:, keep_median]

    if len(eigvals_med) == 0:
        return np.array([]), np.array([]).reshape(eigvecs.shape[0], 0)

    # --- Secondary filter: |Re(λ)| ≤ N, |Im(λ)| ≤ N ---
    M_total = eigvecs_med.shape[0]
    M_coeff = M_total // 3
    N = M_coeff // 4 - 1
    keep_real_imag = (np.abs(eigvals_med.real) <= N) & (np.abs(eigvals_med.imag) <= N)
    eigvals_ri = eigvals_med[keep_real_imag]
    eigvecs_ri = eigvecs_med[:, keep_real_imag]

    if len(eigvals_ri) == 0:
        return np.array([]), np.array([]).reshape(eigvecs.shape[0], 0)

    # --- Coefficient decay filter (at least min_fields_ok fields pass) ---
    L = N + 1
    seg = max(1, int(np.ceil(N / 4)))
    slices = [slice(0, L), slice(L, 2*L), slice(2*L, 3*L), slice(3*L, 4*L)]

    keep = []
    for i in range(len(eigvals_ri)):
        c = eigvecs_ri[:M_coeff, i]
        ok_count = 0
        for sl in slices:
            coeffs = c[sl]
            lower = coeffs[:seg]
            upper = coeffs[seg:2*seg]
            lower_norm = np.sum(np.abs(lower)**2)
            upper_norm = np.sum(np.abs(upper)**2)
            ratio = lower_norm / upper_norm if upper_norm > 1e-30 else 1e30
            if ratio >= threshold:
                ok_count += 1
        if ok_count >= min_fields_ok:
            keep.append(i)

    filtered_vals = eigvals_ri[keep]
    filtered_vecs = eigvecs_ri[:, keep]
    return filtered_vals, filtered_vecs

#%% def sort_and_truncate()
def sort_and_truncate(eigvals, eigvecs, max_real_abs=9000.0, only_positive_imag=True):
    """
    Filter, sort, and normalize eigenvalues/eigenvectors.

    Filters applied:
      1. |Re(λ)| ≤ max_real_abs
      2. |Re(λ)| ≤ N
      3. |Im(λ)| ≤ N
      4. (optional) Im(λ) ≥ -1e-3   (if only_positive_imag=True)

    Sorting: by real part ascending.

    Normalization (applied to each eigenvector):
      - scale so that ∫_0^{π/2} (|u_r|² + |u_φ|² + |u_θ|²) sin θ dθ = 1
      - rotate global phase so that Im(u_r(θ=0)) = 0

    Parameters
    ----------
    eigvals : (n_evals,) complex ndarray
    eigvecs : (3M, n_evals) complex ndarray
        Eigenvectors from linearization.
    max_real_abs : float, optional
        Keep only eigenvalues with |Re(λ)| ≤ max_real_abs.
    only_positive_imag : bool, optional
        If True, discard eigenvalues with Im(λ) < -1e-3.

    Returns
    -------
    sorted_vals : (n_filtered,) complex ndarray
    sorted_vecs : (3M, n_filtered) complex ndarray
        Filtered, sorted, normalized eigenvectors.
    """
    if len(eigvals) == 0:
        return np.array([]), np.array([]).reshape(eigvecs.shape[0], 0)

    # Determine N from eigenvector size
    M_total = eigvecs.shape[0]
    M_coeff = M_total // 3                     # 4*(N+1)
    N = M_coeff // 4 - 1

    # --- Filters ---
    mask = np.abs(eigvals.real) <= max_real_abs
    mask &= np.abs(eigvals.real) <= N
    mask &= np.abs(eigvals.imag) <= N
    if only_positive_imag:
        mask &= eigvals.imag >= -1e-3

    vals_keep = eigvals[mask]
    vecs_keep = eigvecs[:, mask]

    if len(vals_keep) == 0:
        return np.array([]), np.array([]).reshape(eigvecs.shape[0], 0)

    # Sort by real part
    idx = np.argsort(vals_keep.real)
    sorted_vals = vals_keep[idx]
    sorted_vecs = vecs_keep[:, idx]

    # --- Normalization of each eigenvector ---
    # Grid for normalization (θ from 0 to π/2)
    n_points = max(200, int(round(N * np.pi * np.pi)))
    theta = np.linspace(0, np.pi/2, n_points)
    x_norm = 2 * np.cos(theta) - 1
    basis_norm = [basis_data(x_norm, N, iv) for iv in range(4)]

    # Point for θ=0 (x=1) to evaluate u_r
    x_one = np.array([1.0])
    basis_one_u_r = basis_data(x_one, N, 0)   # var_idx=0 for U_r

    n_evals = len(sorted_vals)
    for i in range(n_evals):
        c = sorted_vecs[:M_coeff, i].copy()

        # Compute velocity fields (u_r, u_theta, u_phi) on normalization grid
        vel = []
        for var_idx in range(3):   # indices 0,1,2 correspond to U_r, U_theta, U_phi
            coeffs = c[var_idx*(N+1):(var_idx+1)*(N+1)]
            values = np.sum(coeffs[None, :] * basis_norm[var_idx][:, :, 0], axis=1)
            vel.append(values)

        # Energy integral
        energy = (np.abs(vel[0])**2 + np.abs(vel[1])**2 + np.abs(vel[2])**2) * np.sin(theta)
        I = np.trapezoid(energy, theta)

        # Phase correction based on u_r(θ=0)
        u_r_theta0 = np.sum(c[0*(N+1):1*(N+1)] * basis_one_u_r[0, :, 0])
        phase_factor = 1.0
        if abs(u_r_theta0) > 1e-12:
            phase = np.angle(u_r_theta0)
            phase_factor = np.exp(-1j * phase)

        tmp = 1.0 / np.sqrt(I) if I > 1e-30 else 1
        total_factor = tmp * phase_factor # Combined scaling factor

        sorted_vecs[:, i] *= total_factor # Apply to the whole eigenvector (all 3 blocks)

    return sorted_vals, sorted_vecs

#%% match_spectra()
def match_spectra(eigvals1, eigvecs1, eigvals2, eigvecs2, tol=DEFAULT_MATCH_TOL):
    """
    Keep only eigenvalues/eigenvectors from the first set that have a close match
    in the second set (within `tol`).
    """
    matched_idx = []
    for i, ev in enumerate(eigvals1):
        distances = np.abs(eigvals2 - ev)
        if np.min(distances) < tol:
            matched_idx.append(i)
    return eigvals1[matched_idx], eigvecs1[:, matched_idx]

