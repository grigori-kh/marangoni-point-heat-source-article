#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grid_scan.py - brute-force collocation-grid search (finished experiment).

Standalone experiment module. It imports the core (navier_stokes_periodic)
for compute_spectrum / post-processing / find_a, but the core never imports
this module, so the dependency is one-way.

Importing this module runs the core's top-level code once (symbolic
derivation plus the two demo spectrum computations and the matrices.txt
write) - the same cost as running the original script.

Layout:
    1. config generation   (build_grid_specs, make_grid_configs_full, make_grid_configs)
    2. scan engine         (_scan_grid_worker, scan_grids)
    3. result I/O          (load_scan_results, save_results)
    4. scoring / reporting (TRUE_LAMBDA, parse_filename, score_pool, print_report)
    5. experiment drivers  (the `if False:` blocks at the bottom)

Flip one driver block to `if True:` to rerun that experiment. The trailing
aggregation report runs when the module is executed directly.
"""
import os
import time
import io
import ast
import re
import glob
import pickle
import itertools
import multiprocessing
from collections import defaultdict
from contextlib import redirect_stdout

import numpy as np

from navier_stokes_periodic import (
    compute_spectrum,   # assembles A0..A3 and solves the polynomial eigenproblem -> (evals, evecs, A0, A1, A2, A3)
    match_spectra,      # keeps eigenvalues of set 1 that have a match in set 2 within tol
    smooth_eigvec,      # exponential spectral filter sigma_j = exp(-alpha*(j/N)^(2*p)) on the coefficient block
    filter_eigenvalues, # drops spurious modes: |lambda|<=median, |Re|,|Im|<=N, coefficient-decay ratio
    sort_and_truncate,  # filters, sorts by Re(lambda), normalizes to unit energy and fixes global phase
    residuals,          # normalized ODE residuals for the eigenmode closest to target -> 5 RMS values
    find_a,             # solves A from Ma = integral(A, Pr) via Brent's method
    CPU_PROCESSES,      # number of physical CPU cores (one parallel worker per core)
    DEFAULT_MATCH_TOL,  # tolerance for matching spectra between N and N+1
    DEFAULT_THRESHOLD,  # spurious-mode filter: min ratio of lower/upper coefficient energy
)

# ======================================================================
# 1. Config generation
# ======================================================================

def build_grid_specs(include_simple=True,
                     include_jacobi=True,
                     include_mapped=True,
                     alpha_vals=None, beta_vals=None, mapped_betas=None,
                     mapped_side='minus', mapped_base='lobatto'):
    """
    Build a list of single grid specs (one per equation).

    Each spec is either a str (simple grid kind) or a tuple
    ('gauss_jacobi' | 'mapped_cheb', {params}).
    """
    specs = []
    if include_simple:
        specs += ['radau_minus', 'radau_plus', 'gauss', 'lobatto']
    if include_jacobi:
        if alpha_vals is None:
            alpha_vals = np.round(np.arange(-0.9, 0.95, 0.1), 2)
        if beta_vals is None:
            beta_vals = np.round(np.arange(-0.9, 0.95, 0.1), 2)
        for a in alpha_vals:
            for b in beta_vals:
                if a <= -1.0 or b <= -1.0:
                    continue
                if abs(a + b + 1.0) < 1e-9:
                    continue
                specs.append(('gauss_jacobi', {'alpha': float(a), 'beta': float(b)}))
    if include_mapped:
        if mapped_betas is None:
            mapped_betas = np.round(np.arange(0.0, 10.05, 0.1), 2)
        for bb in mapped_betas:
            if bb < 0.0:
                continue
            specs.append(('mapped_cheb',
                          {'side': mapped_side, 'beta': float(bb),
                           'base': mapped_base}))
    # deduplicate
    seen = set()
    out = []
    for s in specs:
        k = repr(s)
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out

def make_grid_configs_full(specs_cont, specs_ns, specs_therm):
    """
    Full Cartesian product of three independent lists of grid specs.

    Returns a list of (grid_cont, grid_ns, grid_therm).
    """
    return list(itertools.product(specs_cont, specs_ns, specs_therm))

def make_grid_configs(alpha_vals, beta_vals, mapped_betas,
                      include_simple=True,
                      mapped_side='minus',
                      mapped_base='lobatto',
                      grid_therm_fixed=None):
    """
    Generate a list of grid configurations (grid_cont, grid_ns, grid_therm).

    All three grid specs default to the same value; if grid_therm_fixed is
    given, the thermal grid is held fixed at that value while cont/ns vary.

    Parameters
    ----------
    alpha_vals : iterable of float
    beta_vals : iterable of float
    mapped_betas : iterable of float
    include_simple : bool
        Include radau_minus, radau_plus, gauss, lobatto.
    mapped_side : {'minus', 'plus'}
    mapped_base : {'lobatto', 'gauss', 'radau_minus', 'radau_plus'}
    grid_therm_fixed : str, tuple or None

    Returns
    -------
    configs : list of tuples (grid_cont, grid_ns, grid_therm)
    """
    configs = []

    def _push(spec):
        therm = grid_therm_fixed if grid_therm_fixed is not None else spec
        configs.append((spec, spec, therm))

    if include_simple:
        for kind in ('radau_minus', 'radau_plus', 'gauss', 'lobatto'):
            _push(kind)

    for alpha in alpha_vals:
        for beta in beta_vals:
            if alpha <= -1.0 or beta <= -1.0:
                continue
            spec = ('gauss_jacobi', {'alpha': float(alpha), 'beta': float(beta)})
            _push(spec)

    for b in mapped_betas:
        if b < 0.0:
            continue
        spec = ('mapped_cheb', {'side': mapped_side, 'beta': float(b), 'base': mapped_base})
        _push(spec)

    # Deduplicate (same string representation)
    seen = set()
    unique = []
    for c in configs:
        key = repr(c)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique

# ======================================================================
# 2. Scan engine
# ======================================================================

def _scan_grid_worker(args):
    """
    Worker for grid scan. Must be at module level (pickleable).

    args = dict with keys:
        'config'       : (grid_cont, grid_ns, grid_therm)
        'N'            : int
        'Pr', 'm', 'Ma': physical parameters
        'A_val'        : float (base-flow parameter, passed directly to residuals)
        'target'       : complex or float
        'use_parity'   : bool
        'match_tol'    : float
        'threshold'    : float (filter_eigenvalues)
        'max_real_abs' : float (sort_and_truncate)
        'smooth_alpha' : float (smooth_eigvec)
        'smooth_p'     : int
    """
    config          = args['config']
    N               = args['N']
    Pr              = args['Pr']
    m               = args['m']
    Ma              = args['Ma']
    A_val           = args['A_val']
    target          = args['target']
    use_parity      = args.get('use_parity', True)
    match_tol       = args.get('match_tol', DEFAULT_MATCH_TOL)
    threshold       = args.get('threshold', DEFAULT_THRESHOLD)
    max_real_abs    = args.get('max_real_abs', 9000.0)

    grid_cont, grid_ns, grid_therm = config

    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                # --- N ---
                eigvals_N, eigvecs_N, *_ = compute_spectrum(
                    N=N, Pr=Pr, m=m, Ma=Ma,
                    grid_cont=grid_cont, grid_ns=grid_ns, grid_therm=grid_therm
                )

                if use_parity:
                    eigvals_N1, eigvecs_N1, *_ = compute_spectrum(
                        N=N + 1, Pr=Pr, m=m, Ma=Ma,
                        grid_cont=grid_cont, grid_ns=grid_ns, grid_therm=grid_therm
                    )
                    evals_c, evecs_c = match_spectra(
                        eigvals_N, eigvecs_N, eigvals_N1, eigvecs_N1,
                        tol=match_tol
                    )
                else:
                    evals_c, evecs_c = eigvals_N, eigvecs_N

                if len(evals_c) == 0:
                    return {'skip': True, 'reason': 'no common eigenvalues',
                            'grid_cont': grid_cont, 'grid_ns': grid_ns,
                            'grid_therm': grid_therm}

                # --- smooth eigenvectors (identity if alpha=0) ---
                evecs_c = smooth_eigvec(evecs_c)

                # --- coefficient-decay filter ---
                evals_filt, evecs_filt = filter_eigenvalues( evals_c, evecs_c, threshold=threshold )
                if len(evals_filt) == 0:
                    return {'skip': True, 'reason': 'all filtered out',
                            'grid_cont': grid_cont, 'grid_ns': grid_ns,
                            'grid_therm': grid_therm}

                # --- sort and truncate ---
                evals_sorted, evecs_sorted = sort_and_truncate( evals_filt, evecs_filt, max_real_abs=max_real_abs )
                if len(evals_sorted) == 0:
                    return {'skip': True, 'reason': 'sort/truncate emptied',
                            'grid_cont': grid_cont, 'grid_ns': grid_ns,
                            'grid_therm': grid_therm}

                # --- residuals (normalized by equation scale) ---
                overall_rms, rms_c, rms_r, rms_t, rms_tm = residuals(
                    evals_sorted, evecs_sorted, A_val, Pr, m,
                    target=target,
                    plot_res=False, print_mean_square=False
                )

                # selected eigenvalue
                idx = int(np.argmin(np.abs(evals_sorted - target))) if isinstance(target, complex) else int(np.argmin(np.abs(evals_sorted.real - target)))
                selected_eval = evals_sorted[idx]

            return {
                'overall_rms': float(overall_rms),
                'rms_cont':    float(rms_c),
                'rms_r':       float(rms_r),
                'rms_theta':   float(rms_t),
                'rms_therm':   float(rms_tm),
                'eval':        selected_eval,
                'grid_cont':   grid_cont,
                'grid_ns':     grid_ns,
                'grid_therm':  grid_therm,
            }
        except Exception as e:
            return {'skip': True, 'reason': f'error: {e}',
                    'grid_cont': grid_cont, 'grid_ns': grid_ns,
                    'grid_therm': grid_therm}

def scan_grids(N, Pr, m, Ma, A_val, target, grid_configs,
               use_parity=True,
               match_tol=DEFAULT_MATCH_TOL,
               threshold=DEFAULT_THRESHOLD,
               max_real_abs=9000.0,
               cpu_threads=1,
               verbose=False,
               progress_every=1000):
    """
    Scan a list of grid configurations and return results sorted by overall RMS.

    progress_every : int
        If > 0 and cpu_threads > 1, print a progress message every
        `progress_every` completed configurations. Set to 0 to disable.
    """
    args_list = [{
        'config':       cfg,
        'N':            N,
        'Pr':           Pr,
        'm':            m,
        'Ma':           Ma,
        'A_val':        A_val,
        'target':       target,
        'use_parity':   use_parity,
        'match_tol':    match_tol,
        'threshold':    threshold,
        'max_real_abs': max_real_abs,
    } for cfg in grid_configs]

    total = len(args_list)

    if cpu_threads == 1:
        results = []
        for i, args in enumerate(args_list, 1):
            if verbose:
                print(f"[{i}/{total}] ", end="")
            res = _scan_grid_worker(args)
            if verbose:
                if res is None:
                    print("None")
                elif res.get('skip'):
                    print(f"skip: {res.get('reason', 'unknown')}")
                else:
                    print(f"RMS = {res['overall_rms']:.3e}")
            results.append(res)
            if progress_every and i % progress_every == 0:
                print(f"  scanned {i}/{total}")
    else:
        results = [None] * total
        t_start = time.time()
        with multiprocessing.Pool(processes=cpu_threads) as pool:
            for i, res in enumerate(
                    pool.imap_unordered(_scan_grid_worker, args_list, chunksize=1), 1):
                results[i - 1] = res
                if progress_every and i % progress_every == 0:
                    elapsed = time.time() - t_start
                    rate = i / elapsed if elapsed > 0 else 0.0
                    eta = (total - i) / rate if rate > 0 else float('nan')
                    print(f"  scanned {i}/{total}  "
                          f"({100.0*i/total:.1f}%)  "
                          f"elapsed {elapsed:.0f}s  "
                          f"ETA {eta:.0f}s")

    valid = [r for r in results if r is not None and not r.get('skipped') and not r.get('skip')]
    valid.sort(key=lambda x: (np.isnan(x['overall_rms']), x['overall_rms']))
    return valid, results

# ======================================================================
# 3. Result I/O
# ======================================================================

def load_scan_results(filename, verbose=False):
    """Load a grid-scan result file into a list of dicts.

    Expected line format (fields separated by 2+ whitespace):
        overall_rms  rms_cont  rms_r  rms_theta  rms_therm  eval_real  eval_imag
        grid_cont  grid_ns  grid_therm
    where the last three are Python literals (str or tuple).

    verbose : bool
        If True, print a message for each skipped line.
    """
    rows = []
    with open(filename) as f:
        for lineno, line in enumerate(f, 1):
            if line.startswith('#') or not line.strip():
                continue
            pieces = re.split(r'\s{2,}', line.strip())
            if len(pieces) < 10:
                if verbose:
                    print(f"  [skip line {lineno}]: expected 10 fields, got {len(pieces)}")
                continue
            if len(pieces) > 10:
                # A spec contained 2+ consecutive spaces internally.
                # Rejoin the overflow into the last field.
                pieces = pieces[:9] + ['  '.join(pieces[9:])]

            try:
                nums = [float(pieces[i]) for i in range(7)]
                specs = [ast.literal_eval(pieces[7 + i]) for i in range(3)]
            except (ValueError, SyntaxError) as e:
                if verbose:
                    print(f"  [skip line {lineno}]: parse error {e}")
                continue

            rows.append({
                'overall_rms': nums[0], 'rms_cont': nums[1], 'rms_r': nums[2],
                'rms_theta': nums[3], 'rms_therm': nums[4],
                'eval': complex(nums[5], nums[6]),
                'grid_cont': specs[0], 'grid_ns': specs[1], 'grid_therm': specs[2],
            })
    return rows

def save_results(filename, rows):
    """Write scan results (list of result dicts) to `filename` in the standard
    10-field format expected by load_scan_results."""
    with open(filename, 'w') as f:
        f.write("# overall_rms  rms_cont  rms_r  rms_theta  rms_therm  "
                "eval_real  eval_imag  grid_cont  grid_ns  grid_therm\n")
        for r in rows:
            f.write(
                f"{r['overall_rms']:.6e}  {r['rms_cont']:.6e}  {r['rms_r']:.6e}  "
                f"{r['rms_theta']:.6e}  {r['rms_therm']:.6e}  "
                f"{r['eval'].real:.8e}  {r['eval'].imag:.8e}  "
                f"{r['grid_cont']!r}  {r['grid_ns']!r}  {r['grid_therm']!r}\n"
            )

# ======================================================================
# 4. Scoring / reporting
# ======================================================================

# ---------- known true lambdas ----------
# (Pr, m, Ma) -> expected Re(lambda)
# Accuracy of these estimates is roughly +/- 0.2
TRUE_LAMBDA = {
    (7.0,  1,  100.0): -0.28,
    (7.0,  2,  100.0): -0.15,
    (7.0,  1,  1e5):   -0.85,
    (7.0,  2,  1e5):   -0.30,
    (7.0,  1, -1e5):   -0.30,
    # (7.0, 2, -1e5) unknown
    (14.5, 1,  100.0): -0.10,
    (14.5, 2,  100.0): -0.10,
    (14.5, 1,  1e5):   -0.80,
    (14.5, 2,  1e5):   -0.20,
    (14.5, 1, -1e5):   -0.50,
    # (14.5, 2, -1e5) unknown
}

# ---------- filename parser ----------
_FNAME_RE = re.compile(
    r'grid_scan_Ma=(?P<ma>[^_]+)_N=(?P<N>\d+)_m=(?P<m>\d+)_Pr=(?P<pr>[0-9.]+)\.txt')

def _parse_ma(s):
    return float(s.replace('p', '+').replace('m', '-'))

def parse_filename(fname):
    base = os.path.basename(fname)
    m = _FNAME_RE.match(base)
    if m is None:
        return None
    return {
        'ma': _parse_ma(m['ma']),
        'N':  int(m['N']),
        'm':  int(m['m']),
        'Pr': float(m['pr']),
    }

def grid_to_str(spec):
    if isinstance(spec, str):
        return spec
    if isinstance(spec, tuple) and len(spec) == 2:
        kind, params = spec
        parts = [kind] + [f"{k}={params[k]}" for k in sorted(params)]
        return '|'.join(parts)
    return str(spec)

# ---------- scoring ----------
def score_pool(pool, top_n=100, lambda_tol=0.25, imag_tol=0.05, verbose=False):
    """
    Score grid specs across a pool of (fname, params) tuples.

    For each file:
      1. Keep rows whose Re(λ) is within lambda_tol of the expected value
         and whose |Im(λ)| < imag_tol.
      2. Sort by overall_rms ascending.
      3. Take the top `top_n` rows and add rank-based weights
         w = 1/(rank+1) to each grid spec appearing there.

    Grids appearing in top positions across many files accumulate
    higher total score.
    """
    scores_cont   = defaultdict(float)
    scores_ns     = defaultdict(float)
    scores_therm  = defaultdict(float)
    scores_triple = defaultdict(float)

    n_used = 0
    n_skipped = 0
    per_file = []

    for fname, params in pool:
        if not os.path.exists(fname):
            n_skipped += 1
            continue
        rows = load_scan_results(fname)
        if not rows:
            n_skipped += 1
            continue

        lt = TRUE_LAMBDA.get((params['Pr'], params['m'], params['ma']))
        if lt is None:
            n_skipped += 1
            if verbose:
                print(f"  [skip] {os.path.basename(fname)}: unknown true λ")
            continue

        kept = [r for r in rows
                if abs(r['eval'].real - lt) < lambda_tol
                and abs(r['eval'].imag) < imag_tol]

        if len(kept) < 5:
            n_skipped += 1
            if verbose:
                print(f"  [skip] {os.path.basename(fname)}: "
                      f"only {len(kept)} rows in λ-window")
            continue

        kept.sort(key=lambda r: r['overall_rms'])
        top = kept[:top_n]

        for rank, r in enumerate(top):
            w = 1.0 / (rank + 1)
            scores_cont  [grid_to_str(r['grid_cont'])]  += w
            scores_ns    [grid_to_str(r['grid_ns'])]    += w
            scores_therm [grid_to_str(r['grid_therm'])] += w
            triple = (grid_to_str(r['grid_cont']),
                      grid_to_str(r['grid_ns']),
                      grid_to_str(r['grid_therm']))
            scores_triple[triple] += w

        n_used += 1
        per_file.append({
            'file': os.path.basename(fname),
            'n_rows_total': len(rows),
            'n_rows_kept': len(kept),
            'best_rms': top[0]['overall_rms'],
            'best_lambda': top[0]['eval'],
            'best_cont': top[0]['grid_cont'],
            'best_ns': top[0]['grid_ns'],
            'best_therm': top[0]['grid_therm'],
        })

    return {
        'cont':    sorted(scores_cont.items(),   key=lambda x: -x[1]),
        'ns':      sorted(scores_ns.items(),     key=lambda x: -x[1]),
        'therm':   sorted(scores_therm.items(),  key=lambda x: -x[1]),
        'triple':  sorted(scores_triple.items(), key=lambda x: -x[1]),
        'n_used':  n_used,
        'n_skipped': n_skipped,
        'per_file': per_file,
    }

# ---------- report printer ----------
def print_report(res, label, top_k=10, show_per_file=True):
    print(f"\n{'='*78}")
    print(f"  {label}")
    print(f"  files used: {res['n_used']},  skipped: {res['n_skipped']}")
    print(f"{'='*78}")

    def _print(top, header):
        print(f"\n  {header}")
        if not top:
            print("    (no data)")
            return
        max_score = top[0][1] if top[0][1] > 0 else 1.0
        for i, (spec, score) in enumerate(top[:top_k]):
            bar = '#' * int(round(24 * score / max_score))
            print(f"    {i+1:2d}.  score={score:8.2f}  {bar:<24s}  {spec}")

    _print(res['cont'],  "grid_cont ranking")
    _print(res['ns'],    "grid_ns ranking")
    _print(res['therm'], "grid_therm ranking")

    print(f"\n  Top grid triples (cont | ns | therm):")
    for i, (triple, score) in enumerate(res['triple'][:top_k]):
        print(f"    {i+1:2d}.  score={score:8.2f}")
        print(f"         cont  = {triple[0]}")
        print(f"         ns    = {triple[1]}")
        print(f"         therm = {triple[2]}")

    if show_per_file and res['per_file']:
        print(f"\n  Per-file best:")
        print(f"    {'file':<44s} {'kept':>5s} {'best_rms':>10s} "
              f"{'best λ':>16s}")
        for e in res['per_file']:
            print(f"    {e['file']:<44s} {e['n_rows_kept']:>5d} "
                  f"{e['best_rms']:>10.3e} {e['best_lambda']:>16.6f}")

# ======================================================================
# 5. Experiment drivers
# ======================================================================

# %% Diagonal scan (collocation grids for all equations are the same)
if False:
    N       = 35
    Pr_val  = 7
    m_val   = 1
    Ma_val  = 1e5                 # your value
    A_val   = find_a(Ma_val, Pr_val)   # or a known A
    target  = -0.4

    # Parameter ranges (step 0.1)
    alpha_vals   = np.round(np.arange(-0.9, 1.0, 0.1), 2)   # 19 values
    beta_vals    = np.round(np.arange(-0.9, 1.0, 0.1), 2)   # 19 values
    mapped_betas = np.round(np.arange(0.0, 10.1, 0.1), 2)   # 101 values

    configs = make_grid_configs(
        alpha_vals, beta_vals, mapped_betas,
        include_simple=True,
        mapped_side='minus',
        mapped_base='lobatto',
        grid_therm_fixed=None,     # thermal grid varies with the rest
    )

    print(f"Total grid configs: {len(configs)}")

    t0 = time.time()
    valid, all_results = scan_grids(
        N=N, Pr=Pr_val, m=m_val, Ma=Ma_val, A_val=A_val, target=target,
        grid_configs=configs,
        use_parity=True,
        cpu_threads=CPU_PROCESSES,
        verbose=False,
    )
    print(f"Scan finished in {time.time()-t0:.1f} s")
    print(f"Valid results: {len(valid)} / {len(configs)}")

    print("\nTop 20 configs by overall RMS:")
    for i, r in enumerate(valid[:20]):
        print(f"{i+1:3d}.  RMS={r['overall_rms']:.3e}   "
              f"λ={r['eval']:.6f}\n"
              f"       cont={r['grid_cont']}\n"
              f"       ns  ={r['grid_ns']}\n"
              f"       therm={r['grid_therm']}")

    # Also save all results to a file
    save_results('grid_scan_results.txt', valid)
    print("\nFull results saved to grid_scan_results.txt")

# %% Practical 3D scan: gauss_jacobi + simple grids only, no mapped_cheb
#    - over Ma, m, Pr, N combinations
if False:
    # ---------- parameter grid ----------
    Ma_list = [-1e5, 100, 1e5]
    m_list  = [1, 2]
    Pr_list = [7, 14.5]
    N_list  = [35, 51]
    target  = -0.5

    # ---------- focused grid specs (from previous scans) ----------
    alpha_vals = [-0.4, -0.3, 0.3]
    beta_vals  = [-0.9, -0.6, 0.0, 0.2, 0.4, 1.2, 1.4]

    specs_common = build_grid_specs(
        include_simple=True,
        include_jacobi=True,
        include_mapped=False,
        alpha_vals=alpha_vals,
        beta_vals=beta_vals,
    )
    specs_cont  = specs_common
    specs_ns    = specs_common
    specs_therm = specs_common
    configs = make_grid_configs_full(specs_cont, specs_ns, specs_therm)

    K = len(specs_common)
    total_combinations = len(Ma_list) * len(m_list) * len(Pr_list) * len(N_list)
    print(f"Specs per equation: {K}")
    print(f"Configs per combination: {len(configs):,}")
    print(f"Total combinations: {total_combinations}")
    print(f"Target: {target}")
    print()

    # ---------- helper for a filesystem-friendly Ma string ----------
    def ma_tag(Ma_val):
        s = f"{Ma_val:.3g}"
        # sanitize: replace '+' with 'p', '-' with 'm' to avoid weird chars
        return s.replace('+', 'p').replace('-', 'm')

    def out_filename(Ma_val, N, m_val, Pr_val):
        return (f"grid_scan_Ma={ma_tag(Ma_val)}_N={N}_m={m_val}"
                f"_Pr={Pr_val:.3g}.txt")

    # ---------- main loop ----------
    overall_t0 = time.time()
    combo_idx = 0

    for Ma_val in Ma_list:
        for m_val in m_list:
            for Pr_val in Pr_list:
                for N in N_list:
                    combo_idx += 1
                    out_name = out_filename(Ma_val, N, m_val, Pr_val)

                    print(f"\n{'='*70}")
                    print(f"[{combo_idx}/{total_combinations}] "
                          f"Ma={Ma_val:g}, m={m_val}, Pr={Pr_val:g}, N={N}")
                    print(f"  output file: {out_name}")

                    if os.path.exists(out_name):
                        print("  -> file exists, skipping")
                        continue

                    # --- compute A ---
                    A_val = find_a(Ma_val, Pr_val)
                    if A_val is None:
                        print("  -> find_a returned None, skipping")
                        continue
                    print(f"  A = {A_val:.6f}")

                    # --- run the scan ---
                    t0 = time.time()
                    try:
                        valid, all_results = scan_grids(
                            N=N, Pr=Pr_val, m=m_val, Ma=Ma_val, A_val=A_val,
                            target=target,
                            grid_configs=configs,
                            use_parity=True,
                            match_tol=DEFAULT_MATCH_TOL,
                            threshold=DEFAULT_THRESHOLD,
                            max_real_abs=9000.0,
                            cpu_threads=CPU_PROCESSES,
                            verbose=False,
                            progress_every=1000,
                        )
                    except Exception as e:
                        print(f"  -> scan_grids raised: {e}")
                        continue

                    dt = time.time() - t0
                    print(f"  Scan finished in {dt:.1f} s "
                          f"({dt/60:.1f} min), valid = {len(valid)} / {len(configs)}")

                    if len(valid) == 0:
                        print("  -> no valid results, not saving")
                        continue

                    # --- save ---
                    save_results(out_name, valid)
                    print(f"  -> saved {len(valid)} rows to {out_name}")

                    # --- print top-5 ---
                    print("  Top 5 configs:")
                    for i, r in enumerate(valid[:5]):
                        print(f"    {i+1}.  RMS={r['overall_rms']:.3e}  "
                              f"λ={r['eval']:.6f}")
                        print(f"       cont  ={r['grid_cont']}")
                        print(f"       ns    ={r['grid_ns']}")
                        print(f"       therm ={r['grid_therm']}")

    total_dt = time.time() - overall_t0
    print(f"\n{'='*70}")
    print(f"ALL DONE. Total elapsed: {total_dt:.1f} s "
          f"({total_dt/3600:.2f} hours)")

# %% 1D scan over grid_therm with fixed grid_cont and grid_ns
if False:
    N       = 35
    Pr_val  = 7
    m_val   = 1
    Ma_val  = -1e5
    target  = -0.3           # updated from the wide 2D scan
    A_val   = find_a(Ma_val, Pr_val)

    # ---------- fixed grids (best from previous scans) ----------
    fixed_cont = 'radau_minus'
    fixed_ns   = ('gauss_jacobi', {'alpha': -0.3, 'beta': 0.0})

    # ---------- grid_therm: broad 1D set ----------
    specs_therm = []

    # gauss_jacobi across the full meaningful (alpha, beta) plane
    alpha_vals = np.round(np.arange(-0.9, 2.55, 0.1), 2)   # 35 values
    beta_vals  = np.round(np.arange(-0.9, 2.55, 0.1), 2)   # 35 values
    for a in alpha_vals:
        for b in beta_vals:
            if a <= -1.0 or b <= -1.0:
                continue
            if abs(a + b + 1.0) < 1e-9:
                continue  # degenerate Jacobi case
            specs_therm.append(('gauss_jacobi', {'alpha': float(a), 'beta': float(b)}))

    specs_therm += ['radau_minus', 'radau_plus', 'gauss', 'lobatto'] # simple reference grids

    # mapped Chebyshev on both sides
    for side in ('minus', 'plus'):
        for bb in np.round(np.arange(0.0, 6.05, 0.1), 2):
            specs_therm.append(('mapped_cheb',
                                {'side': side, 'beta': float(bb), 'base': 'lobatto'}))

    print(f"specs_therm: {len(specs_therm)}")
    print(f"grid_cont  : {fixed_cont}")
    print(f"grid_ns    : {fixed_ns}")

    configs = [(fixed_cont, fixed_ns, s) for s in specs_therm]
    print(f"Total configs: {len(configs)}")

    with open('grid_configs_therm_1d.pkl', 'wb') as f:
        pickle.dump(configs, f)

    t0 = time.time()
    valid, _ = scan_grids(
        N=N, Pr=Pr_val, m=m_val, Ma=Ma_val, A_val=A_val, target=target,
        grid_configs=configs,
        use_parity=True,
        match_tol=DEFAULT_MATCH_TOL,
        threshold=DEFAULT_THRESHOLD,
        max_real_abs=9000.0,
        cpu_threads=CPU_PROCESSES,
        verbose=False,
    )
    print(f"Scan finished in {time.time() - t0:.1f} s")
    print(f"Valid results: {len(valid)} / {len(configs)}")

    # ---------- keep target mode only ----------
    rows_target = [r for r in valid
                   if abs(r['eval'].real - target) < 0.05
                   and abs(r['eval'].imag) < 1e-3]
    print(f"Rows with λ ≈ {target}: {len(rows_target)}")

    # ---------- save ----------
    save_results('grid_scan_therm_1d_all.txt', valid)
    save_results('grid_scan_therm_1d_target.txt', rows_target)

    # ---------- top-30 ----------
    rows_target_sorted = sorted(rows_target, key=lambda r: r['overall_rms'])
    print(f"\nTop 30 configs for λ ≈ {target}:")
    for i, r in enumerate(rows_target_sorted[:30]):
        print(f"{i+1:3d}.  RMS={r['overall_rms']:.3e}  λ={r['eval']:.6f}  "
              f"rms_therm={r['rms_therm']:.3e}\n"
              f"     therm={r['grid_therm']}")

    # ---------- 1D cuts ----------
    # By (alpha, beta) for gauss_jacobi: best RMS per beta
    by_beta = defaultdict(list)
    by_alpha = defaultdict(list)
    for r in rows_target:
        spec = r['grid_therm']
        if isinstance(spec, tuple) and spec[0] == 'gauss_jacobi':
            by_beta[spec[1]['beta']].append(r['overall_rms'])
            by_alpha[spec[1]['alpha']].append(r['overall_rms'])

    if by_beta:
        print("\nBest RMS per beta (gauss_jacobi, over all alpha):")
        for b in sorted(by_beta):
            print(f"  beta = {b:+.2f}   min RMS = {min(by_beta[b]):.4e}")

        print("\nBest RMS per alpha (gauss_jacobi, over all beta):")
        for a in sorted(by_alpha):
            print(f"  alpha = {a:+.2f}   min RMS = {min(by_alpha[a]):.4e}")

    # By mapped_cheb beta
    by_mapped = defaultdict(list)
    for r in rows_target:
        spec = r['grid_therm']
        if isinstance(spec, tuple) and spec[0] == 'mapped_cheb':
            key = (spec[1]['side'], spec[1]['beta'])
            by_mapped[key].append(r['overall_rms'])
    if by_mapped:
        print("\nBest RMS per mapped_cheb config:")
        for key in sorted(by_mapped):
            print(f"  {key}: min RMS = {min(by_mapped[key]):.4e}")

    # Simple grids
    for name in ('radau_minus', 'radau_plus', 'gauss', 'lobatto'):
        rms_list = [r['overall_rms'] for r in rows_target if r['grid_therm'] == name]
        if rms_list:
            print(f"\n  {name}: min RMS = {min(rms_list):.4e}")

# %% Filter grid scan results: keep only modes with -1.5 < Re(λ) < 0.5
if False:
    input_file  = 'grid_scan_3d_results.txt'
    output_file = 'grid_scan_3d_target.txt'

    re_min = -1.5
    re_max =  0.5

    rows = load_scan_results(input_file, verbose=True)
    print(f"Total rows loaded: {len(rows)}")

    rows_target = [r for r in rows if re_min < r['eval'].real < re_max]
    print(f"Rows with {re_min} < Re(λ) < {re_max}: {len(rows_target)}")

    rows_target_sorted = sorted(rows_target, key=lambda r: r['overall_rms'])

    save_results(output_file, rows_target_sorted)
    print(f"Saved {len(rows_target_sorted)} rows to {output_file}")

    print(f"\nTop 30 configs with {re_min} < Re(λ) < {re_max}:")
    for i, r in enumerate(rows_target_sorted[:30]):
        print(f"{i+1:3d}.  RMS={r['overall_rms']:.3e}  λ={r['eval']:.6f}\n"
              f"     cont  ={r['grid_cont']}\n"
              f"     ns    ={r['grid_ns']}\n"
              f"     therm ={r['grid_therm']}\n"
              f"     rms_cont={r['rms_cont']:.3e}  rms_r={r['rms_r']:.3e}  "
              f"rms_theta={r['rms_theta']:.3e}  rms_therm={r['rms_therm']:.3e}")

if __name__ == '__main__':
    # ---------- main ----------
    files = sorted(glob.glob('grid_scan_Ma=*_N=*_m=*_Pr=*.txt'))
    print(f"Found {len(files)} files")

    parsed = []
    for f in files:
        p = parse_filename(f)
        if p is None:
            print(f"  [unparseable] {os.path.basename(f)}")
            continue
        parsed.append((f, p))

    print(f"\nParsed {len(parsed)} files:")
    for f, p in parsed:
        print(f"  {os.path.basename(f):<52s}  "
              f"Ma={p['ma']:>8g}  N={p['N']:>3d}  m={p['m']}  Pr={p['Pr']:>5g}")

    # Pools: Ma=100 goes into both positive and negative
    pos_pool = [(f, p) for f, p in parsed if p['ma'] >= 100.0]
    neg_pool = [(f, p) for f, p in parsed if p['ma'] <= 100.0]
    all_pool = parsed

    print(f"\nPositive Ma pool: {len(pos_pool)} files  "
          f"(Ma >= 100, incl. Ma=100)")
    print(f"Negative Ma pool: {len(neg_pool)} files  "
          f"(Ma <= 100, incl. Ma=100)")
    print(f"All Ma pool:      {len(all_pool)} files")

    res_pos = score_pool(pos_pool, top_n=100, verbose=True)
    res_neg = score_pool(neg_pool, top_n=100, verbose=True)
    res_all = score_pool(all_pool, top_n=100, verbose=True)

    print_report(res_pos, "POSITIVE Ma   (Ma >= 100, includes Ma=100)")
    print_report(res_neg, "NEGATIVE Ma   (Ma <= 100, includes Ma=100)")
    print_report(res_all, "ALL Ma")
