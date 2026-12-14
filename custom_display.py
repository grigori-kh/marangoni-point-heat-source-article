#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sympy as sp
import re

from enum import IntEnum
class DisplayMode(IntEnum):
    NONE = 1
    PPRINT = 2
    DISPLAY = 3
    LATEX = 4
    PRINT = 5

# Global display mode flag
# NONE = 1 - no output
# PPRINT = 2 - SymPy's pprint - pseudographics
# DISPLAY = 3 - display (rendered LaTeX in notebook; fallback to printed LaTeX otherwise)
# LATEX = 4 - print LaTeX code
# PRINT = 5 - standard print() (string representation)
# set_display_mode(DisplayMode.DISPLAY)

DEFAULT_DISPLAY_MODE = DisplayMode.LATEX

sp.init_printing()

# ----------------------------------------------------------------------
# Lazy notebook detection (imports IPython only when actually needed)
# ----------------------------------------------------------------------
_in_notebook_cached = None

def _is_notebook():
    """Return True if running in a Jupyter notebook, False otherwise.
    The IPython import is performed lazily and the result is cached."""
    global _in_notebook_cached
    if _in_notebook_cached is None:
        try:
            from IPython import get_ipython
            ipython = get_ipython()
            _in_notebook_cached = ipython is not None and 'IPKernelApp' in ipython.config
        except Exception:
            # Any error (IPython not installed, no kernel, etc.) => not a notebook
            _in_notebook_cached = False
    return _in_notebook_cached

# ----------------------------------------------------------------------
# Unicode Greek to LaTeX mapping (comprehensive)
# ----------------------------------------------------------------------
UNICODE_TO_LATEX = {
    # Lowercase Greek letters
    'α': r'\alpha', 'β': r'\beta', 'γ': r'\gamma', 'δ': r'\delta',
    'ε': r'\varepsilon', 'ζ': r'\zeta', 'η': r'\eta', 'θ': r'\theta',
    'ι': r'\iota', 'κ': r'\kappa', 'λ': r'\lambda', 'μ': r'\mu',
    'ν': r'\nu', 'ξ': r'\xi', 'ο': r'o', 'π': r'\pi', 'ρ': r'\rho',
    'σ': r'\sigma', 'τ': r'\tau', 'υ': r'\upsilon', 'φ': r'\phi',
    'χ': r'\chi', 'ψ': r'\psi', 'ω': r'\omega',
    'ς': r'\varsigma', 'ϑ': r'\vartheta', 'ϕ': r'\varphi',
    'ϖ': r'\varpi', 'ϱ': r'\varrho', 'ϵ': r'\epsilon',

    # Uppercase Greek letters
    'Α': r'A', 'Β': r'B', 'Γ': r'\Gamma', 'Δ': r'\Delta',
    'Ε': r'E', 'Ζ': r'Z', 'Η': r'H', 'Θ': r'\Theta',
    'Ι': r'I', 'Κ': r'K', 'Λ': r'\Lambda', 'Μ': r'M',
    'Ν': r'N', 'Ξ': r'\Xi', 'Ο': r'O', 'Π': r'\Pi',
    'Ρ': r'P', 'Σ': r'\Sigma', 'Τ': r'T', 'Υ': r'\Upsilon',
    'Φ': r'\Phi', 'Χ': r'X', 'Ψ': r'\Psi', 'Ω': r'\Omega',

    # Mathematical symbols (additional Unicode)
    '∇': r'\nabla', '∂': r'\partial', '∆': r'\Delta',
    '∏': r'\prod', '∑': r'\sum', '∫': r'\int',
    '∞': r'\infty', '√': r'\sqrt', '≈': r'\approx',
    '≠': r'\neq', '≤': r'\leq', '≥': r'\geq',
    '±': r'\pm', '×': r'\times', '÷': r'\div',
    '·': r'\cdot', '∘': r'\circ',
    '∈': r'\in', '∉': r'\notin', '∩': r'\cap', '∪': r'\cup',
    '⊂': r'\subset', '⊃': r'\supset',
    '⊆': r'\subseteq', '⊇': r'\supseteq',
    '∝': r'\propto', '∼': r'\sim', '≡': r'\equiv', '∅': r'\emptyset',
    '∀': r'\forall', '∃': r'\exists',
    '∮': r'\oint', '∬': r'\iint', '∭': r'\iiint',
    '⋯': r'\dots', '⋅': r'\cdot', '‖': r'\Vert',
    '∴': r'\therefore', '∵': r'\because', '‒': '-',
    # Letterlike symbols
    'ℓ': r'\ell', 'ℏ': r'\hbar',
    'ℂ': r'\mathbb{C}', 'ℕ': r'\mathbb{N}', 'ℚ': r'\mathbb{Q}',
    'ℝ': r'\mathbb{R}', 'ℤ': r'\mathbb{Z}',

    # Subscripts (mapped to plain characters/commands – no leading '_')
    '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4',
    '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9',
    'ₐ': 'a', 'ₑ': 'e', 'ₕ': 'h', 'ᵢ': 'i', 'ⱼ': 'j',
    'ₖ': 'k', 'ₗ': 'l', 'ₘ': 'm', 'ₙ': 'n', 'ₒ': 'o',
    'ₚ': 'p', 'ᵣ': 'r', 'ₛ': 's', 'ₜ': 't', 'ᵤ': 'u', 'ᵥ': 'v',
    'ₓ': 'x', 'ᵦ': r'\beta', 'ᵧ': r'\gamma',
    'ᵩ': r'\phi', 'ᵪ': r'\chi', 'ᵨ': r'\rho',

    # Subscript operators
    '₊': '+', '₋': '-', '₌': '=',
    '₍': '(', '₎': ')',

    # Superscripts (mapped to plain characters/commands – no leading '^')
    '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
    '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
    '⁺': '+', '⁻': '-', '⁼': '=', '⁽': '(', '⁾': ')',
    'ᵃ': 'a', 'ᵇ': 'b', 'ᶜ': 'c', 'ᵈ': 'd', 'ᵉ': 'e',
    'ᶠ': 'f', 'ᵍ': 'g', 'ʰ': 'h', 'ⁱ': 'i', 'ʲ': 'j',
    'ᵏ': 'k', 'ˡ': 'l', 'ᵐ': 'm', 'ⁿ': 'n', 'ᵒ': 'o',
    'ᵖ': 'p', 'ʳ': 'r', 'ˢ': 's', 'ᵗ': 't', 'ᵘ': 'u',
    'ᵛ': 'v', 'ʷ': 'w', 'ˣ': 'x', 'ʸ': 'y', 'ᶻ': 'z',
    'ᵝ': r'\beta', 'ᵞ': r'\gamma', 'ᵟ': r'\delta',
    'ᵋ': r'\varepsilon', 'ᶿ': r'\theta', 'ᶥ': r'\iota',
    'ᶹ': r'\upsilon', 'ᵠ': r'\phi', 'ᵡ': r'\chi'
}

def unicode_to_latex(text):
    """Convert Unicode math text (Greek, sub/superscripts, operators) to LaTeX."""
    if not isinstance(text, str):
        return text

    result = text

    _base = r'[a-zA-Zα-ωΑ-Ω∇∂∆∑∏∫ℓℏ]'
    _sub = r'[₀-₉ₐ-ₓᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᵦᵧᵨᵩᵪ₊₋₌₍₎]'
    _sup = r'[⁰-⁹¹²³⁺⁻⁼⁽⁾ᵃ-ᶻᶿᶥ]'

    def _map(chars):
        return ''.join(UNICODE_TO_LATEX.get(c, c) for c in chars)

    # --- base + subscripts + superscripts mixed (e.g. uᵣᵗ) ---
    result = re.sub(
        f'({_base})({_sub}+)({_sup}+)',
        lambda m: f"{m.group(1)}_{{{_map(m.group(2))}}}^{{{_map(m.group(3))}}}",
        result)

    # --- base + subscripts (e.g. x₁₂) ---
    result = re.sub(
        f'({_base})({_sub}+)',
        lambda m: f"{m.group(1)}_{{{_map(m.group(2))}}}",
        result)

    # --- base + superscripts (e.g. ∂²) ---
    result = re.sub(
        f'({_base})({_sup}+)',
        lambda m: f"{m.group(1)}^{{{_map(m.group(2))}}}",
        result)

    # --- Then replace individual Unicode characters ---
    # Brace-wrap commands so a following letter cannot fuse into them
    for uni_char, latex_cmd in UNICODE_TO_LATEX.items():
        if latex_cmd.startswith('\\'):
            latex_cmd += '{}'
        result = result.replace(uni_char, latex_cmd)

    return result

_LATEX_SPECIALS = {
    ord('&'): r'\&', ord('%'): r'\%', ord('#'): r'\#', ord('_'): r'\_',
    ord('{'): r'\{', ord('}'): r'\}', ord('~'): r'\textasciitilde{}',
    ord('^'): r'\textasciicircum{}', ord('\\'): r'\textbackslash{}',
}

def _escape_latex(text):
    """Escape characters with special meaning in LaTeX (for raw labels)."""
    return text.translate(_LATEX_SPECIALS)

def expr_to_latex(expr, **kwargs):
    """Convert a SymPy expression (or Unicode string) to a LaTeX string."""
    if isinstance(expr, str):
        return unicode_to_latex(expr)
    else:
        latex_str = sp.latex(expr, **kwargs)
        return unicode_to_latex(latex_str)

def custom_display(expr, display_mode=0, label=None, **kwargs):
    """Display one expression. display_mode=0 means: use the global default mode."""
    mode = DEFAULT_DISPLAY_MODE if display_mode == 0 else display_mode

    if mode == 1:
        return

    label_latex = unicode_to_latex(_escape_latex(label)) if label else None

    if mode == 2:
        if label:
            print(f"{label_latex}:")
        sp.pprint(expr, **kwargs)

    elif mode == 3 or mode == 4:
        latex_expr = expr_to_latex(expr, **kwargs)
        output_str = f"{label_latex} = {latex_expr}" if label_latex is not None else latex_expr

        if mode == 3:
            if _is_notebook():
                # Import IPython.display only here, inside notebook mode
                from IPython.display import display, Math
                display(Math(output_str))
            else:
                print(output_str)
        else:  # mode == 4
            print(output_str)

    elif mode == 5:
        if label: # Use original label, not converted to LaTeX
            print(f"{label}: {expr}")
        else:
            print(expr)

    else:
        raise ValueError(f"Invalid display_mode: {mode}. Must be 1-5 (0 = default).")

def custom_display_list(expr_list, label_list=None, display_mode=0, **kwargs):
    """Display a list of expressions (modes 3/4 wrap them in an aligned block)."""
    if not isinstance(expr_list, (list, tuple)):
        raise ValueError("expr_list must be a list or tuple")

    if not expr_list:
        return

    n = len(expr_list)
    if label_list is None:
        label_list = [None] * n
    elif len(label_list) != n:
        raise ValueError("label_list must have the same length as expr_list")

    mode = DEFAULT_DISPLAY_MODE if display_mode == 0 else display_mode

    if mode == 1:
        return

    if mode in (2, 5):
        for label, expr in zip(label_list, expr_list):
            custom_display(expr, display_mode=mode, label=label, **kwargs)
        return

    # Prepare LaTeX lines for align*
    latex_lines = []
    for label, expr in zip(label_list, expr_list):
        latex_expr = expr_to_latex(expr, **kwargs)
        if label:
            label_latex = unicode_to_latex(_escape_latex(label))
            line = f"{label_latex} &= {latex_expr}"
        else:
            line = f"& {latex_expr}"
        latex_lines.append(line)

    # Compact for notebook rendering, pretty for printing
    compact_latex = r"\begin{aligned}" + "\\\\".join(latex_lines) + r"\end{aligned}"
    pretty_latex = r"\begin{aligned}" + "\n" + "\n\\\\\n".join(latex_lines) + "\n" + r"\end{aligned}"

    if mode == 3:
        if _is_notebook():
            # Import IPython.display only here, inside notebook mode
            from IPython.display import display, Math
            display(Math(compact_latex))
        else:
            # Fallback: individual lines
            for label, expr in zip(label_list, expr_list):
                custom_display(expr, display_mode=3, label=label, **kwargs)
            print()
    elif mode == 4:
        print(pretty_latex)

# ----------------------------------------------------------------------
# Display mode meanings
# ----------------------------------------------------------------------
DISPLAY_MODE_NAMES = {
    DisplayMode.NONE:    "NONE    (1) - no output",
    DisplayMode.PPRINT:  "PPRINT  (2) - SymPy pprint(), pseudographics",
    DisplayMode.DISPLAY: "DISPLAY (3) - rendered LaTeX in IPython; "
                         "falls back to printed LaTeX otherwise",
    DisplayMode.LATEX:   "LATEX   (4) - raw LaTeX code (print)",
    DisplayMode.PRINT:   "PRINT   (5) - standard print(), string repr",
}


def set_display_mode(mode, verbose=True):
    """Set the global display mode.

    Parameters
    ----------
    mode : int or DisplayMode
        One of 1..5 (or the corresponding DisplayMode member).
    verbose : bool
        If True (default), print which mode was selected and what it means.
    """
    global DEFAULT_DISPLAY_MODE

    try:
        mode = DisplayMode(mode)
    except ValueError:
        raise ValueError(
            "Mode must be one of: "
            + ", ".join(f"{int(m)} ({m.name})" for m in DisplayMode)
        )

    DEFAULT_DISPLAY_MODE = mode

    if verbose:
        print(f"Display mode set to: {DISPLAY_MODE_NAMES[mode]}")

def display_silent(expr, **kwargs):
    custom_display(expr, display_mode=1, **kwargs)

def display_pprint(expr, **kwargs):
    custom_display(expr, display_mode=2, **kwargs)

def display_latex(expr, **kwargs):
    custom_display(expr, display_mode=4, **kwargs)

def display_unicode_latex(text):
    print(f"Original: {text}")
    print(f"LaTeX: {unicode_to_latex(text)}")

def demo_unicode_conversion():
    test_cases = [
        "uᵣ = Θ₁/r",
        "u_θ = Θ₂/r",
        "ρν(∂²uᵣ/∂r² + (1/r²)∂²uᵣ/∂θ²)",
        "T = Θ₃/r",
        "p = ρΠ/r²",
        "∇·u = 0",
        "αβγδεζηθικλμνξοπρστυφχψω",
        "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
        "∫₀^∞ e^{-x²} dx = √π/2",
        "∑_{n=1}^∞ 1/n² = π²/6",
        "∂uᵣ/∂t + uᵣ∂uᵣ/∂r = -∂p/∂r + ν∇²uᵣ",
        "ρcₚ(∂T/∂t) = k∇²T",
        "uₓ, uᵧ, u_z components",
        "μ = ρν (dynamic viscosity)",
        "χ = k/(ρcₚ) (thermal diffusivity)",
        "x ∈ ℝ,  ℓ² = 1,  a₊b₋c₌d₍e₎",
        "‖u‖ ∝ ∇·u,  ∮∮∬ ⋯  ∴ ∵  ∀∃ ∅ ≡ ∼",
        "x₁₂ = uᵣᵗ, ∑ᵢ xᵢ (multi-char sub/superscripts)",
    ]

    print("Testing Unicode to LaTeX conversion:\n")
    for test in test_cases:
        display_unicode_latex(test)
        print()

if __name__ == "__main__":
    demo_unicode_conversion()
    custom_display("a=b", display_mode=2)
    custom_display_list(["a=b", "b=c+d"], display_mode=2)
    custom_display("a=b", display_mode=3)
    custom_display_list(["a=b", "b=c+d"], display_mode=3)
    custom_display("a=b", display_mode=4)
    custom_display_list(["a=b", "b=c+d"], display_mode=4)
    # Test the new mode 5
    custom_display("a=b", display_mode=5, label="Equation 1")
    custom_display_list(["a=b", "b=c+d"], display_mode=5, label_list=["Eq1", "Eq2"])
    custom_display("a=b", display_mode=4, label="Eq & 100%")