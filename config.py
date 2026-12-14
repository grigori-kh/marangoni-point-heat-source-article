#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""config.py - default numerical parameters shared by the core and its modules."""

DEFAULT_EPSILON=1e-9 #A3 matrix has diagonal addition +I*EPSILON to regularize. 1e-7 too much causing distortion, 1e-8 ok, 1e-9 playing safe
DEFAULT_THRESHOLD=5 #filter spurious modes. First N/4 base function coeffs sum in eigenfunction must be this much greater than the next N/4 sum
DEFAULT_MATCH_TOL=3e-2
DEFAULT_IMAG_TOL=3e-3 #if complex number has absolute imaginary part less than that, consider the number to be real

# Exponential damping. Modifies eigenfunction, but not eigenvalues. Overall the code obtains
# eigenvalues more accurately, so this damping reduces residuals noticably.
# Separate parameters for velocity fields (U_r, U_theta, U_phi) and temperature field (tau),
# because they have different coefficient decay rates and require different filter strengths.
# Filter formula: sigma_j = exp(-alpha * (j/N)^(2*p))
DEFAULT_ALPHA_VELOCITY=4   #exponential damping strength for velocity fields
DEFAULT_P_VELOCITY=2       #filter order for velocity fields
DEFAULT_ALPHA_TEMP=1     #exponential damping strength for temperature field (weaker, to preserve physical signal)
DEFAULT_P_TEMP=2           #filter order for temperature field
