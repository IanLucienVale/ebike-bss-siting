"""
Strengthening of the exact MNL linearization (bss_core.first_stage) for choice-based siting.

For class r with choice set K_r, attraction v_rj, outside option v_r0, the exact shares are
    z_r0(x) = v_r0 / (v_r0 + sum_k v_rk x_k),   z_rj(x) = v_rj x_j / (v_r0 + sum_k v_rk x_k).
The base linearization (z_rj <= x_j, z_rj <= a z_r0, z_rj >= a z_r0 - a(1 - x_j)) is exact at
integer x but weak for fractional x. Two families of valid inequalities:

  (H) z_rj <= v_rj / (v_r0 + v_rj) * x_j           share of j is largest when j is the only open site
                                                    (Haase-type bound; dominates z_rj <= x_j)
  (T) z_r0 >= f_r(xh) + grad f_r(xh)'(x - xh)       f_r(x) = v_r0/(v_r0 + v_r'x) is convex on x >= 0,
                                                    so every tangent under-estimates it (outer approx.)
Both are valid for every x in {0,1}^J and hence for the MILP; (T) is separated at fractional points.
"""
import numpy as np
import gurobipy as gp


class MNLStrength:
    def __init__(self, inst, xvars, zvars, z0vars):
        """xvars: list of J Vars; zvars: list over r of lists of Vars; z0vars: list of R Vars."""
        self.inst, self.x, self.z, self.z0 = inst, xvars, zvars, z0vars
        self.R = inst["R"]

    def haase_rows(self):
        out = []
        for r in range(self.R):
            Kr, vr, v0 = self.inst["K"][r], self.inst["v"][r], self.inst["v0"][r]
            for jj, j in enumerate(Kr):
                out.append(self.z[r][jj] <= float(vr[jj] / (v0 + vr[jj])) * self.x[j])
        return out

    def tangent(self, r, xh):
        Kr, vr, v0 = self.inst["K"][r], self.inst["v"][r], self.inst["v0"][r]
        s = v0 + float(vr @ xh[Kr]); f = v0 / s; g = -v0 * vr / s ** 2
        e = gp.LinExpr(g, [self.x[j] for j in Kr]); e.addConstant(f - float(g @ xh[Kr]))
        return self.z0[r] >= e

    def tangent_rows(self, xh):
        return [self.tangent(r, xh) for r in range(self.R) if len(self.inst["K"][r])]

    def separate(self, xh, z0h, tol=1e-6):
        """tangents at xh for classes whose z0 is below f_r(xh) (i.e. violated)."""
        out = []
        for r in range(self.R):
            Kr = self.inst["K"][r]
            if not len(Kr): continue
            v0 = self.inst["v0"][r]; f = v0 / (v0 + float(self.inst["v"][r] @ xh[Kr]))
            if z0h[r] < f - tol: out.append(self.tangent(r, xh))
        return out
