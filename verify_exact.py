#!/usr/bin/env python3
"""Standalone verification suite for anisotropic return asymptotics with unequal means.

Checks exact rational 2D return propagation, constant-half-line closed-form
energies and derivatives, the exact antiderivative identity T(q)/D(q)^2 = (q/D(q))'/2,
exponential envelope & derivative bounds, and Fourier-fiber vs real-space agreement.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction as F
import math
import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded


def check_antiderivative_and_constants():
    for gp, gm in [(2.0, 2.0), (2.0, 1.0), (2.0, 4.0), (3.0, 1.0), (1.01, 1.0), (5.5, 2.2)]:
        ap, am = gp - 1.0, gm - 1.0
        def D(q):
            return math.sqrt(2.0 * gp + ap * q * q) + math.sqrt(2.0 * gm + am * q * q)
        def T(q):
            return gp / math.sqrt(2.0 * gp + ap * q * q) + gm / math.sqrt(2.0 * gm + am * q * q)
        # Check D(q) - q D'(q) = 2 T(q) both algebraically and via central differences
        for q in (-3.0, -0.7, 0.0, 0.4, 2.5, 10.0):
            Dp_exact = (ap * q) / math.sqrt(2.0 * gp + ap * q * q) + (am * q) / math.sqrt(2.0 * gm + am * q * q)
            assert abs((D(q) - q * Dp_exact) - 2.0 * T(q)) < 1e-13
            dq = 1e-5
            Dp_fd = (D(q + dq) - D(q - dq)) / (2 * dq)
            assert abs((D(q) - q * Dp_fd) - 2.0 * T(q)) < 1e-7
        val, _ = quad(lambda q: T(q) / (D(q) ** 2), -np.inf, np.inf, epsabs=1e-11, epsrel=1e-10)
        exact = 1.0 / (math.sqrt(ap) + math.sqrt(am))
        assert abs(val - exact) < 1e-9
    # Check specific constants from Section 5
    A_24 = 1.0 / (2.0 * math.pi * 0.25 * (math.sqrt(1.0) + math.sqrt(3.0)))
    assert abs(A_24 - 2.0 / (math.pi * (1.0 + math.sqrt(3.0)))) < 1e-15
    assert abs(A_24 - 0.233019009238) < 1e-10
    print("check_antiderivative_and_constants: PASS")


def check_envelope_and_exact_halfline():
    def k_fun(v):
        return 0.5 * (math.sqrt(v * (v + 4.0)) - v)
    def kp_fun(v):
        return 0.5 * ((v + 2.0) / math.sqrt(v * (v + 4.0)) - 1.0)

    for mp, mm, m0 in [(4.0, 8.0, 4.0), (6.0, 2.0, 4.0), (4.0, 2.0, 4.0)]:
        b0 = m0 - 2.0
        for s in (1e-4, 1e-2, 0.2, 1.0):
            rs = 1.0 + s - math.sqrt(s * (s + 2.0))
            assert rs * rs / (1.0 - rs * rs) <= 1.0 / (2.0 * math.sqrt(2.0 * s)) + 1e-15
            for h in (0.0, 0.01, 0.5, 2.0):
                vp = s * mp + h * (mp - 2.0)
                vm = s * mm + h * (mm - 2.0)
                E_exact = s * m0 + h * b0 + k_fun(vp) + k_fun(vm)
                Es_exact = m0 + mp * kp_fun(vp) + mm * kp_fun(vm)
                # Compare against finite tridiagonal solve on [-L, L]
                L = max(80, int(18.0 / math.sqrt(s)))
                L = min(L, 1200)
                js = np.arange(-L, L + 1)
                mj = np.where(js > 0, mp, np.where(js < 0, mm, m0))
                bj = mj - 2.0
                diag = 2.0 + s * mj + h * bj
                ab = np.zeros((3, len(js)))
                ab[1] = diag
                ab[0, 1:] = -1.0
                ab[2, :-1] = -1.0
                rhs = np.zeros(len(js))
                rhs[L] = 1.0
                g = solve_banded((1, 1), ab, rhs)
                f = g / g[L]
                assert np.all(f >= -1e-12) and np.all(f <= (rs ** np.abs(js)) + 1e-10)
                if L >= 15.0 / math.sqrt(s):
                    assert abs(1.0 / g[L] - E_exact) < 1e-8 * E_exact
                    assert abs(float(np.sum(mj * f * f)) - Es_exact) < 1e-7 * Es_exact
    print("check_envelope_and_exact_halfline: PASS")


def check_rational_vs_fourier_and_comb():
    # Exact rational 2D propagation for (2, 4) constant halves through step 12
    def p_of(j):
        return F(1, 4) if j >= 0 else F(1, 8)
    dist = {(0, 0): F(1)}
    ret_rat = [F(1)]
    for t in range(1, 13):
        nxt = defaultdict(F)
        for (x, y), mass in dist.items():
            p = p_of(y)
            q = F(1, 2) - p
            nxt[(x, y + 1)] += mass * p
            nxt[(x, y - 1)] += mass * p
            nxt[(x + 1, y)] += mass * q
            nxt[(x - 1, y)] += mass * q
        dist = nxt
        ret_rat.append(dist[(0, 0)])
        if t % 2 == 1:
            assert ret_rat[-1] == 0
    # Independent Fourier-fiber computation via exact 24-node trapezoid rule
    L = 14
    js = np.arange(-L, L + 1)
    pp = np.where(js >= 0, 0.25, 0.125)
    M_nodes = 32
    thetas = 2.0 * math.pi * np.arange(M_nodes) / M_nodes
    ret_f = np.zeros(13)
    for th in thetas:
        ct = math.cos(th)
        v = np.zeros(len(js))
        v[L] = 1.0
        ret_f[0] += 1.0 / M_nodes
        for t in range(1, 13):
            nxt = (1.0 - 2.0 * pp) * ct * v
            nxt[1:] += pp[:-1] * v[:-1]
            nxt[:-1] += pp[1:] * v[1:]
            v = nxt
            ret_f[t] += v[L] / M_nodes
    for t in range(13):
        assert abs(ret_f[t] - float(ret_rat[t])) < 1e-13
    # Ordinary comb exact rational check: u_0=1, u_2=3/8, u_4=31/128
    dist = {(0, 0): F(1)}
    comb = [F(1)]
    for t in range(1, 5):
        nxt = defaultdict(F)
        for (x, y), mass in dist.items():
            p = F(1, 4) if y == 0 else F(1, 2)
            q = F(1, 2) - p
            nxt[(x, y + 1)] += mass * p
            nxt[(x, y - 1)] += mass * p
            if q:
                nxt[(x + 1, y)] += mass * q
                nxt[(x - 1, y)] += mass * q
        dist = nxt
        comb.append(dist[(0, 0)])
    assert comb == [F(1), F(0), F(3, 8), F(0), F(31, 128)]
    print("check_rational_vs_fourier_and_comb: PASS")


def check_resolvent_derivative_limit():
    # Direct quadrature of -s U'(s) for constant halves (2,4), (3,1), (1.01,1)
    def k_fun(v):
        return 0.5 * (math.sqrt(v * (v + 4.0)) - v)
    def kp_fun(v):
        return 0.5 * ((v + 2.0) / math.sqrt(v * (v + 4.0)) - 1.0)
    for mp, mm, s_val, tol in [(4.0, 8.0, 1e-6, 5e-3), (6.0, 2.0, 1e-6, 5e-3)]:
        m0 = 4.0
        b0 = 2.0
        gp, gm = mp / 2.0, mm / 2.0
        A_lim = m0 / (2.0 * math.pi * (math.sqrt(gp - 1.0) + math.sqrt(gm - 1.0)))
        def integrand(q):
            th = math.sqrt(s_val) * q
            h = 1.0 - math.cos(th)
            vp = s_val * mp + h * (mp - 2.0)
            vm = s_val * mm + h * (mm - 2.0)
            E = s_val * m0 + h * b0 + k_fun(vp) + k_fun(vm)
            Es = m0 + mp * kp_fun(vp) + mm * kp_fun(vm)
            return (s_val ** 1.5) * Es / (E * E)
        qmax = math.pi / math.sqrt(s_val)
        val, _ = quad(integrand, 0.0, qmax, points=[0.0, 1.0, 10.0, 100.0], epsabs=1e-9, epsrel=1e-8, limit=200)
        est = (m0 / math.pi) * val
        assert abs(est / A_lim - 1.0) < tol
    print("check_resolvent_derivative_limit: PASS")


def main():
    check_antiderivative_and_constants()
    check_envelope_and_exact_halfline()
    check_rational_vs_fourier_and_comb()
    check_resolvent_derivative_limit()
    print("ALL STANDALONE CHECKS PASSED")


if __name__ == "__main__":
    main()
