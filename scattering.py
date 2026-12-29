"""Exact scattering solvers and analytic Visser-Boonserm bounds for static
black holes and traversable wormholes.

All units set M = 1 unless explicitly passed as an argument.
"""

import math


# ---------------------------------------------------------------------
# Schwarzschild (M = 1, horizon at r = 2)
# Coordinate: z = ln(r/2 - 1), so r = 2*(1 + e^z) and dr_* = r dz.
# ---------------------------------------------------------------------

def schw_r(z):
    if z > 50.0:
        return 2.0 * math.exp(z)
    if z < -700.0:
        return 2.0
    return 2.0 * (1.0 + math.exp(z))


def schw_f(z):
    """Lapse factor f(r) = 1 - 2/r evaluated without cancellation."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    if z < -700.0:
        return 0.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def schw_neg_ln_f(z):
    """Evaluate -ln(1 - 2/r) = ln(1 + e^{-z}) accurately for all z."""
    if z > 35.0:
        e = math.exp(-z)
        return e - 0.5 * e * e + (e ** 3) / 3.0
    if z < -35.0:
        return -z + (math.exp(z) if z > -700.0 else 0.0)
    return math.log1p(math.exp(-z))


def schw_V(r, spin, l):
    """Regge-Wheeler / scalar potential V_{l, s_f}(r) for M = 1."""
    f = 1.0 - 2.0 / r
    return f * (l * (l + 1) / (r * r) + 2.0 * (1 - spin * spin) / (r ** 3))


def schw_V_max(spin, l):
    """Peak value of V_{l, s_f}(r) outside the Schwarzschild horizon."""
    if spin == 1 and l == 1:
        return 2.0 / 27.0
    if spin == 2 and l == 2:
        r_peak = (9.0 + math.sqrt(17.0)) / 4.0
        return schw_V(r_peak, 2, 2)
    if spin == 0 and l == 0:
        return schw_V(8.0 / 3.0, 0, 0)
    # General single-peaked case by golden-section search on r in [2.1, 6.0].
    a, b = 2.1, 6.0
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    for _ in range(80):
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        if schw_V(c, spin, l) < schw_V(d, spin, l):
            a = c
        else:
            b = d
    return schw_V(0.5 * (a + b), spin, l)


def schw_J_spin(z, spin):
    """Closed-form reduction-of-order integral J_{s_f}(r) for l = s_f."""
    if z > 1.0:
        # Use the positive tail series for z > 1 to avoid float64 cancellation.
        u = 1.0 / (1.0 + math.exp(z))
        val = 0.0
        term = u ** (2 * spin + 1)
        for k in range(2 * spin + 1, 2 * spin + 65):
            add = term / k
            val += add
            if add < 1e-17 * val:
                break
            term *= u
        return val / (2.0 ** (2 * spin + 1))

    u = 1.0 - schw_f(z)
    val = schw_neg_ln_f(z)
    for k in range(1, 2 * spin + 1):
        val -= (u ** k) / k
    return val / (2.0 ** (2 * spin + 1))


def schw_y_pm(z, spin, l):
    """Static Riccati decay rates (y_+, y_-) for Schwarzschild modes."""
    r = schw_r(z)
    f = schw_f(z)
    if l == spin:
        yp = (spin + 1) * f / r
        sv = 1.0 / (2.0 * (r ** (2 * spin + 2)) * schw_J_spin(z, spin))
        if spin == 0 and z > 6.0:
            # Series expansion of y_- = 2s - y_+ for l = 0 at large r.
            u = 2.0 / r
            num = 0.5 + u * (1.0 / 6.0 + u * (1.0 / 12.0 + u * (1.0 / 20.0 + u / 30.0)))
            den = 1.0 + u * (0.5 + u * (1.0 / 3.0 + u * (0.25 + u * 0.2)))
            ym = (u / r) * (num / den)
        else:
            ym = 2.0 * sv - yp
        return yp, ym

    if spin == 0 and l == 1:
        yp = f * (2.0 * r - 1.0) / (r * (r - 1.0))
        if z > 1.0:
            invx = 1.0 / (r - 1.0)
            q1 = sum((invx ** (2 * k)) / (2 * k + 1) for k in range(1, 35))
        else:
            q1 = 0.5 * (r - 1.0) * schw_neg_ln_f(z) - 1.0
        sv = 1.0 / (2.0 * r * r * (r - 1.0) * q1)
        ym = 2.0 * sv - yp
        return yp, ym

    raise ValueError(f"Unsupported Schwarzschild static mode (spin={spin}, l={l})")


def exact_T_schw(omega, spin=0, l=0, r_mult=None, z_min=-30.0, dz_cap=0.02):
    """Exact transmission probability T, rapidity eta, and unitarity error
    for Schwarzschild via outward adaptive RK4 from the horizon."""
    if r_mult is None:
        r_mult = 1500.0 if l >= 1 else 200.0
    if l == 0:
        r_target = max(r_mult / omega, (2e9 / (omega * omega)) ** (1.0 / 3.0))
    else:
        r_target = r_mult / omega
    z_max = math.log(0.5 * r_target)

    z = z_min
    psi = complex(1.0, 0.0)
    phi = complex(0.0, -omega)  # phi = d(psi)/dr_*

    def deriv(zv, y1, y2):
        rv = schw_r(zv)
        Vv = schw_V(rv, spin, l)
        return rv * y2, rv * (Vv - omega * omega) * y1

    while z < z_max:
        r = schw_r(z)
        dz = min(dz_cap, dz_cap / max(omega * r, 1e-12), z_max - z)
        k1 = deriv(z, psi, phi)
        k2 = deriv(z + 0.5 * dz, psi + 0.5 * dz * k1[0], phi + 0.5 * dz * k1[1])
        k3 = deriv(z + 0.5 * dz, psi + 0.5 * dz * k2[0], phi + 0.5 * dz * k2[1])
        k4 = deriv(z + dz, psi + dz * k3[0], phi + dz * k3[1])
        psi += (dz / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        phi += (dz / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        z += dz

    # For ingoing horizon data e^{-i w r_*}, the asymptotic amplitudes satisfy
    # psi = A e^{-i w r_*} + B e^{+i w r_*}.
    A_abs = abs(0.5 * (psi + 1j * phi / omega))
    B_abs = abs(0.5 * (psi - 1j * phi / omega))
    unit_err = abs(A_abs * A_abs - B_abs * B_abs - 1.0)
    return 1.0 / (A_abs * A_abs), math.acosh(max(1.0, A_abs)), unit_err


def eval_I_hw_schw(omega, spin=0, l=0, z_min=-50.0, r_mult=2000.0, n_pts=40000):
    """Evaluate I[h_omega] on Schwarzschild using composite Simpson's rule
    plus the exact boundary term F_omega and analytic outer tail."""
    r_max = max(r_mult / omega, 1e4 / math.sqrt(omega)) if l == 0 else max(r_mult / omega, 5e4)
    z_max = math.log(0.5 * r_max)
    if n_pts % 2 == 1:
        n_pts += 1
    dz = (z_max - z_min) / n_pts

    def integrand(z):
        r = schw_r(z)
        yp, ym = schw_y_pm(z, spin, l)
        sv = 0.5 * (yp + ym)
        return (sv * sv / math.hypot(omega, sv)) * r

    def boundary_F(z):
        yp, ym = schw_y_pm(z, spin, l)
        sv = 0.5 * (yp + ym)
        dv = 0.5 * (yp - ym)
        return 0.5 * math.atanh(dv / math.hypot(omega, sv))

    total = integrand(z_min) + integrand(z_max)
    for i in range(1, n_pts):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * integrand(z_min + i * dz)
    I_core = total * dz / 3.0

    # At z_min = -50, theta_omega is O(e^{-50}), so the left tail is -F(z_min).
    if l == 0:
        right_tail = 0.75 / (omega * r_max * r_max)
    else:
        right_tail = l * (l + 1) / (omega * r_max)
    return I_core + boundary_F(z_max) - boundary_F(z_min) + right_tail


def eval_I_hmatch_schw(omega, spin, l, z_min=-50.0, r_mult=2000.0, n_pts=40000):
    """Evaluate I[h_match] and min(h_match^2 / omega^2) on Schwarzschild for l >= 1."""
    r_max = r_mult / omega
    z_max = math.log(0.5 * r_max)
    if n_pts % 2 == 1:
        n_pts += 1
    dz = (z_max - z_min) / n_pts
    denom = float(l * (l + 1))

    def h2_of_z(z):
        r = schw_r(z)
        V = schw_V(r, spin, l)
        yp, ym = schw_y_pm(z, spin, l)
        t = (omega * r) ** 2 / denom
        blend = math.exp(-t) if t < 700.0 else 0.0
        return (omega * omega - V) + (yp * ym + V) * blend

    min_ratio = float("inf")

    def integrand(z):
        nonlocal min_ratio
        r = schw_r(z)
        V = schw_V(r, spin, l)
        h2 = h2_of_z(z)
        ratio = h2 / (omega * omega)
        if ratio < min_ratio:
            min_ratio = ratio
        h = math.sqrt(h2)
        eps = 1e-5
        dh_dz = (math.sqrt(h2_of_z(z + eps)) - math.sqrt(h2_of_z(z - eps))) / (2.0 * eps)
        dh_drstar = dh_dz / r
        g = (omega * omega - V) / h - h
        return 0.5 * math.hypot(dh_drstar / h, g) * r

    total = integrand(z_min) + integrand(z_max)
    for i in range(1, n_pts):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * integrand(z_min + i * dz)
    I_core = total * dz / 3.0

    # Outer WKB tail for r > r_max: int |V'| / (4(w^2 - V)) dr_* ~ l(l+1)/(4 w^2 r_max^2).
    I_right = denom / (4.0 * (omega * r_max) ** 2)
    return I_core + I_right, min_ratio


def eval_T_wkb_schw(omega, spin, l):
    """Exact over-barrier WKB transmission bound for single-peaked V_{l, s_f}."""
    v_max = schw_V_max(spin, l)
    if omega * omega <= v_max:
        return 0.0
    I_wkb = -0.5 * math.log(1.0 - v_max / (omega * omega))
    return 1.0 / (math.cosh(I_wkb) ** 2)


# ---------------------------------------------------------------------
# Non-extremal Reissner-Nordstrom (l = 0, |Q| < M)
# Coordinate: s = ln((r - r_+) / (r_+ - r_-)), dr_* / ds = r^2 / (r - r_-).
# ---------------------------------------------------------------------

def rn_horizons(M=1.0, Q=0.8):
    disc = math.sqrt(M * M - Q * Q)
    return M + disc, M - disc


def exact_T_rn(omega, M=1.0, Q=0.8, s_min=-30.0):
    """Exact l = 0 transmission for non-extremal Reissner-Nordstrom."""
    rp, rm = rn_horizons(M, Q)
    r_target = max(200.0 / omega, (2e9 / (omega * omega)) ** (1.0 / 3.0))
    s_max = math.log((r_target - rp) / (rp - rm))

    def deriv(sv, y1, y2):
        r = rp + (rp - rm) * math.exp(sv)
        f = (r - rp) * (r - rm) / (r * r)
        V = 2.0 * f * (M * r - Q * Q) / (r ** 4)
        jac = (r * r) / (r - rm)
        return jac * y2, jac * (V - omega * omega) * y1

    s = s_min
    psi = complex(1.0, 0.0)
    phi = complex(0.0, -omega)
    while s < s_max:
        r = rp + (rp - rm) * math.exp(s)
        jac = (r * r) / (r - rm)
        ds = min(0.02, 0.02 / max(omega * jac, 1e-12), s_max - s)
        k1 = deriv(s, psi, phi)
        k2 = deriv(s + 0.5 * ds, psi + 0.5 * ds * k1[0], phi + 0.5 * ds * k1[1])
        k3 = deriv(s + 0.5 * ds, psi + 0.5 * ds * k2[0], phi + 0.5 * ds * k2[1])
        k4 = deriv(s + ds, psi + ds * k3[0], phi + ds * k3[1])
        psi += (ds / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        phi += (ds / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        s += ds

    A_abs = abs(0.5 * (psi + 1j * phi / omega))
    B_abs = abs(0.5 * (psi - 1j * phi / omega))
    return 1.0 / (A_abs * A_abs), math.acosh(max(1.0, A_abs)), abs(A_abs * A_abs - B_abs * B_abs - 1.0)


def eval_I_hw_rn(omega, M=1.0, Q=0.8, s_min=-60.0, n_pts=30000):
    """Evaluate the static-mode action I[h_omega] for Reissner-Nordstrom l = 0."""
    rp, rm = rn_horizons(M, Q)
    r_max = 1e8 / omega
    s_max = math.log((r_max - rp) / (rp - rm))
    if n_pts % 2 == 1:
        n_pts += 1
    ds = (s_max - s_min) / n_pts

    def integrand(sc):
        r = rp + (rp - rm) * math.exp(sc)
        if sc > 35.0:
            u = math.exp(-sc)
            ln_term = u - 0.5 * u * u + (u ** 3) / 3.0
        elif sc < -35.0:
            ln_term = -sc + math.exp(sc)
        else:
            ln_term = math.log1p(math.exp(-sc))
        sv = (rp - rm) / (2.0 * r * r * ln_term)
        jac = (r * r) / (r - rm)
        return (sv * sv / math.hypot(omega, sv)) * jac

    total = integrand(s_min) + integrand(s_max)
    for i in range(1, n_pts):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * integrand(s_min + i * ds)
    I_core = total * ds / 3.0

    r_end = rp + (rp - rm) * math.exp(s_max)
    right_tail = 0.5 * math.asinh(1.0 / (2.0 * omega * r_end))
    rstar_left = (rp * rp / (rp - rm)) * (-s_min)
    left_tail = 0.5 * math.asinh(1.0 / (2.0 * omega * rstar_left))
    return I_core + right_tail + left_tail


# ---------------------------------------------------------------------
# Simpson-Visser black-bounce metric (l = 0)
#   a > 2M: traversable wormhole (M = 0 gives Ellis-Bronnikov)
#   0 < a < 2M: regular black hole with horizon at R_H = 2M
# ---------------------------------------------------------------------

def sv_wormhole_exact_T(omega, M, a, r_max=None):
    """Exact l = 0 transmission for the Simpson-Visser wormhole branch (a > 2M)."""
    if r_max is None:
        r_max = max(200.0 / omega, (2e8 * max(M, a * a) / (omega * omega)) ** (1.0 / 3.0))
        r_max = min(r_max, 5e5)

    def deriv(rv, y1, y2):
        R = math.hypot(rv, a)
        f = 1.0 - 2.0 * M / R
        V = f * (a * a / (R ** 4) + 2.0 * M * (rv * rv - a * a) / (R ** 5))
        return y2 / f, (V - omega * omega) * y1 / f

    r = r_max
    psi = complex(1.0, 0.0)
    phi = complex(0.0, omega)
    while r > -r_max:
        R = math.hypot(r, a)
        f = 1.0 - 2.0 * M / R
        dr = min(0.02 * R, 0.03 * f / max(omega, 1e-12), r + r_max)
        h = -dr
        k1 = deriv(r, psi, phi)
        k2 = deriv(r + 0.5 * h, psi + 0.5 * h * k1[0], phi + 0.5 * h * k1[1])
        k3 = deriv(r + 0.5 * h, psi + 0.5 * h * k2[0], phi + 0.5 * h * k2[1])
        k4 = deriv(r + h, psi + h * k3[0], phi + h * k3[1])
        psi += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        phi += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        r += h

    A_abs = abs(0.5 * (psi + phi / (1j * omega)))
    B_abs = abs(0.5 * (psi - phi / (1j * omega)))
    return 1.0 / (A_abs * A_abs), math.acosh(max(1.0, A_abs)), abs(A_abs * A_abs - B_abs * B_abs - 1.0)


def sv_wormhole_s(r, M, a):
    """Closed-form static-mode function s(r) for Simpson-Visser wormholes (a > 2M)."""
    R = math.hypot(r, a)
    theta = math.atan2(r, a)
    gamma = math.sqrt((a + 2.0 * M) / (a - 2.0 * M))
    phi_inf = math.atan(gamma)
    phi = math.atan(gamma * math.tan(0.5 * theta))
    t = math.tan(0.5 * theta)
    # Use angle-difference identities to avoid cancellation near |phi| = phi_inf.
    if r >= 0.0:
        d_minus = math.atan2(gamma * (1.0 - t), 1.0 + gamma * gamma * t)
        prod = (phi_inf + phi) * d_minus
    else:
        d_plus = math.atan2(gamma * (1.0 + t), 1.0 - gamma * gamma * t)
        prod = d_plus * (phi_inf - phi)
    return (math.sqrt(a * a - 4.0 * M * M) * phi_inf) / (2.0 * R * R * prod)


def sv_wormhole_eval_I(omega, M, a, n_pts=40000):
    """Evaluate I[h_omega] for Simpson-Visser wormholes using r = a sinh(u)."""
    if n_pts % 2 == 1:
        n_pts += 1
    u_max = math.asinh(1e6 / (omega * a))
    du = u_max / n_pts

    def integrand(u):
        r = a * math.sinh(u)
        R = a * math.cosh(u)
        f = 1.0 - 2.0 * M / R
        sv = sv_wormhole_s(r, M, a)
        return (sv * sv / math.hypot(omega, sv)) * (R / f)

    total = integrand(0.0) + integrand(u_max)
    for i in range(1, n_pts):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * integrand(i * du)
    I_half = total * du / 3.0
    r_max = a * math.sinh(u_max)
    tail_half = 0.5 * math.asinh(1.0 / (2.0 * omega * r_max))
    return 2.0 * (I_half + tail_half)


def sv_regbh_exact_T(omega, M=1.0, a=1.5, z_min=-30.0):
    """Exact l = 0 transmission for the Simpson-Visser regular black hole (0 < a < 2M).
    Uses z = ln(R/(2M) - 1), where R = 2M*(1 + e^z) and dr_* / dz = R / sqrt(1 - a^2/R^2).
    """
    r_target = max(200.0 / omega, (2e9 / (omega * omega)) ** (1.0 / 3.0))
    z_max = math.log(r_target / (2.0 * M) - 1.0)

    def deriv(zv, y1, y2):
        R = 2.0 * M * (1.0 + math.exp(zv))
        f = 1.0 - 2.0 * M / R
        V = f * (a * a / (R ** 4) + 2.0 * M * (R * R - 2.0 * a * a) / (R ** 5))
        jac = R / math.sqrt(1.0 - (a * a) / (R * R))
        return jac * y2, jac * (V - omega * omega) * y1

    z = z_min
    psi = complex(1.0, 0.0)
    phi = complex(0.0, -omega)
    while z < z_max:
        R = 2.0 * M * (1.0 + math.exp(z))
        jac = R / math.sqrt(1.0 - (a * a) / (R * R))
        dz = min(0.02, 0.02 / max(omega * jac, 1e-12), z_max - z)
        k1 = deriv(z, psi, phi)
        k2 = deriv(z + 0.5 * dz, psi + 0.5 * dz * k1[0], phi + 0.5 * dz * k1[1])
        k3 = deriv(z + 0.5 * dz, psi + 0.5 * dz * k2[0], phi + 0.5 * dz * k2[1])
        k4 = deriv(z + dz, psi + dz * k3[0], phi + dz * k3[1])
        psi += (dz / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        phi += (dz / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        z += dz

    A_abs = abs(0.5 * (psi + 1j * phi / omega))
    B_abs = abs(0.5 * (psi - 1j * phi / omega))
    return 1.0 / (A_abs * A_abs), math.acosh(max(1.0, A_abs)), abs(A_abs * A_abs - B_abs * B_abs - 1.0)


def sv_regbh_eval_I(omega, M=1.0, a=1.5, z_min=-60.0, n_pts=30000):
    """Evaluate I[h_omega] for the Simpson-Visser regular black hole (0 < a < 2M)."""
    u_H = math.sqrt((2.0 * M - a) / (2.0 * M + a))
    root = math.sqrt(4.0 * M * M - a * a)
    r_max = 1e8 / omega
    z_max = math.log(r_max / (2.0 * M) - 1.0)
    if n_pts % 2 == 1:
        n_pts += 1
    dz = (z_max - z_min) / n_pts

    def integrand(zv):
        ez = math.exp(zv) if zv > -700.0 else 0.0
        R = 2.0 * M * (1.0 + ez)
        u = math.sqrt((R - a) / (R + a))
        # Exact identities avoiding cancellation near R = 2M and R -> inf:
        # u^2 - u_H^2 = 2a(R - 2M) / ((R + a)(2M + a)), 1 - u^2 = 2a / (R + a).
        u_diff = (4.0 * M * a * ez) / ((R + a) * (2.0 * M + a) * (u + u_H))
        one_minus_u = (2.0 * a) / ((R + a) * (1.0 + u))
        J_val = math.log1p((2.0 * u_H * one_minus_u) / ((1.0 + u_H) * u_diff)) / root
        sv = 1.0 / (2.0 * R * R * J_val)
        jac = R / math.sqrt(1.0 - (a * a) / (R * R))
        return (sv * sv / math.hypot(omega, sv)) * jac

    total = integrand(z_min) + integrand(z_max)
    for i in range(1, n_pts):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * integrand(z_min + i * dz)
    I_core = total * dz / 3.0

    R_end = 2.0 * M * (1.0 + math.exp(z_max))
    right_tail = 0.5 * math.asinh(1.0 / (2.0 * omega * R_end))
    # Near the horizon, 2 R_H^2 J(z) = 2 * (4 M^2 / root) * (-z + z_offset) + O(e^z).
    z_offset = math.log((2.0 * u_H * u_H * (2.0 * M + a)) / (M * (1.0 + u_H) * (1.0 + u_H)))
    rstar_left = (4.0 * M * M / root) * (-z_min + z_offset)
    left_tail = 0.5 * math.asinh(1.0 / (2.0 * omega * rstar_left))
    return I_core + right_tail + left_tail
