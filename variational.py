"""Tridiagonal damped-Newton solver for the strictly convex Visser-Boonserm
variational functional, plus asymptotic quadrature on centrifugal tails.
"""

import math


def solve_tridiag(a, b, c, rhs):
    """Thomas algorithm for a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = rhs[i]."""
    n = len(b)
    cp = [0.0] * n
    dp = [0.0] * n
    cp[0] = c[0] / b[0]
    dp[0] = rhs[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (rhs[i] - a[i] * dp[i - 1]) / denom
    x = [0.0] * n
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def newton_variational(xs, Vs, omega, u_init, eps_schedule=(1e-3, 1e-6, 1e-10),
                       max_iter=100, Vmids=None):
    """Minimise the discretised Visser-Boonserm action in u = ln(h) with fixed
    endpoints using damped tridiagonal Newton continuation as eps -> 0.
    """
    N = len(xs) - 1
    dxs = [xs[i + 1] - xs[i] for i in range(N)]
    if Vmids is None:
        Vmids = [0.5 * (Vs[i] + Vs[i + 1]) for i in range(N)]
    w2 = omega * omega
    u = list(u_init)
    m = N - 1

    def eval_fgh(u_vec, eps):
        val = 0.0
        grad = [0.0] * (N + 1)
        H_diag = [0.0] * m
        H_off = [0.0] * m
        e2 = eps * eps
        for i in range(N):
            dx = dxs[i]
            inv_dx = 1.0 / dx
            up = (u_vec[i + 1] - u_vec[i]) * inv_dx
            um = 0.5 * (u_vec[i] + u_vec[i + 1])
            hm = math.exp(um)
            c = w2 - Vmids[i]
            g = c / hm - hm
            Om = c / hm + hm
            r2 = up * up + g * g + e2
            r = math.sqrt(r2)
            r3 = r2 * r
            val += 0.5 * r * dx

            fp = 0.5 * dx * up / r
            fm = -0.5 * dx * g * Om / r
            grad[i] += -fp * inv_dx + 0.5 * fm
            grad[i + 1] += fp * inv_dx + 0.5 * fm

            hpp = 0.5 * dx * (g * g + e2) / r3
            hpm = 0.5 * dx * (up * g * Om) / r3
            hmm = 0.5 * dx * (Om * Om * (up * up + e2) / r3 + g * g / r)

            h_ll = hpp * inv_dx * inv_dx - hpm * inv_dx + 0.25 * hmm
            h_rr = hpp * inv_dx * inv_dx + hpm * inv_dx + 0.25 * hmm
            h_lr = -hpp * inv_dx * inv_dx + 0.25 * hmm

            if i > 0:
                H_diag[i - 1] += h_ll
            if i < N - 1:
                H_diag[i] += h_rr
            if 0 < i < N - 1:
                H_off[i - 1] += h_lr

        return val, grad[1:N], H_diag, H_off

    gnorm = float("inf")
    for eps in eps_schedule:
        lam = 1e-9
        for _ in range(max_iter):
            val, g_int, H_diag, H_off = eval_fgh(u, eps)
            gnorm = max(abs(x) for x in g_int)
            if gnorm < 1e-11:
                break
            accepted = False
            for _ in range(25):
                a = [0.0] + H_off[:-1]
                b = [H_diag[k] + lam for k in range(m)]
                c = H_off[:-1] + [0.0]
                rhs = [-g_int[k] for k in range(m)]
                try:
                    step_int = solve_tridiag(a, b, c, rhs)
                except ZeroDivisionError:
                    lam = max(lam * 10.0, 1e-6)
                    continue
                dg = sum(g_int[k] * step_int[k] for k in range(m))
                if dg >= 0.0:
                    lam = max(lam * 10.0, 1e-4)
                    continue
                alpha = 1.0
                max_s = max(abs(x) for x in step_int)
                if max_s > 2.0:
                    alpha = 2.0 / max_s
                for _ in range(20):
                    u_try = list(u)
                    for k in range(m):
                        u_try[k + 1] += alpha * step_int[k]
                    val_try, _, _, _ = eval_fgh(u_try, eps)
                    if val_try <= val + 1e-4 * alpha * dg:
                        u = u_try
                        lam = max(1e-12, lam * 0.2)
                        accepted = True
                        break
                    alpha *= 0.5
                if accepted:
                    break
                lam = max(lam * 10.0, 1e-4)
            if not accepted:
                break

    val_final, _, _, _ = eval_fgh(u, eps_schedule[-1])
    return val_final, u, gnorm


def r_from_rstar(rstar):
    """Invert r_* = r + 2 ln(r/2 - 1) for Schwarzschild (M = 1)."""
    if rstar < -20.0:
        return 2.0 + 2.0 * math.exp(0.5 * (rstar - 2.0))
    r = max(2.0 + 1e-12, rstar if rstar > 4.0 else 2.0 + 2.0 * math.exp(0.5 * (rstar - 2.0)))
    for _ in range(30):
        fval = r + 2.0 * math.log(0.5 * r - 1.0) - rstar
        df = 1.0 + 2.0 / (r - 2.0)
        r_next = r - fval / df
        if r_next <= 2.0:
            r_next = 0.5 * (2.0 + r)
        if abs(r_next - r) < 1e-13 * r:
            return r_next
        r = r_next
    return r


def solve_schw_l0(omega, N=800, x_min=-60.0, x_max=None, init_mode="riccati"):
    """Compute the global minimum I_*(omega) and optimal profile u_* = ln(h_*)
    on Schwarzschild l = 0 (M = 1).

    Returns (I_total, I_box, gnorm, xs, u_opt), where I_total evaluates the
    unregularised continuous integral of the piecewise-linear profile plus
    the outer WKB tail, giving a strict upper bound on I_*.
    """
    if x_max is None:
        x_max = max(120.0, 50.0 / omega)
    a_s = 3.0
    t_min = math.asinh(x_min / a_s)
    t_max = math.asinh(x_max / a_s)
    xs = [a_s * math.sinh(t_min + (t_max - t_min) * i / N) for i in range(N + 1)]

    Vs = []
    u_init = []
    for x in xs:
        r = r_from_rstar(x)
        f = 1.0 - 2.0 / r
        Vs.append(f * 2.0 / (r ** 3))
        if init_mode == "riccati":
            yp = f / r
            neg_ln_f = -math.log(f) if f > 1e-15 else 0.5 * (2.0 - x)
            sv = 1.0 / (r * r * neg_ln_f)
            ym = max(0.0, 2.0 * sv - yp)
            u_init.append(math.log(math.sqrt(omega * omega + yp * ym)))
        elif init_mode == "flat":
            u_init.append(math.log(omega))
        elif init_mode == "high":
            u_init.append(math.log(3.0 * omega))
        elif init_mode == "low":
            u_init.append(math.log(0.3 * omega))
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

    Vmids = []
    for i in range(N):
        rm = r_from_rstar(0.5 * (xs[i] + xs[i + 1]))
        Vmids.append((1.0 - 2.0 / rm) * 2.0 / (rm ** 3))

    u_init[0] = math.log(omega)
    u_init[-1] = math.log(omega)
    eps_sched = (1e-2 * omega, 1e-4 * omega, 1e-6 * omega, 1e-8 * omega)
    I_box, u_opt, gnorm = newton_variational(
        xs, Vs, omega, u_init, eps_schedule=eps_sched, max_iter=120, Vmids=Vmids
    )

    # Evaluate the unregularised continuous action of the piecewise-linear
    # solution via 4-point midpoint sub-quadrature on each cell.
    w2 = omega * omega
    I_cont = 0.0
    for i in range(N):
        x0, x1 = xs[i], xs[i + 1]
        u0, u1 = u_opt[i], u_opt[i + 1]
        dx = x1 - x0
        up = (u1 - u0) / dx
        sdx = 0.25 * dx
        for k in range(4):
            xm = x0 + (k + 0.5) * sdx
            um = u0 + (u1 - u0) * (k + 0.5) * 0.25
            rm = r_from_rstar(xm)
            Vm = (1.0 - 2.0 / rm) * 2.0 / (rm ** 3)
            hm = math.exp(um)
            g = (w2 - Vm) / hm - hm
            I_cont += 0.5 * math.hypot(up, g) * sdx

    r_max = r_from_rstar(x_max)
    V_max = (1.0 - 2.0 / r_max) * 2.0 / (r_max ** 3)
    I_tail = V_max / (4.0 * w2)
    return I_cont + I_tail, I_box, gnorm, xs, u_opt


def exact_C_l(l):
    """Asymptotic low-frequency ratio C_l = [(2l+1)!!]^2 / (2l+1)^(2l+2)."""
    double_fact = 1
    for k in range(1, 2 * l + 2, 2):
        double_fact *= k
    return (double_fact * double_fact) / ((2 * l + 1) ** (2 * l + 2))


def solve_centrifugal_tail(l, u_min=0.002, u_max=150.0, N=1200):
    """Minimise the scale-invariant centrifugal tail V_l(u) = l(l+1)/u^2 on
    [u_min, u_max] to estimate the low-frequency single-function ceiling.
    """
    L = float(l * (l + 1))
    v_min, v_max = math.log(u_min), math.log(u_max)
    xs = [math.exp(v_min + (v_max - v_min) * i / N) for i in range(N + 1)]
    Vs = [L / (x * x) for x in xs]

    u_init = []
    for x in xs:
        t = (x * x) / L
        e = math.exp(-t) if t < 700.0 else 0.0
        u_init.append(0.5 * math.log(1.0 + (L / (x * x)) * (2.0 * e - 1.0)))
    u_init[0] = 0.5 * math.log(1.0 + L / (u_min * u_min))
    u_init[-1] = 0.5 * math.log(1.0 - L / (u_max * u_max))

    I_box, u_opt, gnorm = newton_variational(xs, Vs, 1.0, u_init)
    I_opt_total = I_box + L / (4.0 * u_max * u_max)

    # Subtract I[h_omega] on [u_min, inf) so delta_I = I_* - I[h_omega].
    s_min = (2 * l + 1) / (2.0 * u_min)
    d_min = 1.0 / (2.0 * u_min)
    I_hw_raw = (
        0.5 * (2 * l + 1) * math.asinh(s_min)
        - 0.5 * math.atanh(d_min / math.hypot(1.0, s_min))
    )
    delta_I = I_opt_total - I_hw_raw
    ceiling = exact_C_l(l) * math.exp(-2.0 * delta_I)
    return delta_I, ceiling, gnorm, xs, u_opt


def asymptotic_hmatch_limit(l, u_min=1e-4, u_max=2000.0, n_pts=40000):
    """Evaluate lim_{M*omega -> 0+} T_{h_match} / T_{l, s_f} by integrating
    theta_match(u) - theta_omega(u) over the scale-invariant tail V_l = l(l+1)/u^2.
    """
    if n_pts % 2 == 1:
        n_pts += 1
    v_min, v_max = math.log(u_min), math.log(u_max)
    dv = (v_max - v_min) / n_pts
    L = float(l * (l + 1))

    def H_match(u):
        t = (u * u) / L
        e = math.exp(-t) if t < 700.0 else 0.0
        return math.sqrt(1.0 + (L / (u * u)) * (2.0 * e - 1.0))

    def integrand_v(v):
        u = math.exp(v)
        V = L / (u * u)
        Hm = H_match(u)
        eps = 1e-6
        dHm_du = (H_match(u * math.exp(eps)) - H_match(u * math.exp(-eps))) / (2.0 * eps * u)
        tm = 0.5 * math.hypot(dHm_du / Hm, (1.0 - V) / Hm - Hm)

        Hw = math.sqrt(1.0 + V)
        dHw_du = -V / (u * Hw)
        tw = 0.5 * math.hypot(dHw_du / Hw, -2.0 * V / Hw)
        return (tm - tw) * u

    total = integrand_v(v_min) + integrand_v(v_max)
    for i in range(1, n_pts):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * integrand_v(v_min + i * dv)
    delta_I = total * dv / 3.0 + L / (4.0 * u_max * u_max) - L / u_max
    C_l = exact_C_l(l)
    return delta_I, C_l, C_l * math.exp(-2.0 * delta_I)
