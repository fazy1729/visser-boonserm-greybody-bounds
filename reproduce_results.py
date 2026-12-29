"""Reproduce all tables, ceilings, spacetime benchmarks, and convergence checks
reported in 'Optimality of Visser-Boonserm greybody bounds'.

Usage:
    python3 reproduce_results.py            # run all sections
    python3 reproduce_results.py --table1   # Schwarzschild l = 0 (Table 1)
    python3 reproduce_results.py --table2   # higher multipoles & spins (Table 2)
    python3 reproduce_results.py --table3   # Hawking emission (Table 3)
    python3 reproduce_results.py --other    # RN, Simpson-Visser, Ellis-Bronnikov
    python3 reproduce_results.py --checks   # Appendix B convergence & 3-start checks
"""

import argparse
import math

from scattering import (
    exact_T_rn,
    exact_T_schw,
    eval_I_hmatch_schw,
    eval_I_hw_rn,
    eval_I_hw_schw,
    eval_T_wkb_schw,
    rn_horizons,
    schw_V_max,
    sv_regbh_eval_I,
    sv_regbh_exact_T,
    sv_wormhole_eval_I,
    sv_wormhole_exact_T,
)
from variational import (
    asymptotic_hmatch_limit,
    solve_centrifugal_tail,
    solve_schw_l0,
)


def run_table1():
    print("\nTable 1: Schwarzschild l = 0 (M = 1)")
    print(f"{'Mw':>6} {'eta':>10} {'I[hw]':>10} {'I*(1600)':>10} {'T0':>11} "
          f"{'Thw/T0':>8} {'T*/T0':>8} {'sig_hw/AH':>10} {'|dI_grid|':>10}")
    print("-" * 92)

    max_grid_diff = 0.0
    for w in [0.200, 0.100, 0.050, 0.020, 0.010, 0.005, 0.001]:
        T0, eta, _ = exact_T_schw(w, spin=0, l=0, dz_cap=0.01)
        I_hw = eval_I_hw_schw(w, spin=0, l=0)
        T_hw = 1.0 / (math.cosh(I_hw) ** 2)
        I800, _, _, _, _ = solve_schw_l0(w, N=800)
        I1600, _, _, _, _ = solve_schw_l0(w, N=1600)
        T_star = 1.0 / (math.cosh(I1600) ** 2)
        sig_ratio = T_hw / (16.0 * w * w)
        diff = abs(I1600 - I800)
        max_grid_diff = max(max_grid_diff, diff)
        print(f"{w:6.3f} {eta:10.6f} {I_hw:10.6f} {I1600:10.6f} {T0:11.4e} "
              f"{T_hw/T0:8.4f} {T_star/T0:8.4f} {sig_ratio:10.4f} {diff:10.2e}")

    print(f"Max |I*(1600) - I*(800)| across Table 1: {max_grid_diff:.2e}")

    # Intermediate minimum near Mw = 0.18 and high-frequency recovery at Mw = 0.40.
    for w in [0.18, 0.40]:
        T0, _, _ = exact_T_schw(w, spin=0, l=0)
        I_star, _, _, _, _ = solve_schw_l0(w, N=800)
        T_star = 1.0 / (math.cosh(I_star) ** 2)
        print(f"Check Mw = {w:.2f}: T*/T0 = {T_star/T0:.4f}")


def run_table2():
    print("\nTable 2: Schwarzschild higher multipoles and higher spins (M = 1)")
    print(f"{'Mode':<22} {'Mw':>5} {'eta':>10} {'I[hw]':>10} {'T_ex':>11} "
          f"{'Thw/T':>7} {'Tm/T':>7} {'min_h2':>7}")
    print("-" * 86)

    cases = [
        (0, 1, "Scalar (s=0, l=1)", [0.10, 0.05, 0.02, 0.01]),
        (1, 1, "Photon (s=1, l=1)", [0.10, 0.05, 0.02, 0.01]),
        (2, 2, "Graviton (s=2, l=2)", [0.20, 0.10, 0.05, 0.02]),
    ]
    for spin, l, label, ws in cases:
        for w in ws:
            T_ex, eta, _ = exact_T_schw(w, spin=spin, l=l)
            I_hw = eval_I_hw_schw(w, spin=spin, l=l)
            T_hw = 1.0 / (math.cosh(I_hw) ** 2)
            I_m, min_r = eval_I_hmatch_schw(w, spin=spin, l=l)
            T_m = 1.0 / (math.cosh(I_m) ** 2)
            print(f"{label:<22} {w:5.2f} {eta:10.6f} {I_hw:10.6f} {T_ex:11.4e} "
                  f"{T_hw/T_ex:7.4f} {T_m/T_ex:7.4f} {min_r:7.4f}")

    print("\nLow-frequency h_match limits and scale-invariant centrifugal ceilings:")
    for l in [1, 2, 3]:
        _, Cl, match_lim = asymptotic_hmatch_limit(l)
        _, c600, _, _, _ = solve_centrifugal_tail(l, u_min=0.005, u_max=80.0, N=600)
        _, c1200, _, _, _ = solve_centrifugal_tail(l, u_min=0.002, u_max=150.0, N=1200)
        _, c2400, _, _, _ = solve_centrifugal_tail(l, u_min=0.001, u_max=200.0, N=2400)
        d_opt = -0.5 * math.log(c2400)
        print(f"  l={l}: C_l={Cl:.6f} | h_match lim={match_lim:.4f} | "
              f"ceiling N=600/1200/2400: {c600:.4f} -> {c1200:.4f} -> {c2400:.4f} "
              f"(delta_opt={d_opt:.4f})")

    # WKB vs h_match near the barrier peak.
    T_ex_273, _, _ = exact_T_schw(0.273, spin=1, l=1)
    Im_273, _ = eval_I_hmatch_schw(0.273, spin=1, l=1, n_pts=20000)
    Tm_273 = 1.0 / (math.cosh(Im_273) ** 2)
    Twkb_273 = eval_T_wkb_schw(0.273, spin=1, l=1)
    print(f"\nPhoton peak check (Mw=0.273, sqrt(V_max)={math.sqrt(schw_V_max(1, 1)):.4f}): "
          f"T_match/T={Tm_273/T_ex_273:.4f}, T_WKB/T={Twkb_273/T_ex_273:.4f}")

    for spin, l, name, lo, hi in [
        (1, 1, "Photon", 0.275, 0.290),
        (2, 2, "Graviton", 0.390, 0.400),
    ]:
        a, b = lo, hi
        for _ in range(18):
            mid = 0.5 * (a + b)
            Im, _ = eval_I_hmatch_schw(mid, spin=spin, l=l, n_pts=12000)
            Tm = 1.0 / (math.cosh(Im) ** 2)
            Tw = eval_T_wkb_schw(mid, spin=spin, l=l)
            if Tw < Tm:
                a = mid
            else:
                b = mid
        print(f"{name} WKB/h_match crossover: Mw = {0.5*(a+b):.4f} "
              f"(sqrt(V_max) = {math.sqrt(schw_V_max(spin, l)):.4f})")


def run_table3():
    print("\nTable 3: Schwarzschild l = 0 massless scalar Hawking flux and luminosity (M = 1)")
    w_max = 0.60
    n_w = 120
    dw = w_max / n_w

    sums_flux = {"exact": 0.0, "opt": 0.0, "const": 0.0, "hw": 0.0}
    sums_lum = {"exact": 0.0, "opt": 0.0, "const": 0.0, "hw": 0.0}

    for i in range(1, n_w + 1):
        w = i * dw
        weight = 1.0 if i == n_w else (4.0 if i % 2 == 1 else 2.0)
        planck = 1.0 / (2.0 * math.pi * math.expm1(8.0 * math.pi * w))

        T0, _, _ = exact_T_schw(w, spin=0, l=0)
        I_star, _, _, _, _ = solve_schw_l0(w, N=600)
        T_star = 1.0 / (math.cosh(I_star) ** 2)
        I_const = 1.0 / (8.0 * w)
        T_const = 0.0 if I_const > 350.0 else 1.0 / (math.cosh(I_const) ** 2)
        I_hw = eval_I_hw_schw(w, spin=0, l=0, n_pts=12000)
        T_hw = 1.0 / (math.cosh(I_hw) ** 2)

        for key, Tval in [("exact", T0), ("opt", T_star), ("const", T_const), ("hw", T_hw)]:
            f_val = Tval * planck
            sums_flux[key] += weight * f_val
            sums_lum[key] += weight * w * f_val

    scale = dw / 3.0
    flux = {k: v * scale for k, v in sums_flux.items()}
    lum = {k: v * scale for k, v in sums_lum.items()}

    print(f"{'Method':<22} {'M dN0/dt':>12} {'% exact':>9} {'M^2 P0':>12} {'% exact':>9}")
    print("-" * 68)
    for key, name in [
        ("exact", "Exact l=0 scalar"),
        ("opt", "Optimal (T*)"),
        ("const", "Constant (h=omega)"),
        ("hw", "Static-mode (h_omega)"),
    ]:
        print(f"{name:<22} {flux[key]:12.3e} {100.0*flux[key]/flux['exact']:8.1f}% "
              f"{lum[key]:12.3e} {100.0*lum[key]/lum['exact']:8.1f}%")

    # Total scalar luminosity summed over l = 0..3 as a benchmark check.
    # Start from the l = 0 exact luminosity already computed above, then add l = 1, 2, 3.
    P_by_l = {0: lum["exact"]}
    n_steps = 80
    dw_l = w_max / n_steps
    for l in [1, 2, 3]:
        s_l = 0.0
        for i in range(1, n_steps + 1):
            w = i * dw_l
            weight = 1.0 if i == n_steps else (4.0 if i % 2 == 1 else 2.0)
            T_l, _, _ = exact_T_schw(w, spin=0, l=l, r_mult=400.0)
            s_l += weight * (2 * l + 1) * w * T_l / (2.0 * math.pi * math.expm1(8.0 * math.pi * w))
        P_by_l[l] = s_l * dw_l / 3.0
    P_tot = sum(P_by_l.values())
    print(f"Total scalar luminosity (l = 0..3): M^2 P_tot = {P_tot:.3e} "
          f"(l=0: {P_by_l[0]:.3e}, l=1: {P_by_l[1]:.3e}, l=2: {P_by_l[2]:.3e}, l=3: {P_by_l[3]:.3e})")


def run_other_spacetimes():
    print("\nOther static black holes and traversable wormholes at low frequency (w = 0.002):")
    w = 0.002

    # Reissner-Nordstrom (M = 1, Q = 0.8)
    rp, _ = rn_horizons(1.0, 0.8)
    T_rn, _, u_rn = exact_T_rn(w, M=1.0, Q=0.8)
    I_rn = eval_I_hw_rn(w, M=1.0, Q=0.8)
    Th_rn = 1.0 / (math.cosh(I_rn) ** 2)
    sig_rn = Th_rn / (4.0 * rp * rp * w * w)
    print(f"  RN (M=1, Q=0.8, r+={rp:.1f}): T_hw/T0 = {Th_rn/T_rn:.4f}, "
          f"sig_hw/A_H = {sig_rn:.4f}, unitarity = {u_rn:.1e}")

    # Simpson-Visser regular black hole (M = 1, a = 1.5, R_H = 2)
    T_rbh, _, u_rbh = sv_regbh_exact_T(w, M=1.0, a=1.5)
    I_rbh = sv_regbh_eval_I(w, M=1.0, a=1.5)
    Th_rbh = 1.0 / (math.cosh(I_rbh) ** 2)
    sig_rbh = Th_rbh / (16.0 * w * w)
    print(f"  SV regular BH (M=1, a=1.5): T_hw/T0 = {Th_rbh/T_rbh:.4f}, "
          f"sig_hw/A_H = {sig_rbh:.4f}, unitarity = {u_rbh:.1e}")

    # Ellis-Bronnikov wormhole (M = 0, a = 1)
    T_eb, _, u_eb = sv_wormhole_exact_T(w, M=0.0, a=1.0)
    I_eb = sv_wormhole_eval_I(w, M=0.0, a=1.0)
    Th_eb = 1.0 / (math.cosh(I_eb) ** 2)
    print(f"  Ellis-Bronnikov (M=0, a=1): T_hw/T0 = {Th_eb/T_eb:.6f}, unitarity = {u_eb:.1e}")

    # Massive Simpson-Visser wormhole (M = 1, a = 2.5)
    T_sv, eta_sv, u_sv = sv_wormhole_exact_T(w, M=1.0, a=2.5)
    I_sv = sv_wormhole_eval_I(w, M=1.0, a=2.5)
    Th_sv = 1.0 / (math.cosh(I_sv) ** 2)
    print(f"  SV wormhole (M=1, a=2.5):   T_hw/T0 = {Th_sv/T_sv:.4f}, "
          f"(I - eta)/w = {(I_sv - eta_sv)/w:.2f}, unitarity = {u_sv:.1e}")


def run_checks():
    print("\nAppendix B verification checks:")
    print("1. Three-start uniqueness check on Schwarzschild l = 0 (Mw = 0.10, N = 400):")
    for mode in ["flat", "high", "low"]:
        I_tot, I_box, gnorm, _, _ = solve_schw_l0(0.10, N=400, init_mode=mode)
        print(f"   init={mode:<5}: I_box = {I_box:.6f}, I_total = {I_tot:.6f}, gnorm = {gnorm:.1e}")

    print("2. Far-field matching radius convergence (r_max = 1500/w -> 6000/w):")
    for spin, l, w in [(0, 1, 0.01), (1, 1, 0.01), (2, 2, 0.02)]:
        T1, _, u1 = exact_T_schw(w, spin=spin, l=l, r_mult=1500.0)
        T3, _, u3 = exact_T_schw(w, spin=spin, l=l, r_mult=6000.0)
        print(f"   (s={spin}, l={l}, Mw={w:.2f}): rel_diff = {abs(T1-T3)/T3:.2e}, "
              f"unitarity = {max(u1, u3):.1e}")


def main():
    parser = argparse.ArgumentParser(description="Reproduce manuscript tables and checks.")
    parser.add_argument("--table1", action="store_true")
    parser.add_argument("--table2", action="store_true")
    parser.add_argument("--table3", action="store_true")
    parser.add_argument("--other", action="store_true")
    parser.add_argument("--checks", action="store_true")
    args = parser.parse_args()

    run_all = not (args.table1 or args.table2 or args.table3 or args.other or args.checks)
    if run_all or args.table1:
        run_table1()
    if run_all or args.table2:
        run_table2()
    if run_all or args.table3:
        run_table3()
    if run_all or args.other:
        run_other_spacetimes()
    if run_all or args.checks:
        run_checks()


if __name__ == "__main__":
    main()
