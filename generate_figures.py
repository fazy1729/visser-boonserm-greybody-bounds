"""Generate figures/fig1.pdf and figures/fig2.pdf with matplotlib."""

import math
import os
import matplotlib.pyplot as plt

from scattering import (
    exact_T_rn,
    exact_T_schw,
    eval_I_hw_rn,
    eval_I_hw_schw,
    sv_wormhole_eval_I,
    sv_wormhole_exact_T,
)
from variational import r_from_rstar, solve_centrifugal_tail, solve_schw_l0

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})


def make_fig1(out_path="figures/fig1.pdf"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Schwarzschild l = 0 absorption cross-section
    ws1 = [0.0]
    sig_ex, sig_hw, sig_const = [1.0], [1.0], [0.0]
    ws_opt, sig_opt = [0.0], [1.0]

    for i in range(1, 65):
        w = 0.40 * i / 64
        ws1.append(w)

        T0, _, _ = exact_T_schw(w, spin=0, l=0)
        sig_ex.append(T0 / (16.0 * w * w))

        Iw = eval_I_hw_schw(w, spin=0, l=0, n_pts=12000)
        sig_hw.append((1.0 / math.cosh(Iw) ** 2) / (16.0 * w * w))

        I_c = 1.0 / (8.0 * w)
        T_c = 0.0 if I_c > 350.0 else 1.0 / (math.cosh(I_c) ** 2)
        sig_const.append(T_c / (16.0 * w * w))

        if i % 2 == 0 or i == 1:
            I_st, _, _, _, _ = solve_schw_l0(w, N=450)
            ws_opt.append(w)
            sig_opt.append((1.0 / math.cosh(I_st) ** 2) / (16.0 * w * w))

    ax1.axhline(1.0, color="0.45", ls=":", lw=0.8)
    ax1.text(0.39, 1.04, r"$A_H = 16\pi M^2$", ha="right", va="bottom", fontsize=8.5, color="0.35")
    ax1.plot(ws1, sig_ex, color="#111111", lw=1.6, label=r"Exact ($l=0$)")
    ax1.plot(ws_opt, sig_opt, color="#8C1D40", lw=1.4, ls=(0, (4, 2)), label=r"Optimal ($T_*$)")
    ax1.plot(ws1, sig_hw, color="#1F5A8A", lw=1.4, ls="--", label=r"Static-mode ($h_\omega$)")
    ax1.plot(ws1, sig_const, color="#C95B16", lw=1.4, ls=":", label=r"Constant ($h\equiv\omega$)")
    ax1.set_xlim(0.0, 0.40)
    ax1.set_ylim(0.0, 2.25)
    ax1.set_xlabel(r"$M\omega$")
    ax1.set_ylabel(r"$\sigma_0(\omega)/A_H$")
    ax1.set_title(r"(a) Schwarzschild $l=0$ cross-section", y=-0.27, fontsize=10)
    ax1.legend(loc="upper right", frameon=False, fontsize=8.5)

    # Panel (b): Low-frequency s-wave accuracy across spacetimes
    ws2 = [0.0]
    r_eb, r_schw, r_rn = [1.0], [1.0], [1.0]
    ws_sv, r_sv = [0.0], [1.0]

    for i in range(1, 41):
        w = 0.10 * i / 40
        ws2.append(w)

        T_s, _, _ = exact_T_schw(w, spin=0, l=0)
        I_s = eval_I_hw_schw(w, spin=0, l=0, n_pts=12000)
        r_schw.append((1.0 / math.cosh(I_s) ** 2) / T_s)

        T_rn, _, _ = exact_T_rn(w, M=1.0, Q=0.8)
        I_rn = eval_I_hw_rn(w, M=1.0, Q=0.8, n_pts=12000)
        r_rn.append((1.0 / math.cosh(I_rn) ** 2) / T_rn)

        T_eb, _, _ = sv_wormhole_exact_T(w, M=0.0, a=1.0)
        I_eb = sv_wormhole_eval_I(w, M=0.0, a=1.0, n_pts=16000)
        r_eb.append((1.0 / math.cosh(I_eb) ** 2) / T_eb)

        if w <= 0.056:
            T_sv, _, _ = sv_wormhole_exact_T(w, M=1.0, a=2.5)
            I_sv = sv_wormhole_eval_I(w, M=1.0, a=2.5, n_pts=16000)
            ws_sv.append(w)
            r_sv.append((1.0 / math.cosh(I_sv) ** 2) / T_sv)

    ax2.axhline(1.0, color="0.45", ls=":", lw=0.8)
    ax2.plot(ws2, r_eb, color="#1B7837", lw=1.4, ls="--", label="Ellis–Bronnikov")
    ax2.plot(ws2, r_schw, color="#1F5A8A", lw=1.5, label="Schwarzschild")
    ax2.plot(ws2, r_rn, color="#7A3B8C", lw=1.4, ls="-.", label=r"RN ($Q=0.8M$)")
    ax2.plot(ws_sv, r_sv, color="#C95B16", lw=1.4, ls=":", label=r"SV ($a=2.5M$)")
    ax2.set_xlim(0.0, 0.10)
    ax2.set_ylim(0.55, 1.02)
    ax2.set_xlabel(r"$\tilde\omega$")
    ax2.set_ylabel(r"$T_{h_\omega}/T_0$")
    ax2.set_title(r"(b) Low-frequency $s$-wave exactness", y=-0.27, fontsize=10)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.98, 0.88), frameon=False, fontsize=8.5)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def make_fig2(out_path="figures/fig2.pdf"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Universal l = 1 centrifugal tail V_1(u) = 2/u^2
    _, _, _, xs_c, us_c = solve_centrifugal_tail(1, u_min=0.002, u_max=150.0, N=1200)
    u_pts, H_opt, H_match, H_hw = [], [], [], []
    for u, uv in zip(xs_c, us_c):
        if 0.40 <= u <= 6.10:
            u_pts.append(u)
            H_opt.append(math.exp(uv))
            H_match.append(math.sqrt(1.0 + (2.0 / (u * u)) * (2.0 * math.exp(-0.5 * u * u) - 1.0)))
            H_hw.append(math.sqrt(1.0 + 2.0 / (u * u)))

    u_wkb = [math.sqrt(2.0) + (6.05 - math.sqrt(2.0)) * (k / 200.0) ** 1.4 for k in range(201)]
    H_wkb = [math.sqrt(max(0.0, 1.0 - 2.0 / (u * u))) for u in u_wkb]

    ax1.axhline(1.0, color="0.45", ls=":", lw=0.8)
    ax1.plot(u_pts, H_opt, color="#111111", lw=1.6, label=r"Optimal ($H_*$)")
    ax1.plot(u_pts, H_match, color="#1F5A8A", lw=1.4, ls="--", label=r"Matched ($H_{\mathrm{match}}$)")
    ax1.plot(u_pts, H_hw, color="#C95B16", lw=1.4, ls="-.", label=r"Static-mode ($H_\omega$)")
    ax1.plot(u_wkb, H_wkb, color="#1B7837", lw=1.4, ls=":", label=r"WKB ($\sqrt{1-2/u^2}$)")
    ax1.set_xlim(0.0, 6.0)
    ax1.set_ylim(0.4, 2.5)
    ax1.set_xlabel(r"$u = \omega x$")
    ax1.set_ylabel(r"$H(u) = h/\omega$")
    ax1.set_title(r"(a) Universal $l=1$ centrifugal tail", y=-0.27, fontsize=10)
    ax1.legend(loc="upper right", frameon=False, fontsize=8.5)

    # Panel (b): Schwarzschild l = 0 optimal profile at Mw = 0.10
    w = 0.10
    _, _, _, xs_s, us_s = solve_schw_l0(w, N=1200)
    rs_pts, h_opt, h_hw = [], [], []
    for rs, uv in zip(xs_s, us_s):
        if -20.5 <= rs <= 40.5:
            r = r_from_rstar(rs)
            f = 1.0 - 2.0 / r
            yp = f / r
            sv = 1.0 / (r * r * (-math.log(f)))
            ym = max(0.0, 2.0 * sv - yp)
            rs_pts.append(rs)
            h_opt.append(math.exp(uv) / w)
            h_hw.append(math.sqrt(w * w + yp * ym) / w)

    rs_L, wkb_L = [], []
    for k in range(150):
        rs = -20.0 + 16.0 * k / 149.0
        r = r_from_rstar(rs)
        V = 2.0 * (1.0 - 2.0 / r) / (r ** 3)
        if w * w > V:
            rs_L.append(rs)
            wkb_L.append(math.sqrt(1.0 - V / (w * w)))

    rs_R, wkb_R = [], []
    for k in range(200):
        rs = 5.5 + 34.5 * k / 199.0
        r = r_from_rstar(rs)
        V = 2.0 * (1.0 - 2.0 / r) / (r ** 3)
        if w * w > V:
            rs_R.append(rs)
            wkb_R.append(math.sqrt(1.0 - V / (w * w)))

    ax2.axhline(1.0, color="0.45", ls=":", lw=0.8)
    ax2.plot(rs_pts, h_opt, color="#111111", lw=1.6, label=r"Optimal ($h_*$)")
    ax2.plot(rs_pts, h_hw, color="#C95B16", lw=1.4, ls="-.", label=r"Static-mode ($h_\omega$)")
    ax2.plot(rs_L, wkb_L, color="#1B7837", lw=1.4, ls=":", label=r"WKB ($\sqrt{1-V/\omega^2}$)")
    ax2.plot(rs_R, wkb_R, color="#1B7837", lw=1.4, ls=":")
    ax2.set_xlim(-20.0, 40.0)
    ax2.set_ylim(0.55, 1.55)
    ax2.set_xlabel(r"$r_*/M$")
    ax2.set_ylabel(r"$h(r_*)/\omega$")
    ax2.set_title(r"(b) Schwarzschild $l=0$ ($M\omega=0.10$)", y=-0.27, fontsize=10)
    ax2.legend(loc="upper right", frameon=False, fontsize=8.5)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    make_fig1("figures/fig1.pdf")
    make_fig2("figures/fig2.pdf")
