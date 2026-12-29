# Optimality of Visser-Boonserm Greybody Bounds

Standalone Python 3 scripts to reproduce all tables, numerical checks, and figures in *"Optimality of Visser-Boonserm greybody bounds"* by Florin Manea.

## Requirements

- Python 3 (no external packages needed to reproduce all tables and checks)
- `matplotlib` (only needed to regenerate the two PDF figures)

## Files

- `scattering.py`: computes exact transmission probabilities and evaluates the closed-form lower bounds (`h_omega`, `h_match`, and WKB) for Schwarzschild, Reissner-Nordstrom, Simpson-Visser, and Ellis-Bronnikov spacetimes.
- `variational.py`: computes the optimal auxiliary profile `h_*` and minimal action `I_*` for Schwarzschild (`l = 0`) and for the centrifugal tail `V_l(u) = l(l+1)/u^2`.
- `reproduce_results.py`: prints Tables 1-3, the low-frequency ceilings, the WKB/`h_match` crossovers, the charged black hole and wormhole checks, and the convergence checks in Appendix B.
- `generate_figures.py`: generates `figures/fig1.pdf` and `figures/fig2.pdf`.

## How to run

```bash
python3 reproduce_results.py            # run all tables and checks
python3 reproduce_results.py --table1   # Table 1 (Schwarzschild l = 0)
python3 reproduce_results.py --table2   # Table 2, ceilings, and crossovers
python3 reproduce_results.py --table3   # Table 3 (Hawking flux and luminosity)
python3 reproduce_results.py --other    # Reissner-Nordstrom and Simpson-Visser / wormholes
python3 reproduce_results.py --checks   # Appendix B convergence checks
python3 generate_figures.py             # regenerate figures/fig1.pdf and figures/fig2.pdf
```
