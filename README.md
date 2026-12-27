# Decline Curve Analysis (DCA) & EUR Forecasting — Equinor Volve Field

Python script performing Arps Decline Curve Analysis and Estimated Ultimate Recovery (EUR) forecasting on monthly oil production data from Equinor Volve Well `15/9-F-12` (`2008-12` to `2014-11` primary waterflood decline, economic limit $q_f = 50\text{ BOPD}$).

## Equations
- **Exponential ($b = 0$):** $q(t) = q_1 e^{-D t}$, $D = \frac{\ln(q_1/q_2)}{t_2 - t_1}$
- **Hyperbolic ($b = 0.5$):** $q(t) = \frac{q_1}{(1 + b D t)^{1/b}}$, $D = \frac{(q_1/q_2)^b - 1}{b(t_2 - t_1)}$
- **Harmonic ($b = 1.0$):** $q(t) = \frac{q_1}{1 + D t}$, $D = \frac{q_1 - q_2}{q_2(t_2 - t_1)}$

## How to Run
```bash
pip install numpy pandas matplotlib
python dca_volve.py
```

## Results
- Semi-log linear fit ($\ln q$ vs. $t$): $q_i = 37,560.5\text{ BOPD}$, $D_i = 0.6343/\text{yr}$
- Observed cumulative oil: `6.33 MMSTB` (pre-peak) + `20.90 MMSTB` (decline window)

| Model | $b$ | $D_i$ (/yr) | $R^2$ | Rem. Life (yr) | Rem. Reserves (MMSTB) | Total EUR (MMSTB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exponential | 0.0 | 0.6191 | 0.8829 | 4.85 | 0.57 | 27.81 |
| Hyperbolic | 0.5 | 1.7434 | 0.5766 | 24.39 | 2.00 | 29.24 |
| Harmonic | 1.0 | 6.1761 | 0.1338 | 115.08 | 6.65 | 33.88 |

**Observation:** Pressure maintenance from seawater injection sustains oil rates until breakthrough, making Exponential decline ($b = 0$, $R^2 = 0.88$) fit the Volve production history well compared to Harmonic ($R^2 = 0.13$), which overestimates remaining tail reserves.

## Plots
![Decline Curve Forecast](plots/volve_dca_rate_forecast.png)
![Cumulative Oil & EUR](plots/volve_dca_cumulative_eur.png)
