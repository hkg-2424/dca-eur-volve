import math
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Load real Equinor Volve Well 15/9-F-12 monthly production data
df = pd.read_csv("data/real_volve_15_9_F12_monthly.csv")
peak_idx = df["Oil_Rate_bopd"].idxmax()  # 2008-12-01 (37,389.48 BOPD)

# Pre-peak ramp-up cumulative oil (2008-02 to 2008-11)
pre_peak_mmstb = df.iloc[:peak_idx]["Oil_Vol_Monthly_stb"].sum() / 1e6

# Primary continuous waterflood decline window (2008-12 to 2014-11, before Dec 2014 shut-in / Jan 2015 sidetrack)
dec = df.iloc[peak_idx:82].copy().reset_index(drop=True)
dec = dec[dec["Oil_Rate_bopd"] > 500].reset_index(drop=True)  # remove partial shut-in outlier (Sep 2012)

t = np.arange(len(dec)) / 12.0  # elapsed decline time in years
q = dec["Oil_Rate_bopd"].values
np_obs_decline = np.cumsum(dec["Oil_Vol_Monthly_stb"].values) / 1e6

# Two-point endpoints & economic cutoff
t1, q1 = t[0], q[0]
t2, q2 = t[-1], q[-1]
qf = 50.0  # economic limit (BOPD)

# 2. Semi-log linear regression check for Exponential decline: ln(q) = ln(qi) - Di * t
slope, intercept = np.polyfit(t, np.log(q), 1)
D_exp_fit = -slope
qi_exp_fit = math.exp(intercept)

# 3. Classical Arps decline rates (Exponential b=0, Hyperbolic b=0.5, Harmonic b=1.0)
D_exp = math.log(q1 / q2) / (t2 - t1)
b_hyp = 0.5
D_hyp = ((q1 / q2) ** b_hyp - 1.0) / (b_hyp * (t2 - t1))
D_harm = (q1 - q2) / (q2 * (t2 - t1))


def forecast_arps(decline_type, b=0.0):
    """Forecast rate, remaining life, and EUR down to economic limit qf."""
    if decline_type == "Exponential":
        D = D_exp
        q_hist = q1 * np.exp(-D * (t - t1))
        t_abandon = t1 + math.log(q1 / qf) / D
        t_ext = np.linspace(t2, t_abandon, 200)
        q_ext = q1 * np.exp(-D * (t_ext - t1))
        np_rem = 365.25 * (q2 - qf) / D / 1e6
    elif decline_type == "Hyperbolic":
        D = D_hyp
        q_hist = q1 / ((1.0 + b * D * (t - t1)) ** (1.0 / b))
        t_abandon = t1 + ((q1 / qf) ** b - 1.0) / (b * D)
        t_ext = np.linspace(t2, t_abandon, 200)
        q_ext = q1 / ((1.0 + b * D * (t_ext - t1)) ** (1.0 / b))
        np_rem = 365.25 * (q1 ** b) / ((1.0 - b) * D) * (q2 ** (1.0 - b) - qf ** (1.0 - b)) / 1e6
    else:  # Harmonic (b = 1.0)
        D = D_harm
        q_hist = q1 / (1.0 + D * (t - t1))
        t_abandon = t1 + (q1 / qf - 1.0) / D
        t_ext = np.linspace(t2, t_abandon, 200)
        q_ext = q1 / (1.0 + D * (t_ext - t1))
        np_rem = 365.25 * (q1 / D) * math.log(q2 / qf) / 1e6

    r2 = 1.0 - np.sum((q - q_hist) ** 2) / np.sum((q - np.mean(q)) ** 2)
    eur_total = pre_peak_mmstb + np_obs_decline[-1] + np_rem
    return D, r2, t_abandon - t2, np_rem, eur_total, q_hist, t_ext, q_ext


# 4. Evaluate models and print summary table
models = [("Exponential", 0.0), ("Hyperbolic", b_hyp), ("Harmonic", 1.0)]
rows, curves = [], {}
for name, b_val in models:
    D_val, r2_val, rem_yrs, np_rem, eur, q_h, t_ex, q_ex = forecast_arps(name, b_val)
    rows.append({
        "Model": name, "b": b_val, "Di (/yr)": round(D_val, 4),
        "R2": round(r2_val, 4), "Rem. Life (yr)": round(rem_yrs, 2),
        "Rem. Reserves (MMSTB)": round(np_rem, 2), "Total EUR (MMSTB)": round(eur, 2),
    })
    curves[name] = (q_h, t_ex, q_ex, eur)

summary = pd.DataFrame(rows)
print(f"Volve 15/9-F-12 | Semi-log Fit: qi={qi_exp_fit:.1f} BOPD, Di={D_exp_fit:.4f}/yr")
print(f"Observed Pre-Peak: {pre_peak_mmstb:.2f} MMSTB | Observed Decline: {np_obs_decline[-1]:.2f} MMSTB\n")
print(summary.to_string(index=False))

# 5. Save Matplotlib plots
os.makedirs("plots", exist_ok=True)
colors = {"Exponential": "#1f77b4", "Hyperbolic": "#ff7f0e", "Harmonic": "#d62728"}

plt.figure(figsize=(9, 5))
plt.scatter(t, q, color="black", s=22, alpha=0.75, label="Volve 15/9-F-12 Actual")
for name, _ in models:
    q_h, t_ex, q_ex, _ = curves[name]
    plt.plot(t, q_h, color=colors[name], lw=2, label=f"{name} (Fit)")
    plt.plot(t_ex, q_ex, color=colors[name], lw=1.6, ls="--")
plt.axhline(qf, color="gray", ls=":", label=f"Economic Limit ({qf:.0f} BOPD)")
plt.xlim(0, 15)
plt.ylim(0, 40000)
plt.xlabel("Time Since Peak Production (Years)")
plt.ylabel("Oil Production Rate (BOPD)")
plt.title("Arps Decline Curve Analysis & Forecast — Equinor Volve Well 15/9-F-12")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/volve_dca_rate_forecast.png", dpi=200)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(t, pre_peak_mmstb + np_obs_decline, "ko-", ms=3, lw=1.5, label="Observed Cumulative Oil")
for name, b_val in models:
    _, t_ex, q_ex, eur = curves[name]
    np_ex = pre_peak_mmstb + np_obs_decline[-1] + np.cumsum(np.diff(np.insert(t_ex, 0, t2)) * q_ex * 365.25) / 1e6
    plt.plot(t_ex, np_ex, color=colors[name], lw=2, ls="--", label=f"{name} Forecast (EUR = {eur:.2f} MMSTB)")
    if name == "Exponential":
        plt.scatter([t_ex[-1]], [np_ex[-1]], color=colors[name], zorder=5)
        plt.annotate(f"Abandonment: {t_ex[-1]:.1f} yr", (t_ex[-1], np_ex[-1]), textcoords="offset points", xytext=(-20, -16), fontsize=8.5, color=colors[name])
plt.xlim(0, 15)
plt.ylim(0, 36)
plt.xlabel("Time Since Peak Production (Years)")
plt.ylabel("Cumulative Oil Production (MMSTB)")
plt.title("Cumulative Oil Recovery & EUR Forecast — Equinor Volve Well 15/9-F-12")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/volve_dca_cumulative_eur.png", dpi=200)
plt.close()
