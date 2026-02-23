# figures.py
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

from model import PARAMS, BatteryModel, Inputs, OCVModel


# -------------------------------------------------------
# Temperature model: choose fQ_T(Tc), fR_T(Tc)
# Edit these to change how temperature impacts the model.
# -------------------------------------------------------
def fQ_T_of_Tc(Tc: float) -> float:
    """
    Capacity multiplier.
    25C -> 1.00
    0C  -> 0.85
    -10C-> 0.75
    (clamped outside range)
    """
    Tc = float(Tc)
    if Tc >= 25.0:
        return 1.0
    if Tc >= 0.0:
        # linear from 0.85 at 0C to 1.0 at 25C
        return 0.85 + (Tc / 25.0) * (1.0 - 0.85)
    if Tc >= -10.0:
        # linear from 0.75 at -10C to 0.85 at 0C
        return 0.75 + ((Tc + 10.0) / 10.0) * (0.85 - 0.75)
    return 0.75


def fR_T_of_Tc(Tc: float) -> float:
    """
    Resistance multiplier.
    25C -> 1.00
    0C  -> 1.40
    -10C-> 1.80
    (clamped outside range)
    """
    Tc = float(Tc)
    if Tc >= 25.0:
        return 1.0
    if Tc >= 0.0:
        # linear from 1.4 at 0C to 1.0 at 25C
        return 1.4 + (Tc / 25.0) * (1.0 - 1.4)
    if Tc >= -10.0:
        # linear from 1.8 at -10C to 1.4 at 0C
        return 1.8 + ((Tc + 10.0) / 10.0) * (1.4 - 1.8)
    return 1.8


def make_model_at_temp(base_params: Dict, Tc: float) -> BatteryModel:
    p = dict(base_params)
    p["fQ_T"] = float(fQ_T_of_Tc(Tc))
    p["fR_T"] = float(fR_T_of_Tc(Tc))
    return BatteryModel(p, ocv=OCVModel(v_full=4.2, v_empty=3.0, shape=1.6))


# -------------------------------------------------------
# YOU CHANGE TEMPERATURES HERE
# -------------------------------------------------------

# Global temperatures to plot for every scenario (simple + clean)
TEMPS_C: List[float] = [25.0, 10.0, 0.0, -10.0]

# OR: per-scenario override (uncomment to use)
# SCENARIO_TEMPS = {
#     "Idle screen off (WiFi)": [25.0, 0.0, -10.0],
#     "Reading (screen low)":   [25.0, 10.0],
#     "Video stream (cell_good)": [25.0, 0.0],
#     "Navigation (GPS+weak)":  [25.0, 0.0, -10.0],
#     "Gaming (high CPU)":      [25.0, 10.0, 0.0, -10.0],
# }


# -------------------------------------------------------
# Scenarios (usage knobs)
# -------------------------------------------------------
SCENARIOS: List[Tuple[str, Inputs]] = [
    ("Idle screen off (WiFi)", Inputs(s=0, brightness=0.0, ell=0.1, net_mode="wifi",      traffic_u=0.05, gps_on=0, r_bg=0.2)),
    ("Reading (screen low)",   Inputs(s=1, brightness=0.2, ell=0.2, net_mode="wifi",      traffic_u=0.08, gps_on=0, r_bg=0.2)),
    ("Video stream (cell_good)", Inputs(s=1, brightness=0.5, ell=0.4, net_mode="cell_good", traffic_u=0.9,  gps_on=0, r_bg=0.25)),
    ("Navigation (GPS+weak)",  Inputs(s=1, brightness=0.6, ell=0.3, net_mode="cell_weak", traffic_u=0.5,  gps_on=1, r_bg=0.3)),
    ("Gaming (high CPU)",      Inputs(s=1, brightness=0.7, ell=0.95, net_mode="wifi",     traffic_u=0.2,  gps_on=0, r_bg=0.25)),
]


# -------------------------------------------------------
# Plot helpers
# -------------------------------------------------------
def ensure_outdir(outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)


def savefig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved: {path}")


def fig_time_to_empty_by_temp(base_params: Dict, outdir: str) -> None:
    """
    For each scenario, plot time-to-empty vs initial SOC, with one curve per temperature.
    All figures share the same y-axis scale.
    """
    ensure_outdir(outdir)
    soc_grid = np.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=float)

    # ---------- pass 1: find global ymax across ALL scenarios + temps ----------
    global_ymax = 0.0

    # Choose temperatures: either per-scenario override or global TEMPS_C
    # (kept consistent with your existing structure)
    for scen_name, u in SCENARIOS:
        temps = TEMPS_C
        # if "SCENARIO_TEMPS" in globals():
        #     temps = globals()["SCENARIO_TEMPS"].get(scen_name, TEMPS_C)

        for Tc in temps:
            model = make_model_at_temp(base_params, Tc)
            tte = np.array([model.time_to_empty_hours(s0, u, dt_sec=10.0) for s0 in soc_grid], dtype=float)
            if np.isfinite(tte).any():
                global_ymax = max(global_ymax, float(np.nanmax(tte)))

    # Add a little headroom so top points don't touch the frame
    if global_ymax <= 0 or not np.isfinite(global_ymax):
        global_ymax = 1.0
    y_top = global_ymax * 1.05

    # ---------- pass 2: plot, enforcing shared y-limits ----------
    for scen_name, u in SCENARIOS:
        plt.figure()

        temps = TEMPS_C
        # if "SCENARIO_TEMPS" in globals():
        #     temps = globals()["SCENARIO_TEMPS"].get(scen_name, TEMPS_C)

        for Tc in temps:
            model = make_model_at_temp(base_params, Tc)
            tte = np.array([model.time_to_empty_hours(s0, u, dt_sec=10.0) for s0 in soc_grid], dtype=float)
            plt.plot(soc_grid, tte, marker="o", label=f"{Tc:g}°C")

        plt.xlabel("Initial SOC")
        plt.ylabel("Time-to-empty (hours)")
        plt.title(f"Time-to-empty vs initial SOC\n{scen_name} (temperature curves)")
        plt.legend()

        # Force identical y-axis scaling across all scenario figures
        plt.ylim(0.0, y_top)

        savefig(os.path.join(outdir, f"model_tte_{slug(scen_name)}.png"))

def fig_voltage_sag_by_temp(base_params: Dict, outdir: str) -> None:
    """
    For each scenario, plot terminal voltage vs SOC, with one curve per temperature.
    """
    ensure_outdir(outdir)
    soc = np.linspace(0.0, 1.0, 101)

    for scen_name, u in SCENARIOS:
        plt.figure()

        temps = TEMPS_C
        # if "SCENARIO_TEMPS" in globals():
        #     temps = globals()["SCENARIO_TEMPS"].get(scen_name, TEMPS_C)

        for Tc in temps:
            model = make_model_at_temp(base_params, Tc)
            V = np.array([model.terminal_voltage_V(float(s), u) for s in soc], dtype=float)
            plt.plot(soc, V, label=f"{Tc:g}°C")

        plt.axhline(float(base_params["Vmin"]), linestyle="--")
        plt.xlabel("SOC")
        plt.ylabel("Terminal voltage (V)")
        plt.title(f"Voltage sag vs SOC\n{scen_name} (temperature curves)")
        plt.legend()
        savefig(os.path.join(outdir, f"model_voltage_sag_{slug(scen_name)}.png"))


def fig_current_by_temp(base_params: Dict, outdir: str) -> None:
    """
    For each scenario, plot current vs SOC, with one curve per temperature.
    """
    ensure_outdir(outdir)
    soc = np.linspace(0.0, 1.0, 101)

    for scen_name, u in SCENARIOS:
        plt.figure()

        temps = TEMPS_C
        # if "SCENARIO_TEMPS" in globals():
        #     temps = globals()["SCENARIO_TEMPS"].get(scen_name, TEMPS_C)

        for Tc in temps:
            model = make_model_at_temp(base_params, Tc)
            I = np.array([model.current_A(float(s), u) for s in soc], dtype=float)
            plt.plot(soc, I, label=f"{Tc:g}°C")

        plt.xlabel("SOC")
        plt.ylabel("Current (A)")
        plt.title(f"Current vs SOC\n{scen_name} (temperature curves)")
        plt.legend()
        savefig(os.path.join(outdir, f"model_current_{slug(scen_name)}.png"))


def fig_power_breakdown(base_params: Dict, outdir: str) -> None:
    """
    Power breakdown is not SOC-dependent in this simplified setup (it depends on u),
    but we can still show it for each scenario at 'nominal' temperature (25C).
    """
    ensure_outdir(outdir)
    Tc = 25.0
    model = make_model_at_temp(base_params, Tc)

    for scen_name, u in SCENARIOS:
        comps = model.power_components(u)
        keys = list(comps.keys())
        vals = [comps[k] for k in keys]

        plt.figure()
        plt.bar(range(len(keys)), vals)
        plt.xticks(range(len(keys)), keys, rotation=30, ha="right")
        plt.ylabel("Power (W)")
        plt.title(f"Power breakdown @ {Tc:g}°C\n{scen_name}")
        savefig(os.path.join(outdir, f"model_power_{slug(scen_name)}.png"))


def slug(s: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in s).strip("_")


def main() -> None:
    outdir = "figures_out"
    base_params = dict(PARAMS)

    # Generate figures
    fig_time_to_empty_by_temp(base_params, outdir)
    fig_voltage_sag_by_temp(base_params, outdir)
    fig_current_by_temp(base_params, outdir)
    fig_power_breakdown(base_params, outdir)

def _to_numeric(series: pd.Series) -> pd.Series:
    """
    Coerce messy numeric strings like '45%', '1,234', ' 0.87 ' to floats.
    Non-parsable -> NaN.
    """
    s = series.astype(str).str.strip()
    s = s.str.replace(",", "", regex=False)
    s = s.str.replace("%", "", regex=False)
    # keep digits, dot, minus, exponent notation
    s = s.str.replace(r"[^0-9eE\.\-\+]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# assumes you have BatteryModel, Inputs available from your model.py
# from model import BatteryModel, Inputs

def build_inputs_from_row(row) -> "Inputs":
    """
    Map your dataset row -> model Inputs.
    Adjust thresholds as needed.
    """
    # screen on if brightness > 0
    brightness = float(row.get("Screen_Brightness", 0.0))
    s = 1.0 if brightness > 0 else 0.0

    # cpu load proxy from CPU/GPU frequency (normalize crudely)
    f = float(row.get("CPU/GPU_Frequency_GHz", 0.0))
    ell = min(max(f / 3.0, 0.0), 1.0)  # assume ~3 GHz is "high"

    # gps status
    gps_raw = str(row.get("GPS_Status", "")).strip().lower()
    gps_on = 1.0 if gps_raw in ["on", "1", "true", "active", "yes"] else 0.0

    # network type
    net = str(row.get("Network_Type", "wifi")).strip().lower()
    if "wifi" in net:
        net_mode = "wifi"
    elif "5g" in net:
        net_mode = "cell_good"
    elif "4g" in net or "lte" in net:
        net_mode = "cell_good"
    else:
        net_mode = "cell_weak"

    # background proxy: use "Activity" if present, else 0.5
    act = str(row.get("Activity", "")).strip().lower()
    r_bg = 0.2 if act in ["idle", "still", "stationary"] else 0.6

    # traffic proxy (if you model it)
    traffic_u = 0.5

    return Inputs(
        s=s,
        brightness=min(max(brightness, 0.0), 1.0),  # if your brightness already normalized
        ell=ell,
        net_mode=net_mode,
        traffic_u=traffic_u,
        gps_on=gps_on,
        r_bg=r_bg,
    )

def simulate_tte_hours(model, soc0, u, dt_sec=60.0, max_hours=200):
    soc = float(soc0)
    t_sec = 0.0
    max_steps = int(max_hours * 3600 / dt_sec)

    for _ in range(max_steps):
        # 1. compute current from model + inputs
        I = model.current_A(soc, u)

        # 2. advance SOC using the current
        soc = model.soc_next_from_current(soc, I, dt_sec)

        t_sec += dt_sec

        # shutdown conditions
        if soc <= 0:
            break
        if model.ocv.vocv(soc) - I * model.R_int_ohm() <= model.p["Vmin"]:
            break

    return t_sec / 3600.0


def plot_tte_panel_from_model(df: pd.DataFrame, model: "BatteryModel", out_path="tte_panel.png"):
    # use the real column names in your CSV
    soc_col = "SOC%"
    net_col = "Network_Type"

    # clean SOC and scale to [0,1]
    use = df[[soc_col, net_col, "Screen_Brightness", "CPU/GPU_Frequency_GHz", "GPS_Status", "Activity"]].copy()
    use[soc_col] = pd.to_numeric(use[soc_col], errors="coerce")
    use = use.dropna(subset=[soc_col])
    use["soc0"] = use[soc_col] / 100.0

    # sample to keep it fast (you can increase)
    use = use.sample(n=min(len(use), 3000), random_state=0)

    # compute model power + model TTE
    tte_list = []
    pwr_list = []
    net_list = []

    for _, row in use.iterrows():
        u = build_inputs_from_row(row)
        P = model.total_power_W(u) * 1000.0  # mW
        TTE = simulate_tte_hours(model, row["soc0"], u, dt_sec=60.0)
        tte_list.append(TTE)
        pwr_list.append(P)
        net_list.append(str(row[net_col]))

    plot_df = pd.DataFrame({
        "SOC_pct": use[soc_col].to_numpy(),
        "TTE_hr": np.array(tte_list),
        "Power_mW": np.array(pwr_list),
        "Network_Type": np.array(net_list),
    })

    # --- 2x2 plot ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    ax = axes[0, 0]
    ax.scatter(plot_df["SOC_pct"], plot_df["TTE_hr"], s=10, alpha=0.25)
    ax.set_title("Time-to-Empty vs SOC (model)")
    ax.set_xlabel("SOC (%)")
    ax.set_ylabel("Time-to-Empty (hours)")
    ax.grid(True, alpha=0.2)

    ax = axes[0, 1]
    ax.hist(plot_df["TTE_hr"], bins=40)
    ax.set_title("Time-to-Empty Distribution (model)")
    ax.set_xlabel("Time-to-Empty (hours)")
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.2)

    ax = axes[1, 0]
    ax.scatter(plot_df["Power_mW"], plot_df["TTE_hr"], s=10, alpha=0.25)
    ax.set_title("Time-to-Empty vs Power Consumption (model)")
    ax.set_xlabel("Power Consumption (mW)")
    ax.set_ylabel("Time-to-Empty (hours)")
    ax.grid(True, alpha=0.2)

    ax = axes[1, 1]
    # boxplot by network
    cats = ["WiFi", "4G", "5G"]
    # normalize labels
    def norm_net(x: str) -> str:
        z = x.lower()
        if "wifi" in z: return "WiFi"
        if "5g" in z: return "5G"
        if "4g" in z or "lte" in z: return "4G"
        return "Other"
    plot_df["NetNorm"] = plot_df["Network_Type"].map(norm_net)

    order = [c for c in cats if c in plot_df["NetNorm"].unique()] + [c for c in sorted(plot_df["NetNorm"].unique()) if c not in cats]
    data = [plot_df.loc[plot_df["NetNorm"] == c, "TTE_hr"].to_numpy() for c in order]
    ax.boxplot(data, tick_labels=order, showfliers=True)
    ax.set_title("Time-to-Empty by Network Type (model)")
    ax.set_xlabel("Network Type")
    ax.set_ylabel("Time-to-Empty (hours)")
    ax.grid(True, alpha=0.2)

    fig.savefig(out_path, dpi=200)
    print(f"Saved: {out_path}")

    return plot_df


import csv
from pathlib import Path

def save_tte_table(path, soc_grid, temps, tte_by_temp):
    """
    soc_grid: list/array of SOC values (e.g., [0.2,0.4,0.6,0.8,1.0])
    temps: list of temperatures (e.g., [25,10,0,-10])
    tte_by_temp: dict {T: list/array of TTE values aligned with soc_grid}
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header = ["SOC"] + [f"TTE_{T}C_hours" for T in temps]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, soc in enumerate(soc_grid):
            row = [soc] + [float(tte_by_temp[T][i]) for T in temps]
            w.writerow(row)

# Example usage (rename variables to match your script):
soc_grid = [0.2,0.4,0.6,0.8,1.0]
temps = [25,10,0,-10]

tte_by_temp = {
    25: [1.2, 2.7, 4.2, 5.9, 7.5],
    10: [1.1, 2.4, 3.8, 5.3, 6.8],
    0:  [1.0, 2.2, 3.5, 4.9, 6.3],
    -10:[0.8, 1.9, 3.0, 4.2, 5.4],
}
save_tte_table("out/tte_gaming.csv", soc_grid, temps, tte_by_temp)

# In your main() of figures.py, do:
# df = pd.read_csv("unlock_events-1.csv")
# model = BatteryModel(PARAMS)
# plot_tte_panel_from_model(df, model, out_path="tte_panel.png")



if __name__ == "__main__":
    main()
    df = pd.read_csv("unlock_events-1.csv")
    model = BatteryModel(PARAMS)
    plot_tte_panel_from_model(df, model, out_path="tte_panel.png")
