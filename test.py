# test.py
# ------------------------------------------------------------
# Robust TTE + one-way sensitivity tornado that does NOT go blank
# ------------------------------------------------------------
#
# What this file does:
# 1) Builds Inputs safely (only passing fields that Inputs actually accepts)
# 2) Simulates TTE (hours) from soc0 until soc_min using your BatteryModel
# 3) Auto-discovers numeric PARAMS leaves and filters to those that actually
#    change TTE (so the tornado plot has visible bars)
# 4) Saves a non-blank tornado plot + prints baseline + top sensitivities
#
# Usage:
#   python test.py
#
# Outputs:
#   figures_out/tornado_tte_<scenario>.png
#   figures_out/soc_trace_<scenario>.png   (optional trace)
#
# If you still get “almost blank” (all deltas ~0), increase rel_step from 0.10 to 0.25
# or lower dt_sec to 10.0 to make the integration more sensitive.
#

import os
import copy
import inspect
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ---- import your model objects exactly as in your project ----
from model import BatteryModel, Inputs
from params import PARAMS


# ----------------------------
# Build Inputs robustly
# ----------------------------
def make_inputs_for_scenario(
    *,
    scenario: str,
    net_mode: str = "wifi",
    gps: bool = False,
    temp_C: float = 25.0,
) -> Inputs:
    """
    Build an Inputs object using ONLY parameters that Inputs actually accepts.
    Supports common alternative field names (activity/scenario, net_mode, gps, temp_C).
    """
    candidates = {
        # scenario / activity
        "activity": scenario,
        "Activity": scenario,
        "scenario": scenario,
        "Scenario": scenario,

        # network
        "net_mode": net_mode,
        "netMode": net_mode,
        "net": net_mode,
        "Network_Type": net_mode,
        "network_type": net_mode,

        # gps
        "gps": gps,
        "GPS": gps,
        "gps_on": gps,
        "GPS_Status": ("on" if gps else "off"),

        # temperature
        "temp_C": temp_C,
        "tempC": temp_C,
        "temperature_C": temp_C,
        "Ambient_Temp_C": temp_C,
    }

    sig = inspect.signature(Inputs)
    allowed = set(sig.parameters.keys())
    kwargs = {k: v for k, v in candidates.items() if k in allowed}

    # This will raise a clear error if Inputs requires fields you are not providing.
    return Inputs(**kwargs)


# ----------------------------
# TTE simulator
# ----------------------------
def simulate_tte_hours(
    model: BatteryModel,
    soc0: float,
    u: Inputs,
    dt_sec: float = 60.0,
    soc_min: float = 0.0,
    max_hours: float = 300.0,
) -> float:
    """
    Simulate time-to-empty in hours.

    Works with either:
      - model.soc_next(soc, u, dt_sec)
      - model.soc_next(soc, I, dt_sec) together with model.current_A(soc, u)
    """
    soc = float(np.clip(soc0, 0.0, 1.0))
    t_sec = 0.0
    max_t = max_hours * 3600.0

    while soc > soc_min and t_sec < max_t:
        try:
            soc_next = model.soc_next(soc, u, dt_sec)
        except TypeError:
            # fallback signature: soc_next(soc, I, dt)
            I = model.current_A(soc, u)
            soc_next = model.soc_next(soc, I, dt_sec)

        if not np.isfinite(soc_next):
            break

        # Guard: prevent accidental charging making TTE infinite
        if soc_next > soc:
            soc_next = soc

        # Guard: prevent tiny oscillations keeping loop alive
        if abs(soc_next - soc) < 1e-12:
            # If the model gets “stuck”, stop to avoid infinite loop
            break

        soc = float(soc_next)
        t_sec += dt_sec

    return t_sec / 3600.0


def simulate_soc_trace(
    model: BatteryModel,
    soc0: float,
    u: Inputs,
    dt_sec: float = 60.0,
    soc_min: float = 0.0,
    max_hours: float = 300.0,
):
    """Return arrays (t_hours, soc) to plot discharge trajectory."""
    soc = float(np.clip(soc0, 0.0, 1.0))
    t_sec = 0.0
    max_t = max_hours * 3600.0

    t_list = [0.0]
    soc_list = [soc]

    while soc > soc_min and t_sec < max_t:
        try:
            soc_next = model.soc_next(soc, u, dt_sec)
        except TypeError:
            I = model.current_A(soc, u)
            soc_next = model.soc_next(soc, I, dt_sec)

        if not np.isfinite(soc_next):
            break

        if soc_next > soc:
            soc_next = soc

        if abs(soc_next - soc) < 1e-12:
            break

        soc = float(soc_next)
        t_sec += dt_sec
        t_list.append(t_sec / 3600.0)
        soc_list.append(soc)

    return np.array(t_list), np.array(soc_list)


def plot_soc_trace(model, soc0, scenario, net_mode, gps, temp_C, dt_sec, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    u = make_inputs_for_scenario(scenario=scenario, net_mode=net_mode, gps=gps, temp_C=temp_C)
    t, soc = simulate_soc_trace(model, soc0, u, dt_sec=dt_sec)

    plt.figure(figsize=(8, 4))
    plt.plot(t, soc)
    plt.xlabel("Time (hours)")
    plt.ylabel("SOC")
    plt.title(f"SOC discharge: {scenario}, net={net_mode}, gps={gps}, T={temp_C}°C, soc0={soc0}")
    plt.grid(True, axis="both", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ----------------------------
# PARAMS path utilities
# ----------------------------
def _get_nested(d, path):
    cur = d
    for k in path:
        cur = cur[k]
    return cur


def _set_nested(d, path, value):
    cur = d
    for k in path[:-1]:
        cur = cur[k]
    cur[path[-1]] = value


def iter_numeric_leaf_paths(obj, prefix=()):
    """
    Yield tuples of keys pointing to numeric (int/float) leaves in nested dicts/lists.
    """
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_numeric_leaf_paths(v, prefix + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from iter_numeric_leaf_paths(v, prefix + (i,))
    else:
        if isinstance(obj, (int, float, np.number)) and np.isfinite(obj):
            yield prefix


def path_to_label(path):
    return ".".join(str(x) for x in path)


# ----------------------------
# Tornado plot (won't be blank)
# ----------------------------
def tornado_plot_deltas(
    results,
    *,
    title,
    xlabel="ΔTTE (hours) vs baseline",
    out_path,
):
    """
    results: list of (label, d_low, d_high) where d_low and d_high are deltas vs baseline
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    labels = [r[0] for r in results]
    d_low = np.array([r[1] for r in results], dtype=float)
    d_high = np.array([r[2] for r in results], dtype=float)

    # Sort by max impact
    impact = np.maximum(np.abs(d_low), np.abs(d_high))
    order = np.argsort(-impact)
    labels = [labels[i] for i in order]
    d_low = d_low[order]
    d_high = d_high[order]

    y = np.arange(len(labels))

    fig_h = max(3.0, 0.45 * len(labels) + 1.5)
    plt.figure(figsize=(10, fig_h))

    # Draw horizontal segments from low to high (classic tornado)
    for i in range(len(labels)):
        plt.hlines(y[i], d_low[i], d_high[i], linewidth=10)

    plt.axvline(0.0, linewidth=1.5)
    plt.yticks(y, labels)
    plt.gca().invert_yaxis()
    plt.xlabel(xlabel)
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.25)

    # Make sure x-limits are not microscopic (prevents "looks blank")
    max_abs = float(np.max(np.abs(np.concatenate([d_low, d_high])))) if len(labels) else 0.0
    if max_abs < 1e-6:
        # Force a reasonable view window even if deltas are tiny
        plt.xlim(-0.05, 0.05)
    else:
        pad = 0.15 * max_abs
        plt.xlim(-(max_abs + pad), (max_abs + pad))

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ----------------------------
# One-way sensitivity driver
# ----------------------------
def one_way_sensitivity_tornado(
    model: BatteryModel,
    *,
    soc0: float,
    scenario: str,
    net_mode: str,
    gps: bool,
    temp_C: float,
    dt_sec: float = 60.0,
    rel_step: float = 0.10,
    max_params_to_try: int = 80,
    keep_top: int = 20,
    delta_eps_hours: float = 1e-3,  # 0.001 h = 3.6 seconds
    out_path: str = "figures_out/tornado_tte.png",
    verbose: bool = True,
):
    """
    Auto-discovers numeric PARAMS leaves and keeps only those that meaningfully change TTE.
    This prevents an empty/blank tornado figure.
    """
    u0 = make_inputs_for_scenario(scenario=scenario, net_mode=net_mode, gps=gps, temp_C=temp_C)
    t0 = simulate_tte_hours(model, soc0, u0, dt_sec=dt_sec)

    # Figure out where params live
    base_params = copy.deepcopy(model.params if hasattr(model, "params") else model.p)

    # Discover numeric leaves
    all_paths = list(iter_numeric_leaf_paths(base_params))
    # Filter out zeros and very tiny magnitudes (relative step would do nothing)
    def ok_path(p):
        try:
            v = _get_nested(base_params, p)
            return np.isfinite(v) and abs(float(v)) > 0.0
        except Exception:
            return False

    paths = [p for p in all_paths if ok_path(p)]
    if verbose:
        print(f"[info] numeric leaves found: {len(all_paths)}, usable: {len(paths)}")

    # If too many, sample deterministically from the front
    paths = paths[:max_params_to_try]

    results = []
    tried = 0
    kept = 0

    for path in paths:
        tried += 1
        base_val = float(_get_nested(base_params, path))

        low_val = base_val * (1.0 - rel_step)
        high_val = base_val * (1.0 + rel_step)

        # LOW
        p_low = copy.deepcopy(base_params)
        _set_nested(p_low, path, low_val)
        m_low = copy.deepcopy(model)
        if hasattr(m_low, "params"):
            m_low.params = p_low
        else:
            m_low.p = p_low
        t_low = simulate_tte_hours(m_low, soc0, u0, dt_sec=dt_sec)

        # HIGH
        p_high = copy.deepcopy(base_params)
        _set_nested(p_high, path, high_val)
        m_high = copy.deepcopy(model)
        if hasattr(m_high, "params"):
            m_high.params = p_high
        else:
            m_high.p = p_high
        t_high = simulate_tte_hours(m_high, soc0, u0, dt_sec=dt_sec)

        d_low = t_low - t0
        d_high = t_high - t0

        # Keep only parameters that actually move the needle
        if max(abs(d_low), abs(d_high)) >= delta_eps_hours:
            label = path_to_label(path)
            results.append((label, min(d_low, d_high), max(d_low, d_high)))
            kept += 1

    # If still empty, relax threshold (otherwise plot will look blank)
    if len(results) == 0:
        if verbose:
            print("[warn] No parameters exceeded delta_eps_hours; relaxing filter for visibility.")
        # keep top impacts even if tiny
        raw = []
        for path in paths:
            base_val = float(_get_nested(base_params, path))
            low_val = base_val * (1.0 - rel_step)
            high_val = base_val * (1.0 + rel_step)

            p_low = copy.deepcopy(base_params)
            _set_nested(p_low, path, low_val)
            m_low = copy.deepcopy(model)
            if hasattr(m_low, "params"):
                m_low.params = p_low
            else:
                m_low.p = p_low
            t_low = simulate_tte_hours(m_low, soc0, u0, dt_sec=dt_sec)

            p_high = copy.deepcopy(base_params)
            _set_nested(p_high, path, high_val)
            m_high = copy.deepcopy(model)
            if hasattr(m_high, "params"):
                m_high.params = p_high
            else:
                m_high.p = p_high
            t_high = simulate_tte_hours(m_high, soc0, u0, dt_sec=dt_sec)

            d_low = t_low - t0
            d_high = t_high - t0
            raw.append((path_to_label(path), min(d_low, d_high), max(d_low, d_high)))

        # take top by impact magnitude
        raw.sort(key=lambda r: max(abs(r[1]), abs(r[2])), reverse=True)
        results = raw[:keep_top]
    else:
        results.sort(key=lambda r: max(abs(r[1]), abs(r[2])), reverse=True)
        results = results[:keep_top]

    title = (
        f"Sensitivity (ΔTTE hours): {scenario}, net={net_mode}, T={temp_C:.1f}°C, SOC0={soc0}\n"
        f"Baseline TTE = {t0:.3f} h, rel_step={rel_step:.2f}, dt={dt_sec:.0f}s, kept={len(results)}/{tried}"
    )

    tornado_plot_deltas(
        results,
        title=title,
        out_path=out_path,
    )

    return t0, results


# ----------------------------
# Main / example usage
# ----------------------------
def main():
    model = BatteryModel(PARAMS)

    # Pick the exact scenario string your model expects.
    # From your screenshot: "reading_screen_low"
    scenario = "reading_screen_low"

    # Settings
    soc0 = 1.0
    net_mode = "wifi"
    gps = False
    temp_C = 25.0

    # Integration + sensitivity knobs
    dt_sec = 60.0
    rel_step = 0.10

    Path("figures_out").mkdir(parents=True, exist_ok=True)

    # Optional: SOC trace figure (helps sanity-check TTE)
    plot_soc_trace(
        model,
        soc0=soc0,
        scenario=scenario,
        net_mode=net_mode,
        gps=gps,
        temp_C=temp_C,
        dt_sec=dt_sec,
        out_path=f"figures_out/soc_trace_{scenario}.png",
    )

    # Tornado sensitivity figure (this is what was blank for you)
    out_path = f"figures_out/tornado_tte_{scenario}.png"
    t0, results = one_way_sensitivity_tornado(
        model,
        soc0=soc0,
        scenario=scenario,
        net_mode=net_mode,
        gps=gps,
        temp_C=temp_C,
        dt_sec=dt_sec,
        rel_step=rel_step,
        max_params_to_try=120,   # try more leaves if PARAMS is big
        keep_top=20,
        delta_eps_hours=1e-3,    # keep params that change TTE by >= 3.6 seconds
        out_path=out_path,
        verbose=True,
    )

    print(f"\nBaseline TTE (hours): {t0:.6f}")
    print("Top sensitivities (label, d_low, d_high):")
    for r in results:
        print(r)

    print(f"\nSaved: {out_path}")
    print(f"Saved: figures_out/soc_trace_{scenario}.png")


if __name__ == "__main__":
    main()
