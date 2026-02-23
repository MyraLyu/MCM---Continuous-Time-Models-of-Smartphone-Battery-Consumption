# fit_test.py
import pandas as pd
import numpy as np
from model import BatteryModel, Inputs
from params import PARAMS

df = pd.read_csv("unlock_events-1.csv")

# build SOC transitions
df["soc"] = df["SOC%"] / 100
df["t"] = pd.to_datetime(df["local.time"])
df = df.sort_values(["pid", "t"])

df["soc_next"] = df.groupby("pid")["soc"].shift(-1)
df["dt"] = (df.groupby("pid")["t"].shift(-1) - df["t"]).dt.total_seconds()
df = df.dropna(subset=["soc_next", "dt"])

def map_inputs(row):
    return Inputs(
        s=1 if row["event"] == "Unlocked" else 0,
        brightness=row["Screen_Brightness"],
        ell=min(row["CPU/GPU_Frequency_GHz"] / 2.5, 1.0),
        net_mode="wifi" if "Wi" in row["Network_Type"] else "cell_good",
        traffic_u=0.0,
        gps_on=1 if row["GPS_Status"] == "On" else 0,
        r_bg=0.5
    )

def map_network_type(x: str) -> str:
    if pd.isna(x):
        return "wifi"
    s = str(x).strip().lower()

    # common variants
    if "wi" in s:
        return "wifi"
    if "5g" in s:
        return "cell_good"
    if "4g" in s or "lte" in s:
        return "cell_good"
    if "3g" in s or "edge" in s or "2g" in s:
        return "cell_weak"

    # fallback
    return "wifi"


def power_components(self, u: Inputs):
    """
    Returns subsystem power contributions (Watts).
    Robust to:
      - unknown network modes
      - NaN / None values
      - out-of-range inputs
    """
    p = self.p

    # --- sanitize numeric inputs ---
    s = float(getattr(u, "s", 0.0) or 0.0)                    # screen on/off
    brightness = float(getattr(u, "brightness", 0.0) or 0.0)  # [0,1]
    ell = float(getattr(u, "ell", 0.0) or 0.0)                # [0,1]
    traffic_u = float(getattr(u, "traffic_u", 0.0) or 0.0)    # >=0
    gps_on = float(getattr(u, "gps_on", 0.0) or 0.0)          # 0/1
    r_bg = float(getattr(u, "r_bg", 0.0) or 0.0)              # [0,1]

    # clamp to safe ranges
    brightness = min(max(brightness, 0.0), 1.0)
    ell = min(max(ell, 0.0), 1.0)
    r_bg = min(max(r_bg, 0.0), 1.0)
    traffic_u = max(traffic_u, 0.0)

    # --- network mode handling ---
    net_mode = getattr(u, "net_mode", "wifi") or "wifi"
    net_mode = str(net_mode).strip().lower()

    # fallback if mode not present
    n_table = p.get("n", {})
    if net_mode not in n_table:
        # default fallback: choose wifi if unknown
        net_base = n_table.get("wifi", 0.0)
    else:
        net_base = n_table[net_mode]

    return {
        "idle": float(p["P_idle"]),
        "screen": s * (float(p["a0"]) + float(p["a1"]) * (brightness ** float(p["beta"]))),
        "cpu": float(p["c0"]) + float(p["c1"]) * (ell ** float(p["gammac"])),
        "net": float(net_base) + float(p["nu"]) * traffic_u,
        "gps": gps_on * float(p["g0"]),
        "bg": float(p["b0"]) + float(p["b1"]) * r_bg,
    }


model = BatteryModel(PARAMS)

pred = []
obs = []

for _, r in df.iterrows():
    u = map_inputs(r)
    I = model.current_A(r["soc"], u)
    soc_p = model.soc_next(r["soc"], I, r["dt"])
    pred.append(soc_p)
    obs.append(r["soc_next"])

rmse = np.sqrt(np.mean((np.array(pred) - np.array(obs))**2))
print("SOC RMSE:", rmse * 100, "percentage points")