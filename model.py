# model.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import math


# -----------------------------
# Parameters (your table)
# -----------------------------
PARAMS = {
    # Battery / electrical
    "Q_new_Ah": 4.8,          # nominal capacity (Ah)
    "SOH": 1.0,               # 1.0 new, 0.8 aged
    "R_new_ohm": 0.10,        # internal resistance new (ohm)
    "alpha_R": 2.0,           # resistance growth factor
    "fQ_T": 1.0,              # capacity multiplier (1 room, <1 cold)
    "fR_T": 1.0,              # resistance multiplier (1 room, >1 cold)
    "Vmin": 3.0,              # shutdown threshold (V)

    # Power decomposition (Watts)
    "P_idle": 0.6,

    # Screen: P_screen = s*(a0 + a1*b^beta)
    "a0": 0.3,
    "a1": 1.4,
    "beta": 1.4,

    # CPU: P_cpu = c0 + c1*ell^gammac
    "c0": 0.3,
    "c1": 2.0,
    "gammac": 1.8,

    # Network: P_net = n[mode] + nu*u
    "n": {"wifi": 0.5, "cell_good": 1.2, "cell_weak": 2.2},
    "nu": 0.6,   # traffic scaling (set 0 if you don't model traffic)

    # GPS
    "g0": 0.8,

    # Background: P_bg = b0 + b1*r
    "b0": 0.2,
    "b1": 0.6,
}


def derived_battery_params(params: Dict) -> tuple[float, float]:
    """
    Returns (Q_eff_T, R_int_T)
      Q_eff_T: effective capacity in Ah including SOH + temperature multiplier fQ_T
      R_int_T: internal resistance in ohms including aging + temperature multiplier fR_T
    """
    Q_eff = params["SOH"] * params["Q_new_Ah"]
    R_int = params["R_new_ohm"] * (1.0 + params["alpha_R"] * (1.0 - params["SOH"]))
    Q_eff_T = Q_eff * params["fQ_T"]
    R_int_T = R_int * params["fR_T"]
    return float(Q_eff_T), float(R_int_T)


# -----------------------------
# Inputs (usage knobs)
# -----------------------------
@dataclass(frozen=True)
class Inputs:
    # screen
    s: int = 0                 # 0/1 screen on
    brightness: float = 0.0    # 0..1

    # cpu/app load
    ell: float = 0.1           # 0..1

    # network
    net_mode: str = "wifi"     # wifi/cell_good/cell_weak
    traffic_u: float = 0.0     # 0..1 (proxy)

    # gps
    gps_on: int = 0            # 0/1

    # background intensity
    r_bg: float = 0.2          # 0..1


# -----------------------------
# OCV model (simple but usable)
# -----------------------------
class OCVModel:
    """
    Simple monotone-ish SOC->OCV curve.
    You can replace this with a lookup table later.
    """
    def __init__(self, v_full: float = 4.2, v_empty: float = 3.0, shape: float = 1.6):
        self.v_full = float(v_full)
        self.v_empty = float(v_empty)
        self.shape = float(shape)

    def vocv(self, soc: float) -> float:
        s = min(max(float(soc), 0.0), 1.0)
        # concave curve: high slope near empty
        return self.v_empty + (self.v_full - self.v_empty) * (s ** (1.0 / self.shape))


# -----------------------------
# Battery model
# -----------------------------
class BatteryModel:
    def __init__(self, params: Dict, ocv: Optional[OCVModel] = None):
        self.p = params
        self.ocv = ocv if ocv is not None else OCVModel()

    def Q_eff_Ah(self) -> float:
        Q, _ = derived_battery_params(self.p)
        return Q

    def R_int_ohm(self) -> float:
        _, R = derived_battery_params(self.p)
        return R

    def power_components(self, u: Inputs) -> Dict[str, float]:
        p = self.p
        # robust net mode fallback
        net_base = p["n"].get(u.net_mode, p["n"].get("wifi", 0.0))

        return {
            "idle": float(p["P_idle"]),
            "screen": float(u.s) * (float(p["a0"]) + float(p["a1"]) * (float(u.brightness) ** float(p["beta"]))),
            "cpu": float(p["c0"]) + float(p["c1"]) * (float(u.ell) ** float(p["gammac"])),
            "net": float(net_base) + float(p["nu"]) * float(u.traffic_u),
            "gps": float(u.gps_on) * float(p["g0"]),
            "bg": float(p["b0"]) + float(p["b1"]) * float(u.r_bg),
        }

    def total_power_W(self, u: Inputs) -> float:
        return float(sum(self.power_components(u).values()))

    def current_A(self, soc: float, u: Inputs) -> float:
        """
        Solve from P = V*I and V = Vocv - I*R:
          P = (Vocv - I R) I = Vocv*I - R*I^2
          R I^2 - Vocv I + P = 0
        choose physically meaningful discharging solution.
        """
        P = self.total_power_W(u)
        Vocv = self.ocv.vocv(soc)
        R = self.R_int_ohm()

        # If R is tiny, use approx I ≈ P/V
        if R <= 1e-9:
            return float(P / max(Vocv, 1e-6))

        disc = Vocv * Vocv - 4.0 * R * P
        disc = max(disc, 0.0)
        I = (Vocv - math.sqrt(disc)) / (2.0 * R)
        return float(max(I, 0.0))

    def terminal_voltage_V(self, soc: float, u: Inputs) -> float:
        I = self.current_A(soc, u)
        Vocv = self.ocv.vocv(soc)
        R = self.R_int_ohm()
        return float(Vocv - I * R)
    
    def terminal_voltage(self, soc: float, u: Inputs) -> float:
        Vocv = self.ocv.vocv(soc)
        I = self.current_A(soc, u)
        return float(Vocv - I * self.R_int_ohm())


    def soc_next_from_current(self, soc: float, I: float, dt_sec: float) -> float:
        Q = self.Q_eff_Ah()
        return float(soc - (I / Q) * (dt_sec / 3600.0))

    def soc_next(self, soc: float, u: Inputs, dt_sec: float) -> float:
        I = self.current_A(soc, u)
        return self.soc_next_from_current(soc, I, dt_sec)

    def time_to_empty_hours(self, soc0: float, u: Inputs, dt_sec: float = 10.0) -> float:
        """
        Simulate forward until shutdown: V <= Vmin OR soc hits 0.
        Returns hours.
        """
        soc = float(min(max(soc0, 0.0), 1.0))
        t = 0.0
        Vmin = float(self.p["Vmin"])

        # Safety cap so we never loop forever if something odd happens
        max_steps = int(72 * 3600 / dt_sec)  # 72 hours cap

        for _ in range(max_steps):
            V = self.terminal_voltage_V(soc, u)
            if V <= Vmin or soc <= 0.0:
                break
            soc = self.soc_next(soc, u, dt_sec)
            t += dt_sec

        return float(t / 3600.0)
