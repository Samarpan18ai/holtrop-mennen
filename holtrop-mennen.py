# holtrop_mennen_gui.py
# Single-file CustomTkinter GUI for Holtrop–Mennen calculator + R vs V plot
# Requirements: python3.10+, customtkinter, matplotlib, pandas, numpy
# Install: pip install customtkinter matplotlib pandas numpy

import math
import csv
import io
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# -------------------------
# Helper math & HM routines
# -------------------------
def clamp(x, a, b):
    return max(a, min(b, x))

def safe_div(a, b, default=0.0):
    try:
        return a / b
    except Exception:
        return default

def holtrop_mennen_total_resistance(inputs, V_ms):
    """
    Compute Holtrop–Mennen total resistance for a single speed V_ms (m/s).
    `inputs` is a dict containing all necessary parameters (in SI units where appropriate).
    Returns: dict with components and totals (values in N).
    """
    # Unpack with defaults
    L = float(inputs.get("L", 0.0))
    Lpp = float(inputs.get("Lpp", L))
    B = float(inputs.get("B", 0.0))
    TF = float(inputs.get("TF", 0.0))
    TA = float(inputs.get("TA", TF))
    disp = float(inputs.get("disp", 0.0))
    LCB_percent = float(inputs.get("LCB", 0.0))  # percent aft of 0.5L; positive forward in our convention
    ABT = float(inputs.get("ABT", 0.0))
    hB = float(inputs.get("hB", 0.0))
    C_M = float(inputs.get("C_M", 0.96))
    C_WP = float(inputs.get("C_WP", 0.75))
    A_T = float(inputs.get("A_T", 0.0))
    S_APP = float(inputs.get("S_APP", 0.0))
    C_stern = float(inputs.get("C_stern", 0.0))  # numeric mapping: V:-10, normal:0, U:+10
    D = float(inputs.get("D", 1.0))
    Z = int(inputs.get("Z", 4))
    rho = float(inputs.get("rho", 1025.0))
    nu = float(inputs.get("nu", 1.19e-6))
    g = float(inputs.get("g", 9.81))
    ks = float(inputs.get("ks", 150e-6))
    kp = float(inputs.get("kp", 3e-5))
    eta_S = float(inputs.get("eta_S", 0.99))
    n_screws = int(inputs.get("n_screws", 1))
    AE_AO = float(inputs.get("AE_AO", 0.7))
    rpm = float(inputs.get("rpm", 120.0))
    rps = rpm / 60.0

    # Derived geometry
    T = (TF + TA) / 2.0
    CB = safe_div(disp, (L * B * T), 0.0)
    AM = C_M * B * T
    CP = safe_div(disp, (AM * L), 0.0) if (AM * L) != 0 else 0.0
    LCB = LCB_percent / 100.0
    LR = L * (1 - CP + 0.06 * CP * LCB / (4 * CP - 1)) if abs(4*CP - 1) > 1e-9 else L * (1 - CP)

    # c12
    TL = safe_div(T, L, 0.0)
    if TL > 0.05:
        c12 = TL ** 0.2228446
    elif 0.02 < TL <= 0.05:
        c12 = 48.20 * ((TL - 0.02) ** 2.078) + 0.479948
    else:
        c12 = 0.479948
    c13 = 1 + 0.003 * C_stern

    # form factor 1+k1 (bracketed version)
    # guard for LR > 0 and CP sensible
    try:
        one_plus_k1 = c13 * (0.93 + c12 * (B / LR) ** 0.92497 * (0.95 - CP) ** -0.521448 * (1 - CP + 0.0225 * LCB) ** 0.6906)
    except Exception:
        one_plus_k1 = 1.0
    k1 = one_plus_k1 - 1.0

    # Wetted surface S (empirical)
    S = L * (2 * T + B) * math.sqrt(C_M) * (0.453 + 0.4425 * CB - 0.2862 * C_M - 0.003467 * (B / T if T!=0 else 0) + 0.3696 * C_WP)
    if CB != 0:
        S += 2.38 * ABT / CB

    # Reynolds and frictional resistance (ITTC-1957)
    Re = safe_div(V_ms * L, nu, 0.0)
    Cf = 0.075 / ((math.log10(Re) - 2) ** 2) if Re > 0 else 0.0
    Rf = 0.5 * rho * V_ms ** 2 * S * Cf

    # Appendage resistance (use default 1+k2 = 1.5 if no per-appendage breakdown)
    one_plus_k2 = 1.5
    RAPP = 0.5 * rho * V_ms ** 2 * S_APP * one_plus_k2 * Cf

    # Wave-making resistance (Holtrop–Mennen regression, robust guards)
    BL = safe_div(B, L, 0.0)
    if BL < 0.11:
        c7 = 0.229577 * (BL ** 0.33333)
    elif BL < 0.25:
        c7 = BL
    else:
        c7 = 0.5 - 0.0625 * (L / B if B!=0 else 0)
    # entrance angle estimate iE
    iE = 1 + 89 * math.exp(- (L / B) ** 0.80856 * (1 - C_WP) ** 0.30484 * abs(1 - CP - 0.0225 * LCB) ** 0.6367 * (LR / B) ** 0.34574 * ((100 * disp) / (L ** 3) if L!=0 else 1) ** 0.16302) if B != 0 else 10.0
    c1 = 2223105 * (c7 ** 3.78613) * ((T / B) ** 1.07961 if B!=0 else 0.0) * (abs(90 - iE) ** -1.37565 if abs(90-iE) > 1e-9 else 1e-9)
    den = B * T * (0.31 * math.sqrt(ABT) + TF - hB) if (0.31 * math.sqrt(ABT) + TF - hB) != 0 else 1.0
    c3 = 0.56 * (ABT ** 1.5) / den if ABT > 0 else 0.0
    c2 = math.exp(-1.89 * math.sqrt(c3)) if c3 > 0 else 1.0
    c5 = max(0.0, 1 - 0.8 * A_T / (B * T * C_M)) if (B * T * C_M) != 0 else 1.0

    # c15, c16, m1, m2 etc.
    ratio = safe_div(L ** 3, disp, 0.0)
    if ratio < 512:
        c15 = -1.69385
    elif ratio > 1727:
        c15 = 0.0
    else:
        c15 = -1.69385 + ((L / (disp ** (1/3))) - 8.0) / 2.36
    if CP < 0.80:
        c16 = 8.07981 * CP - 13.8673 * CP ** 2 + 6.984388 * CP ** 3
    else:
        c16 = 1.73014 - 0.7067 * CP
    m1 = 0.0140407 * (L / T if T!=0 else 0) - 1.75254 * (disp ** (1 / 3) / L if L!=0 else 0) - 4.79323 * (B / L if L!=0 else 0) - c16
    Fn = safe_div(V_ms, math.sqrt(g * L), 0.0)
    m2 = c15 * (CP ** 2) * math.exp(-0.1 / (Fn ** 2)) if Fn > 0 else 0.0
    lam = 1.446 * CP - 0.03 * (L / B if B!=0 else 0) if (L / B if B!=0 else 0) < 12 else 1.446 * CP - 0.36
    d = -0.9
    try:
        c17 = 6919.3 * (C_M ** -1.3346) * ((disp / (L ** 3)) ** 2.00977) * ((L / B - 2) ** 1.40692)
    except Exception:
        c17 = 1.0e5

    # exponent arguments clamped
    exp_arg_low = clamp(m1 * Fn ** d + m2 * math.cos(lam * Fn ** -2 if Fn!=0 else 0), -50, 50)
    exp_arg_high = clamp((-7.2035 * (B / L if L!=0 else 0) ** 0.326869 * (T / B if B!=0 else 0) ** 0.605375 if L!=0 and B!=0 else 0) * Fn ** d + c15 * 0.4 * math.exp(-0.034 * Fn ** -3.29 if Fn!=0 else 0) * math.cos(lam * Fn ** -2 if Fn!=0 else 0), -50, 50)

    if Fn > 0.55:
        Rw = c17 * c2 * c5 * disp * rho * g * math.exp(exp_arg_high)
    elif Fn < 0.4:
        Rw = c1 * c2 * c5 * disp * rho * g * math.exp(exp_arg_low)
    else:
        R0 = c17 * c2 * c5 * disp * rho * g * math.exp(exp_arg_high)
        R1 = c1 * c2 * c5 * disp * rho * g * math.exp(exp_arg_low)
        Rw = R1 + (10 * Fn - 4) * (R0 - R1) / 1.5

    # Bulb resistance RB (guarded)
    PB = safe_div(0.56 * math.sqrt(ABT if ABT>0 else 0.0), (TF - 1.5 * hB if (TF - 1.5*hB)!=0 else 1.0))
    den_fni = (TF - hB - 0.25 * math.sqrt(ABT) if ABT>0 else 1.0)
    Fni = safe_div(V_ms, math.sqrt(g * den_fni) + 0.15 * V_ms ** 2) if den_fni > 0 else 0.0
    RB = 0.0
    if Fni > 0 and ABT > 0:
        RB = 0.11 * math.exp(-3 * (PB ** 2)) * (Fni ** 3) * (ABT ** 1.5) * rho * g / (1 + Fni ** 2)

    # Transom resistance RTR
    FnT = safe_div(V_ms, math.sqrt((2 * g * A_T) / (B + B * C_WP) if (B + B*C_WP)!=0 else 1.0), 0.0) if A_T>0 else 0.0
    c6 = 0.2 * (1 - 0.2 * FnT) if FnT < 5 else 0.0
    RTR = 0.5 * rho * (V_ms ** 2) * A_T * c6 if c6 > 0 else 0.0

    # Correlation allowance CA and RA
    c4 = TF / L if TF / L <= 0.04 else 0.04
    if ks > 150e-6:
        CA = (0.105 * (ks ** (1 / 3)) - 0.005579) / (L ** (1 / 3) if L>0 else 1.0)
    else:
        CA = 0.006 * (L + 100) ** (-0.16) - 0.00205 + 0.003 * math.sqrt(L / 7.5) * (CB ** 4 if CB!=0 else 0) * c2 * (0.04 - c4)
    RA = 0.5 * rho * V_ms ** 2 * S * CA

    # Total calm-water resistance
    R_total = Rf * one_plus_k1 + RAPP + Rw + RB + RTR + RA

    # Propulsion factors (simple regressions)
    # Use typical Holtrop regressions done earlier
    CP1 = 1.45 * CP - 0.315 - 0.0225 * LCB
    CV = one_plus_k1 * Cf + CA

    # c8,c9,c11 for wake regression
    c8 = B * S / (L * D * TA) if (L*D*TA)!=0 else 0.0
    c9 = c8 if c8 < 28 else 32 - 16 / (c8 - 24) if (c8 - 24)!=0 else c8
    c11 = TA / D if TA / D < 2 else 0.0833333 * (TA / D) ** 3 + 1.33333

    w = c9 * CV * (L / TA if TA!=0 else 0) * (0.0661875 + 1.21756 * c11 * (CV / (1 - CP1) if (1-CP1)!=0 else CV)) \
        + 0.24558 * math.sqrt(B / (L * (1 - CP1) if (1-CP1)!=0 else L)) * (0.09726 / (0.95 - CP) + 0.11434 / (0.95 - CB if (0.95 - CB)!=0 else 0.0001)) \
        + 0.75 * C_stern * CV + 0.002 * C_stern
    w = clamp(w, 0.0, 0.6)

    c10 = B / L if (L / B if B!=0 else 0) > 5.2 else 0.25 - 0.003328402 / (B / L - 0.134615385) if (B / L - 0.134615385)!=0 else B / L
    t = 0.001979 * L / (B - B * CP1 if (B - B * CP1)!=0 else 1.0) + 1.0585 * c10 - 0.00524 - 0.1418 * D ** 2 / (B * T if (B*T)!=0 else 1.0) + 0.0015 * C_stern
    t = clamp(t, 0.0, 0.6)

    etaR = clamp(0.9922 - 0.05908 * AE_AO + 0.07424 * (CP - 0.0225 * LCB), 0.5, 1.0)
    # Approximate open-water efficiency proxy (if no B-series provided)
    # Reasonable proxy: use advance coefficient based estimate
    Va = V_ms * (1 - w)
    J = safe_div(Va, rps * D, 0.0)
    # proxy KT/KQ
    KT = 0.28
    KQ = 0.0185
    eta0 = clamp(safe_div(J * KT, 2 * math.pi * KQ, 0.6), 0.25, 0.9)
    etaH = safe_div((1 - t), (1 - w), 1.0)
    etaD = eta0 * etaH * etaR

    # Powers
    P_E = R_total * V_ms  # W
    P_D = safe_div(P_E, etaD, P_E)
    P_S = safe_div(P_D, eta_S, P_D)

    # Return dictionary (forces in N, powers in W)
    return {
        "C_B": CB, "C_P": CP, "C_M": C_M,
        "S": S, "Re": Re, "C_f": Cf,
        "R_f": Rf, "R_APP": RAPP, "R_w": Rw, "R_B": RB, "R_TR": RTR, "R_A": RA,
        "R_total": R_total,
        "w": w, "t": t, "eta0": eta0, "etaR": etaR, "etaH": etaH, "etaD": etaD,
        "P_E": P_E, "P_D": P_D, "P_S": P_S, "J": J, "KT": KT, "KQ": KQ
    }

# -------------------------
# GUI
# -------------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class HMApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Holtrop–Mennen Ship Resistance Calculator")
        self.geometry("1100x750")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # Layout: left inputs, right outputs+plot
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Left frame: inputs
        left = ctk.CTkFrame(self, corner_radius=8)
        left.grid(row=0, column=0, padx=12, pady=12, sticky="ns")
        left.grid_rowconfigure(12, weight=1)

        # Input fields (arranged)
        self.inputs = {}
        def add_input(label, varname, default=""):
            row = len(self.inputs)
            lbl = ctk.CTkLabel(left, text=label, anchor="w")
            lbl.grid(row=row, column=0, sticky="w", padx=6, pady=4)
            ent = ctk.CTkEntry(left, width=160)
            ent.grid(row=row, column=1, sticky="w", padx=6, pady=4)
            ent.insert(0, str(default))
            self.inputs[varname] = ent

        # Basic geometry (use sample PDF defaults as placeholders)
        add_input("Length on WL L (m)", "L", "205.00")
        add_input("Length between pp Lpp (m)", "Lpp", "200.00")
        add_input("Breadth B (m)", "B", "32.00")
        add_input("Draught forward TF (m)", "TF", "10.00")
        add_input("Draught aft TA (m)", "TA", "10.00")
        add_input("Displacement ∇ (m3)", "disp", "37500")
        add_input("LCB (% aft of 0.5L, +forward)", "LCB", "2.02")

        # hull shape categories mapped to numeric C_stern
        lbl = ctk.CTkLabel(left, text="Stern shape", anchor="w")
        lbl.grid(row=8, column=0, sticky="w", padx=6, pady=4)
        self.stern_choice = ctk.CTkComboBox(left, values=["V-shaped","Normal","U-shaped"], width=160)
        self.stern_choice.grid(row=8, column=1, sticky="w", padx=6, pady=4)
        self.stern_choice.set("Normal")

        add_input("Transverse bulb area A_BT (m2)", "ABT", "20.0")
        add_input("Bulb center above keel hB (m)", "hB", "4.0")
        add_input("Midship coeff C_M", "C_M", "0.98")
        add_input("Waterplane coeff C_WP", "C_WP", "0.75")
        add_input("Transom area A_T (m2)", "A_T", "16.0")
        add_input("Wetted app area S_app (m2)", "S_APP", "50.0")
        add_input("Stern index (auto if blank)", "C_stern", "")  # user may override numeric if desired

        add_input("Prop diameter D (m)", "D", "8.00")
        add_input("Num blades Z", "Z", "4")
        add_input("Clearance (shaft depth) h (m)", "h", "0.20")
        add_input("Speed V (kn) [for single-point calc]", "V_single", "25.0")
        add_input("RPM (for prop)", "rpm", "120.0")
        add_input("AE/AO (leave blank to use default)", "AE_AO", "0.7")

        # Buttons
        btn_calc = ctk.CTkButton(left, text="Calculate", command=self.on_calculate, width=150)
        btn_calc.grid(row=20, column=0, columnspan=2, pady=(12,6))

        btn_saveplot = ctk.CTkButton(left, text="Save Plot", command=self.on_save_plot, width=150)
        btn_saveplot.grid(row=21, column=0, columnspan=2, pady=(6,12))

        btn_export = ctk.CTkButton(left, text="Export CSV", command=self.on_export_csv, width=150)
        btn_export.grid(row=22, column=0, columnspan=2, pady=(6,12))

        # Right frame: outputs + plot
        right = ctk.CTkFrame(self, corner_radius=8)
        right.grid(row=0, column=1, padx=12, pady=12, sticky="nsew")
        right.grid_rowconfigure(1, weight=1)
        right.grid_columnconfigure(0, weight=1)

        # Output table (Treeview)
        cols = ("Parameter", "Value")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=12)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, anchor="center")
        self.tree.grid(row=0, column=0, sticky="nwe", padx=6, pady=6)

        # Matplotlib figure for R vs V
        self.fig = Figure(figsize=(6, 3.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Speed (knots)")
        self.ax.set_ylabel("Total Resistance (kN)")
        self.ax.grid(True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=6, pady=6)

        # storage for last results (for export/save)
        self.last_results_table = None
        self.last_r_vs_v = None

    def collect_inputs(self):
        data = {}
        for k, widget in self.inputs.items():
            val = widget.get().strip()
            if val == "":
                data[k] = ""
            else:
                data[k] = val
        # stern numeric override or mapped from combobox
        stern_txt = self.stern_choice.get()
        if data.get("C_stern", "") == "":
            if stern_txt == "V-shaped":
                data["C_stern"] = -10
            elif stern_txt == "U-shaped":
                data["C_stern"] = 10
            else:
                data["C_stern"] = 0
        return data

    def on_calculate(self):
        # collect inputs and compute single-point + R-vs-V
        inputs = self.collect_inputs()
        try:
            V_single_kn = float(inputs.get("V_single", 25.0))
        except:
            V_single_kn = 25.0
        inputs["V_single"] = V_single_kn
        # convert inputs to SI where needed when calling routine (routine expects SI inside)
        # We'll pass numeric strings; holtrop routine will parse

        # single-point compute
        V_ms = V_single_kn * 0.514444
        out = holtrop_mennen_total_resistance(inputs, V_ms)

        # prepare and display the clean outputs table (only computed results)
        self.tree.delete(*self.tree.get_children())
        display_order = [
            ("C_B", "C_B"), ("C_P", "C_P"), ("C_M", "C_M"),
            ("R_f (kN)", "R_f"), ("R_APP (kN)", "R_APP"), ("R_W (kN)", "R_w"),
            ("R_B (kN)", "R_B"), ("R_TR (kN)", "R_TR"), ("R_A (kN)", "R_A"),
            ("R_total (kN)", "R_total"),
            ("w (wake fraction)", "w"), ("t (thrust deduction)", "t"),
            ("eta0 (open-water)", "eta0"), ("etaR", "etaR"), ("etaH", "etaH"), ("etaD (propulsive)", "etaD"),
            ("P_E (kW)", "P_E"), ("P_D (kW)", "P_D"), ("P_S (kW)", "P_S")
        ]
        rows_for_export = []
        for label, key in display_order:
            val = out.get(key, 0.0)
            if key.startswith("R_") or key in ("R_total", "R_f", "R_APP", "R_w", "R_B", "R_TR", "R_A"):
                # convert N -> kN display
                val_display = round(val / 1000.0, 4)
            elif key in ("P_E","P_D","P_S"):
                val_display = round(val / 1000.0, 4)
            else:
                # others small
                val_display = round(val, 6) if isinstance(val, float) else val
            self.tree.insert("", "end", values=(label, val_display))
            rows_for_export.append((label, val_display))

        # store for export
        self.last_results_table = rows_for_export

        # R vs V plot: compute for 5..30 knots step 1
        speeds = np.arange(5, 31, 1)
        resistances = []
        for V_kn in speeds:
            res = holtrop_mennen_total_resistance(inputs, V_kn * 0.514444)
            resistances.append(res["R_total"] / 1000.0)  # kN

        self.last_r_vs_v = (speeds, resistances)

        # redraw plot
        self.ax.clear()
        self.ax.plot(speeds, resistances, marker=None, linewidth=2, label="R_total")
        # mark the user single-point on curve
        try:
            idx = int(round(V_single_kn - 5))
            if 0 <= idx < len(resistances):
                self.ax.plot([V_single_kn], [resistances[idx]], marker='o', color='red', label=f"Point @ {V_single_kn} kn")
        except:
            pass
        self.ax.set_xlabel("Speed (knots)")
        self.ax.set_ylabel("Total Resistance (kN)")
        self.ax.set_title("Total Resistance vs Speed (Holtrop–Mennen)")
        self.ax.grid(True)
        self.ax.legend()
        self.canvas.draw()

    def on_save_plot(self):
        if self.last_r_vs_v is None:
            messagebox.showinfo("No plot", "Please calculate results first.")
            return
        file = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files","*.png")])
        if not file:
            return
        # redraw and save a fresh figure
        fig = Figure(figsize=(8,4), dpi=150)
        ax = fig.add_subplot(111)
        speeds, resistances = self.last_r_vs_v
        ax.plot(speeds, resistances, linewidth=2)
        ax.set_xlabel("Speed (knots)")
        ax.set_ylabel("Total Resistance (kN)")
        ax.grid(True)
        fig.savefig(file)
        messagebox.showinfo("Saved", f"Plot saved to {file}")

    def on_export_csv(self):
        if self.last_results_table is None or self.last_r_vs_v is None:
            messagebox.showinfo("No data", "Please calculate results before exporting.")
            return
        file = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files","*.csv")])
        if not file:
            return
        # write table + r vs v in CSV
        speeds, resistances = self.last_r_vs_v
        with open(file, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter","Value"])
            for row in self.last_results_table:
                writer.writerow(row)
            writer.writerow([])
            writer.writerow(["Speed (knots)","Total Resistance (kN)"])
            for s, r in zip(speeds, resistances):
                writer.writerow([s, r])
        messagebox.showinfo("Saved", f"CSV saved to {file}")

    def on_close(self):
        self.destroy()

if __name__ == "__main__":
    app = HMApp()
    app.mainloop()
