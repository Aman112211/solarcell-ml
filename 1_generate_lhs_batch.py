"""
SCRIPT 1 — LHS Batch Generator for SCAPS 1-D
=============================================
Physically calibrated ranges from ML2-VENKY.def

Cell structure (back to front, as SCAPS reads):
  L1: PEDOT-HTL       (HTL - p-type)
  L2: N-CS2AgBiBr6    (n-type perovskite)
  L3: P-CsPb(I0.6Br0.4)3  (p-type perovskite absorber)
  L4: WO3             (ETL)
  L5: FTO             (TCO front contact)

USAGE:  python 1_generate_lhs_batch.py
OUTPUT: lhs_batch_5layers.sbf  +  lhs_samples.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import qmc
from datetime import datetime

N_SAMPLES = 3500

# ─────────────────────────────────────────────────────────────────────
# LAYER DEFINITIONS
# Each param: (scaps_label2, min, max, log_scale)
#
# Ranges are set as physically realistic variations around .def defaults.
# Key convergence rules enforced in comments:
#   - chi (electron affinity) must be consistent across layers
#   - Eg must stay > 0.5 eV
#   - thickness: not too thin (numerical issues) or too thick (slow)
#   - mu: log scale, stay within measured material ranges
#   - eps: small variation around known material values
# ─────────────────────────────────────────────────────────────────────

LAYERS = [
    {
        "name": "layer 1",   # PEDOT-HTL  (default: d=400nm, Eg=1.35, chi=3.6, eps=10, mu_n=1e-5 m²/Vs = 0.1 cm²/Vs)
        "params": [
            # label2                           min     max    log
            ("thickness",                      0.05,   0.60,  False),  # µm, default=0.4
            ("bandgap",                        1.20,   1.80,  False),  # eV, default=1.35
            ("electron affinity",              3.40,   3.80,  False),  # eV, default=3.6
            ("mu n",                           0.001,  1.0,   True ),  # cm²/Vs, default=0.1 (log scale)
            ("dielectric permittivity (relative)", 8.0, 12.0, False), # default=10
        ]
    },
    {
        "name": "layer 2",   # N-CS2AgBiBr6  (default: d=550nm, Eg=2.1, chi=3.8, eps=10.5, mu_n=10 cm²/Vs)
        "params": [
            ("thickness",                      0.20,   1.00,  False),  # µm, default=0.55
            ("bandgap",                        1.80,   2.40,  False),  # eV, default=2.1
            ("electron affinity",              3.60,   4.00,  False),  # eV, default=3.8
            ("mu n",                           1.0,    50.0,  True ),  # cm²/Vs, default=10 (log scale)
            ("dielectric permittivity (relative)", 8.0, 13.0, False), # default=10.5
        ]
    },
    {
        "name": "layer 3",   # P-CsPb(I0.6Br0.4)3 absorber (default: d=500nm, Eg=1.9, chi=3.8, eps=13, mu_n=40 cm²/Vs)
        "params": [
            ("thickness",                      0.20,   1.20,  False),  # µm, default=0.5
            ("bandgap",                        1.60,   2.10,  False),  # eV, default=1.9
            ("electron affinity",              3.60,   4.00,  False),  # eV, default=3.8
            ("mu n",                           5.0,    100.0, True ),  # cm²/Vs, default=40 (log scale)
            ("dielectric permittivity (relative)", 10.0, 16.0, False),# default=13
        ]
    },
    {
        "name": "layer 4",   # WO3 ETL (default: d=440nm, Eg=3.1, chi=3.6, eps=10, mu_n=100 cm²/Vs)
        "params": [
            ("thickness",                      0.05,   0.60,  False),  # µm, default=0.44
            ("bandgap",                        2.60,   3.40,  False),  # eV, default=3.1
            ("electron affinity",              3.40,   3.80,  False),  # eV, default=3.6
            ("mu n",                           10.0,   200.0, True ),  # cm²/Vs, default=100 (log scale)
            ("dielectric permittivity (relative)", 7.0, 13.0, False), # default=10
        ]
    },
    {
        "name": "layer 5",   # FTO (default: d=400nm, Eg=3.9, chi=4.0, eps=9, mu_n=20 cm²/Vs)
        "params": [
            ("thickness",                      0.20,   0.60,  False),  # µm, default=0.4 (TCO, less variation)
            ("bandgap",                        3.50,   4.20,  False),  # eV, default=3.9
            ("electron affinity",              3.80,   4.20,  False),  # eV, default=4.0
            ("mu n",                           5.0,    50.0,  True ),  # cm²/Vs, default=20 (log scale)
            ("dielectric permittivity (relative)", 7.0, 11.0, False), # default=9
        ]
    },
]

# ─────────────────────────────────────────────
# GENERATE LHS SAMPLES
# ─────────────────────────────────────────────
n_params = sum(len(L["params"]) for L in LAYERS)
print(f"Generating {N_SAMPLES} LHS samples across {n_params} parameters...")
print(f"Layers: {[L['name'] for L in LAYERS]}\n")

sampler = qmc.LatinHypercube(d=n_params, seed=42)
unit_samples = sampler.random(n=N_SAMPLES)

scaled = np.zeros_like(unit_samples)
col_names = []
col_idx = 0

for layer in LAYERS:
    for (pname, pmin, pmax, log_scale) in layer["params"]:
        col = unit_samples[:, col_idx]
        if log_scale:
            scaled[:, col_idx] = 10 ** (np.log10(pmin) + col * (np.log10(pmax) - np.log10(pmin)))
        else:
            scaled[:, col_idx] = pmin + col * (pmax - pmin)
        col_names.append(f"{layer['name']}__{pname}")
        col_idx += 1

df = pd.DataFrame(scaled, columns=col_names)
df.to_csv("lhs_samples.csv", index_label="run_id")
print(f"✓ lhs_samples.csv saved ({N_SAMPLES} rows x {n_params} columns)")

# Print range summary
print("\nParameter ranges used:")
print(f"{'Layer':<10} {'Parameter':<38} {'Min':>10} {'Max':>10} {'Scale'}")
print("-" * 78)
col_idx = 0
for layer in LAYERS:
    for (pname, pmin, pmax, log_scale) in layer["params"]:
        print(f"{layer['name']:<10} {pname:<38} {pmin:>10.4g} {pmax:>10.4g} {'log' if log_scale else 'linear'}")
        col_idx += 1

# ─────────────────────────────────────────────
# BUILD .SBF FILE
# ─────────────────────────────────────────────
now = datetime.now().strftime("%d-%m-%Y at %H:%M:%S")

lines = []
lines.append(f"> SCAPS 3.3.11 ELIS-UGent: Version scaps3311.exe, dated 08-10-2023, 09:43:56\r\n")
lines.append(f"> SCAPS Batch Settings file, saved on \t{now}\r\n")
lines.append(f"> problem definition file loaded :\r\n")
lines.append(f"> c:\\Users\\amana\\OneDrive\\Documents\\ML2-VENKY.def\r\n")
lines.append(f"> last saved: \t11-04-2026 at 16:47:15\r\n")
lines.append(f"> \r\n")
lines.append(f"\r\n")
lines.append(f"batch display mode = not suppressed\r\n")
lines.append(f"\r\n")

batch_index = 0
col_idx = 0

for layer in LAYERS:
    for (pname, pmin, pmax, log_scale) in layer["params"]:
        param_values = scaled[:, col_idx]
        col_idx += 1

        lines.append(f"Batch parameter {batch_index} :\r\n")
        lines.append(f"\r\n")
        lines.append(f"Label 1 : {layer['name']}\r\n")
        lines.append(f"Label 2 : {pname}\r\n")
        lines.append(f"Label 3 : nihil\r\n")
        lines.append(f"Label 4 : nihil\r\n")
        lines.append(f"simultaneous :  0\r\n")
        lines.append(f"values from a list :  1\r\n")
        lines.append(f"logarithmic variation :  0\r\n")
        lines.append(f"values are file names :  0\r\n")
        lines.append(f"number of parameters :    {N_SAMPLES}\r\n")
        lines.append(f"list of parameters saved :  0\r\n")
        for i, v in enumerate(param_values):
            lines.append(f"parameter   {i}:   {v:.8e}\r\n")
        lines.append(f"\r\n")
        batch_index += 1

output_path = "lhs_batch_5layers.sbf"
with open(output_path, "wb") as f:
    f.write("".join(lines).encode("ascii"))

print(f"\n✓ {output_path} saved ({batch_index} batch parameters, {N_SAMPLES} values each)")
print(f"\nLoad into SCAPS: Action → Batch → Load Batch Settings")
print(f"Then enable 'simultaneous' in the SCAPS batch GUI panel.")
