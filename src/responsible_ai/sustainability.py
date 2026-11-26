import json
import platform
import subprocess
import time
import math
from pathlib import Path


import numpy as np
import pandas as pd
from codecarbon import EmissionsTracker

from responsible_ai.baseline import build_model, features, load_splits


LOOPS = 100
GRID_INTENSITY = 127  # gCO2eq/kWh (avg Belgium 2025 https://carbonrecycling.co.uk/tools/cleanest-electricity-grids)
PUE = 1.0 # local laptop, cloud usage is higher
EMBODIED_G = 280000.0  # TE: total device embodied carbon in gCO2eq (for my laptop 280 kg: https://www.apple.com/ro/environment/pdf/products/notebooks/MacBook_Pro_M5_Pro_or_M5_Max_PER_Mar2026.pdf)
LIFESPAN_SEC = 8 * 365 * 24 * 60 * 60  # 8 years, no idea how long my laptop will last, but let's assume 8 years
RESOURCE_SHARE = 1.0  # RR / ToR: allocated share of host hardware



def sci_score(energy_kwh, duration_sec, functional_unit_r, grid_i=GRID_INTENSITY, pue=PUE):
    # SCI = ((E * I) + M) / R, where M = TE * (TiR / EL) * (RR / ToR)
    operational_g = energy_kwh * pue * grid_i
    embodied_g = EMBODIED_G * (duration_sec / LIFESPAN_SEC) * RESOURCE_SHARE
    return (operational_g + embodied_g) / functional_unit_r, operational_g, embodied_g


def measure_loops(fn, loops=LOOPS, name="stage"):

    fn() # runs once as warmup to avoid cold-starts
    tracker = EmissionsTracker(project_name=name, measure_power_secs=1, log_level="error", output_methods=[])
    tracker.start()
    t0 = time.perf_counter()
    for _ in range(loops):
        fn()
    avg_sec = (time.perf_counter() - t0) / loops
    tracker.stop()
    avg_kwh = tracker.final_emissions_data.energy_consumed / loops
    return avg_kwh, avg_sec

def simulate_carbon_aware(train_kwh, train_sec):
    temporal = pd.DataFrame([
        {"window": "Belgium daily peak average 2025 (20:00)", "I": 215.6, "PUE": 1.0},
        {"window": "Belgium baseline", "I": GRID_INTENSITY, "PUE": PUE},
        {"window": "Belgium highest hour 2025 (Oct 8, 2025 03:00)", "I": 376.1, "PUE": 1.0},
        {"window": "Belgium lowest hour 2025 (Jun 10, 2025 09:00)", "I": 61.5, "PUE": 1.0},
        #source: https://www.electricitymaps.com/grid-in-review-2025/belgium#section-2 
    ])
    spatial = pd.DataFrame([
        {"location": "Local laptop (Belgium)", "I": GRID_INTENSITY, "PUE": PUE},
        {"location": "Cloud - Turkmenistan (worst 2024)", "I": 1306.0, "PUE": 1.54},
        {"location": "Cloud - Belgium", "I": GRID_INTENSITY, "PUE": 1.07}, 
        {"location": "Cloud - Ethiopia (best 2024)", "I": 24.0, "PUE": 1.54},
        {"location": "Cloud - Sweden (best EU 2024 & most efficient Data Center)", "I": 36.0, "PUE": 1.0148},
        #source for grid intensity: https://carbonrecycling.co.uk/tools/cleanest-electricity-grids 
        #source for PUE: https://datacenters.google/efficiency/
        #used PUE global average where no better source was found, e.g. Turkmenistan, Ethiopia
        #Sweden PUE: https://www.ri.se/en/holistic-cooling-at-the-worlds-most-efficient-data-center 
    ])
    for df in (temporal, spatial):
        # Scale operational energy E linearly with PUE when moving from local (1.0) to cloud PUE
        df["SCI_g_per_run"] = [
            sci_score(train_kwh * (r.PUE / PUE), train_sec, 1.0, r.I, 1.0)[0]
            for r in df.itertuples()
        ]
    return temporal, spatial

def write_if_manifest(train_c, train_sec, inf_c, inf_sec, r_inf, out_path=Path("results/if_manifest.yml")):
    # Scale sub-second runs so duration >= 1s (IF requirement); scaling carbon & R equally keeps SCI identical
    s_train = max(LOOPS, math.ceil(1.0 / train_sec))
    s_inf = max(LOOPS, math.ceil(1.0 / inf_sec))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(f"""name: adult-baseline-sci
initialize:
  plugins:
    sci:
      path: builtin
      method: Sci
      config:
        functional-unit: functional-unit
tree:
  children:
    training-provider:
      pipeline:
        compute: [sci]
      inputs:
        - timestamp: "2026-11-26T12:00:00Z"
          duration: {train_sec * s_train:.6f}
          carbon: {train_c * s_train:.12f}
          functional-unit: {1 * s_train}
    inference-consumer:
      pipeline:
        compute: [sci]
      inputs:
        - timestamp: "2026-11-26T12:05:00Z"
          duration: {inf_sec * s_inf:.6f}
          carbon: {inf_c * s_inf:.12f}
          functional-unit: {r_inf * s_inf:.6f}
""")


def main():
    train, _, test = load_splits()
    X_train, y_train = features(train), train["target"]
    X_test = features(test)

    # 1. Training (Provider boundary: R = 1 training run)
    train_kwh, train_sec = measure_loops(lambda: build_model().fit(X_train, y_train), name="train")
    sci_train, o_train, m_train = sci_score(train_kwh, train_sec, functional_unit_r=1.0)

    # 2. Inference on test set (Consumer boundary: R = 1,000 predictions)
    fitted = build_model().fit(X_train, y_train)
    r_inf = len(X_test) / 1000.0
    inf_kwh, inf_sec = measure_loops(lambda: fitted.predict(X_test), name="inference")
    sci_inf, o_inf, m_inf = sci_score(inf_kwh, inf_sec, functional_unit_r=r_inf)

    print(f"Training SCI (per run):             {sci_train:.6f} gCO2eq (O={o_train:.6f}, M={m_train:.6f})")
    print(f"Inference SCI (per 1k predictions): {sci_inf:.6f} gCO2eq (O={o_inf:.6f}, M={m_inf:.6f})")

    write_if_manifest(o_train + m_train, train_sec, o_inf + m_inf, inf_sec, r_inf)

    # 3. Carbon-aware simulation (temporal & spatial shifting)
    temporal, spatial = simulate_carbon_aware(train_kwh, train_sec)
    print("\nTemporal shifting:\n", temporal.to_string(index=False))
    print("\nSpatial shifting:\n", spatial.to_string(index=False))

    Path("results/step2_summary.json").write_text(json.dumps({
        "train": {"kwh": train_kwh, "sec": train_sec, "sci_per_run": sci_train, "o_g": o_train, "m_g": m_train},
        "inference": {"kwh": inf_kwh, "sec": inf_sec, "sci_per_1k": sci_inf, "o_g": o_inf, "m_g": m_inf},
    }, indent=2))


if __name__ == "__main__":
    main()