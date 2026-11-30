"""
Equinix SG6 (Singapore) - Geïntegreerd Operations-Strategiemodel (Taken 2 t.e.m. 7)
====================================================================================
Operations Strategy in Manufacturing and Services (KU Leuven)

Dit script verenigt alle kwantitatieve analyses uit het verslag in één reproduceerbaar,
volledig geparametriseerd Python-modelbestand:
  - Taak 2: DEA Benchmarking (output-georiënteerd CRS, VRS, NIRS/RTS, peers & robuustheid)
  - Taak 3: Capaciteit dimensioneren (10-jaars vraagprojectie & multiperiode Newsvendor)
  - Taak 4: Timing en uitbreiding (Alt A vs. gefaseerde Alt B, Waarde van Wachten & gevoeligheid)
  - Taak 5: Evaluatie met Monte Carlo-simulatie (N=10 basispaden, N=10.000 controle & stresstests)
  - Taak 6: Herbekijken met flexibiliteit (Allocation Flexibility, breakeven meerprijs & correlatie)
  - Taak 7: Eindvergelijking ("wat veranderde er" Deel I vs. Deel II)

Uitvoeringsinstructies:
-----------------------
1. Zorg dat Python 3.9+ geïnstalleerd is met de vereiste packages:
       pip install numpy pandas matplotlib openpyxl scipy
2. Pas indien gewenst parameters aan in het centrale `CONFIG`-blok (Sectie 1).
   Elke wijziging aan een parameter in `CONFIG` past automatisch alle berekeningen,
   tabellen, Excel-werkbladen en grafieken aan. Elders staan geen hardgecodeerde getallen.
3. Voer het volledige model uit vanuit de projectmap:
       python equinix_sg6_volledig_model.py

Gegenereerde bestanden:
-----------------------
- equinix_sg6_alle_resultaten.xlsx : Geconsolideerde Excel-werkmap met tabbladen voor Taken 0, 2-7
- vraagpaden_basis_taak5_en_6.csv  : Exacte 10 gesimuleerde basis-vraagpaden (seed=42)
- taak2_dea_efficientie.png        : Staafdiagram DEA-efficiëntiescores (CRS & VRS)
- taak4_timing_capaciteit.png      : Vraagprojectie vs. Alternatief A & B capaciteitstrappen
- taak5_vraagpaden.png             : 10 gesimuleerde vraagpaden vs. capaciteitsbeleid
- taak5_npv_stresstest.png         : Boxplot stresstest gerealiseerde NPV
- taak6_meerprijs_analyse.png      : Optimale capaciteitsmix & NPV-meerwaarde i.f.v. meerprijs
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.stats import norm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _print_progress(current: int, total: int, label: str = "", bar_width: int = 30) -> None:
    """Toont een compacte voortgangsbalk in de terminal zonder externe packages."""
    if total <= 0:
        return
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(round(bar_width * ratio))
    bar = "█" * filled + "░" * (bar_width - filled)
    pct = int(round(ratio * 100))
    end_char = "\n" if current >= total else ""
    print(f"\rVoortgang: [{bar}] {pct:3d}% ({current}/{total}) | {label:<42s}", end=end_char, flush=True)


# =============================================================================
# 1. CENTRAAL CONFIGURATIEBLOK (PAS ALLEEN HIER PARAMETERS AAN)
# =============================================================================
CONFIG = {
    # -------------------------------------------------------------------------
    # ALGEMENE & FINANCIËLE PARAMETERS (conform Tabel met veronderstellingen)
    # -------------------------------------------------------------------------
    "T": 10,                      # Economische levensduur / investeringshorizon (jaar)
    "r": 0.075,                   # Discontovoet (WACC = 7,5%)
    "c_fix": 0.0,                 # Vaste CapEx (EUR miljoen)
    "c_K": 13.99,                 # Variabele CapEx dedicated capaciteit (EUR miljoen / MW)

    # -------------------------------------------------------------------------
    # VRAAGSTROMEN (conform Taak 3)
    # -------------------------------------------------------------------------
    "streams": {
        "Cloud": {
            "label": "Vraagstroom 1 - Traditionele cloudinfrastructuur",
            "mu_y1": 5.00,        # Startvraag jaar 1 (MW, pre-leased)
            "g": 0.03,            # Jaarlijkse groeivoet (+3%)
            "CV": 0.15,           # Variatiecoëfficiënt (CV)
            "m": 2.84,            # Contributiemarge (EUR miljoen / MW / jaar)
            "c_p": 0.28,          # Extra tekortkost / boete (EUR miljoen / MW / jaar)
        },
        "AI": {
            "label": "Vraagstroom 2 - AI-rekenwerk",
            "mu_y1": 3.00,        # Startvraag jaar 1 (MW, pre-leased)
            "g": 0.15,            # Jaarlijkse groeivoet (+15%)
            "CV": 0.45,           # Variatiecoëfficiënt (CV)
            "m": 2.84,            # Contributiemarge (EUR miljoen / MW / jaar)
            "c_p": 0.28,          # Extra tekortkost / boete (EUR miljoen / MW / jaar)
        },
    },

    # -------------------------------------------------------------------------
    # TAAK 2: BENCHMARKING MET DEA
    # -------------------------------------------------------------------------
    "dea": {
        "excel_path": None,  # Optioneel pad (bv. "dataset_final.xlsx"); None gebruikt ingebedde dataset
        "focus_company_prefix": "Equinix",
        "peer_weight_threshold": 0.05,  # Significante peer vanaf lambda > 0,05
        "rts_tolerance": 1e-4,          # Tolerantie voor schaalopbrengstenclassificatie (CRS/IRS/DRS)
        "base_inputs": [
            "Net PP&E (mm)",
            "OPEX (mm)",
            "Operational power capacity (MW)",
        ],
        "base_outputs": [
            "Revenue (mm)",
            "EBITDA (mm)",
        ],
        "robustness_models": {
            "Zonder_OPEX": {
                "inputs": ["Net PP&E (mm)", "Operational power capacity (MW)"],
                "outputs": ["Revenue (mm)", "EBITDA (mm)"],
            },
            "Zonder_MW": {
                "inputs": ["Net PP&E (mm)", "OPEX (mm)"],
                "outputs": ["Revenue (mm)", "EBITDA (mm)"],
            },
            "Zonder_EBITDA": {
                "inputs": ["Net PP&E (mm)", "OPEX (mm)", "Operational power capacity (MW)"],
                "outputs": ["Revenue (mm)"],
            },
        },
        # Opgeschoonde dataset (6 vergelijkbare datacenteroperatoren, 2023-2025, 17 DMU's)
        "dataset": [
            {"Company": "Digital Core Reit 2024", "Net PP&E (mm)": 1852.000, "OPEX (mm)": 50.600, "Operational power capacity (MW)": 63.893, "Revenue (mm)": 102.300, "EBITDA (mm)": 330.593},
            {"Company": "Digital Core Reit 2025", "Net PP&E (mm)": 2003.900, "OPEX (mm)": 102.200, "Operational power capacity (MW)": 59.100, "Revenue (mm)": 176.200, "EBITDA (mm)": 109.443},
            {"Company": "Digital Realty Trust Inc 2023", "Net PP&E (mm)": 26532.000, "OPEX": None, "OPEX (mm)": 4952.600, "Operational power capacity (MW)": 2500.000, "Revenue (mm)": 5515.701, "EBITDA (mm)": 2219.400},
            {"Company": "Digital Realty Trust Inc 2024", "Net PP&E (mm)": 26760.600, "OPEX (mm)": 5083.104, "Operational power capacity (MW)": 2700.000, "Revenue (mm)": 5589.073, "EBITDA (mm)": 2243.700},
            {"Company": "Digital Realty Trust Inc 2025", "Net PP&E (mm)": 29861.500, "OPEX (mm)": 5454.200, "Operational power capacity (MW)": 2900.000, "Revenue (mm)": 6241.757, "EBITDA (mm)": 2553.100},
            {"Company": "Equinix Inc 2023", "Net PP&E (mm)": 20049.723, "OPEX (mm)": 4886.041, "Operational power capacity (MW)": 1812.500, "Revenue (mm)": 8188.136, "EBITDA (mm)": 3302.095},
            {"Company": "Equinix Inc 2024", "Net PP&E (mm)": 20668.000, "OPEX (mm)": 5109.000, "Operational power capacity (MW)": 1857.000, "Revenue (mm)": 8748.000, "EBITDA (mm)": 3639.000},
            {"Company": "Equinix Inc 2025", "Net PP&E (mm)": 24976.000, "OPEX (mm)": 5253.000, "Operational power capacity (MW)": 1961.500, "Revenue (mm)": 9217.000, "EBITDA (mm)": 3964.000},
            {"Company": "Keppel Dc Reit 2023", "Net PP&E (mm)": 2778.000, "OPEX (mm)": 50.500, "Operational power capacity (MW)": 306.600, "Revenue (mm)": 209.400, "EBITDA (mm)": 138.700},
            {"Company": "Keppel Dc Reit 2024", "Net PP&E (mm)": 3599.800, "OPEX (mm)": 67.700, "Operational power capacity (MW)": 318.300, "Revenue (mm)": 232.200, "EBITDA (mm)": 269.900},
            {"Company": "Keppel Dc Reit 2025", "Net PP&E (mm)": 4780.200, "OPEX (mm)": 83.200, "Operational power capacity (MW)": 272.100, "Revenue (mm)": 337.900, "EBITDA (mm)": 391.000},
            {"Company": "Nextdc Ltd 2023", "Net PP&E (mm)": 1919.500, "OPEX (mm)": 117.500, "Operational power capacity (MW)": 133.400, "Revenue (mm)": 243.900, "EBITDA (mm)": 126.500},
            {"Company": "Nextdc Ltd 2024", "Net PP&E (mm)": 2523.400, "OPEX (mm)": 136.400, "Operational power capacity (MW)": 165.100, "Revenue (mm)": 265.200, "EBITDA (mm)": 128.700},
            {"Company": "Nextdc Ltd 2025", "Net PP&E (mm)": 3474.800, "OPEX (mm)": 144.130, "Operational power capacity (MW)": 207.900, "Revenue (mm)": 306.100, "EBITDA (mm)": 132.600},
            {"Company": "GDS Holdings 2023", "Net PP&E (mm)": 5661.900, "OPEX (mm)": 1269.300, "Operational power capacity (MW)": 849.900, "Revenue (mm)": 1340.900, "EBITDA (mm)": 668.800},
            {"Company": "GDS Holdings 2024", "Net PP&E (mm)": 5508.000, "OPEX (mm)": 1276.400, "Operational power capacity (MW)": 951.100, "Revenue (mm)": 1381.700, "EBITDA (mm)": 679.300},
            {"Company": "GDS Holdings 2025", "Net PP&E (mm)": 5437.900, "OPEX (mm)": 1419.500, "Operational power capacity (MW)": 1035.800, "Revenue (mm)": 1549.900, "EBITDA (mm)": 751.600},
        ],
    },

    # -------------------------------------------------------------------------
    # TAAK 4: TIMING, UITBREIDINGSBELEID & WAARDE VAN WACHTEN
    # -------------------------------------------------------------------------
    "timing": {
        "K_max": 20.0,                  # Totale capaciteit volledige uitbouw SG6 (MW)
        "K_init_B": 10.0,               # Initiële capaciteit op t=0 bij gefaseerde Alt B (MW)
        "step_B": 5.0,                  # Modulegrootte bij gefaseerde uitbreiding Alt B (MW)
        "alt_a_cloud_share": 0.35,      # Cloud-aandeel bij Alt A (7,00 MW Cloud / 13,00 MW AI)
        "alt_b_init_cloud_share": 0.55, # Cloud-aandeel startfase Alt B (5,50 MW Cloud / 4,50 MW AI)
        "alt_b_step_cloud_shares": [0.20, 0.10],  # Cloud-aandeel van opeenvolgende 5 MW modules
        "scenario_probs": [0.25, 0.50, 0.25],     # Kansen 3-punts scenarioboom (Laag, Midden, Hoog)
        "scenario_z_factors": [-float(np.sqrt(2.0)), 0.0, float(np.sqrt(2.0))],
        "T_sensitivity": 7,             # Kortere levensduur voor gevoeligheidstest (jaar)
        "round_decimals": 2,            # Afronding op 2 decimalen (zet op None voor onafgerond)
    },

    # -------------------------------------------------------------------------
    # TAAK 5: MONTE CARLO-SIMULATIE & STRESSTESTS
    # -------------------------------------------------------------------------
    "simulation": {
        "seed": 42,                     # Vaste random seed voor reproduceerbaarheid
        "n_paths_report": 10,           # 10 vraagpaden zoals vereist in Taak 5 & 6
        "n_paths_mc_check": 10_000,     # Extra stabiliteitscontrole & optimalisatie
        "seed_offset_mc": 999,          # Seed-offset voor 10.000 MC-paden
        "seed_offset_stress_step": 100, # Seed-offset stap tussen stresstest-scenario's
        "plot_policy_name": "UitbreidingB",
        "scenarios": {
            "1_Basisscenario": {
                "Cloud": {},
                "AI": {},
            },
            "2_Hogere_AI_Volatiliteit": {
                "Cloud": {},
                "AI": {"CV": 0.65},
            },
            "3_Tragere_AI_Groei": {
                "Cloud": {},
                "AI": {"g": 0.06},
            },
            "4_Snellere_AI_Groei": {
                "Cloud": {},
                "AI": {"g": 0.22},
            },
        },
    },

    # -------------------------------------------------------------------------
    # TAAK 6: HERBEKIJKEN MET FLEXIBILITEIT (ALLOCATION FLEXIBILITY)
    # -------------------------------------------------------------------------
    "flexibility": {
        "rho": 0.20,                    # Geschatte correlatie tussen Cloud- en AI-vraag
        "flex_premium_base": 0.15,      # Basis-meerprijs flexibele capaciteit (+15% op c_K)
        "premium_grid": [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60],
        "rho_sensitivity": [0.00, 0.20, 0.30, 0.60, 0.80],
        "min_flex_threshold": 0.01,     # Drempel (MW) waaronder K_flex* als 0 wordt gerapporteerd
        "opt_tol": 1e-4,                # Nelder-Mead tolerantie
        "opt_maxiter_ded": 4000,
        "opt_maxiter_flex": 5000,
    },

    # -------------------------------------------------------------------------
    # EXPORTBESTANDEN
    # -------------------------------------------------------------------------
    "outputs": {
        "excel_master": "equinix_sg6_alle_resultaten.xlsx",
        "paths_csv": "vraagpaden_basis_taak5_en_6.csv",
        "plot_dea": "taak2_dea_efficientie.png",
        "plot_timing": "taak4_timing_capaciteit.png",
        "plot_paths": "taak5_vraagpaden.png",
        "plot_npv": "taak5_npv_stresstest.png",
        "plot_taak6": "taak6_meerprijs_analyse.png",
    },
}

# Verwijder eventuele per ongeluk opgeslagen hulpsleutel in dataset
for _row in CONFIG["dea"]["dataset"]:
    _row.pop("OPEX", None)


# =============================================================================
# 2. TAAK 2: BENCHMARKING MET DEA
# =============================================================================
def load_dea_dataframe(cfg: dict) -> pd.DataFrame:
    """Laadt de DEA-dataset uit Excel (indien opgegeven en aanwezig) of uit CONFIG."""
    dea_cfg = cfg["dea"]
    excel_path = dea_cfg.get("excel_path")
    required_cols = list(dict.fromkeys(
        ["Company"] + dea_cfg["base_inputs"] + dea_cfg["base_outputs"]
    ))

    if excel_path and os.path.exists(excel_path):
        df = pd.read_excel(excel_path)
    else:
        df = pd.DataFrame(dea_cfg["dataset"])

    df_clean = df.dropna(subset=required_cols).copy()
    df_clean["Company"] = df_clean["Company"].astype(str).str.strip()
    return df_clean.reset_index(drop=True)


def solve_dea_output_oriented(
    X: np.ndarray,
    Y: np.ndarray,
    rts: str = "CRS",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lost het output-georiënteerde DEA LP-model op voor alle DMU's.
    rts in {'CRS', 'VRS', 'NIRS'}:
      - CRS  (CCR) : geen schaalrestrictie op lambda
      - VRS  (BCC) : sum(lambda) = 1
      - NIRS       : sum(lambda) <= 1 (voor identificatie van IRS vs. DRS)
    Retourneert (efficiency_scores, lambda_matrix).
    """
    n_dmus = X.shape[0]
    n_inputs = X.shape[1]
    n_outputs = Y.shape[1]

    scores = np.full(n_dmus, np.nan, dtype=float)
    lambdas = np.zeros((n_dmus, n_dmus), dtype=float)

    c = np.zeros(1 + n_dmus, dtype=float)
    c[0] = -1.0  # Maximaliseer phi => minimaliseer -phi
    bounds = [(1.0, None)] + [(0.0, None)] * n_dmus

    for k in range(n_dmus):
        A_inputs = np.zeros((n_inputs, 1 + n_dmus), dtype=float)
        A_inputs[:, 1:] = X.T
        b_inputs = X[k, :]

        A_outputs = np.zeros((n_outputs, 1 + n_dmus), dtype=float)
        A_outputs[:, 0] = Y[k, :]
        A_outputs[:, 1:] = -Y.T
        b_outputs = np.zeros(n_outputs, dtype=float)

        A_ub = np.vstack([A_inputs, A_outputs])
        b_ub = np.concatenate([b_inputs, b_outputs])

        A_eq = None
        b_eq = None
        if rts == "VRS":
            A_eq = np.zeros((1, 1 + n_dmus), dtype=float)
            A_eq[0, 1:] = 1.0
            b_eq = np.array([1.0], dtype=float)
        elif rts == "NIRS":
            nirs_row = np.zeros((1, 1 + n_dmus), dtype=float)
            nirs_row[0, 1:] = 1.0
            A_ub = np.vstack([A_ub, nirs_row])
            b_ub = np.concatenate([b_ub, np.array([1.0], dtype=float)])
        elif rts != "CRS":
            raise ValueError(f"Onbekende RTS-optie: {rts}")

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success and res.x[0] > 0:
            scores[k] = 1.0 / res.x[0]
            lambdas[k, :] = np.maximum(0.0, res.x[1:])

    return scores, lambdas


def run_task2_dea(cfg: dict) -> dict:
    """Voert het basis-DEA-model, peer-analyse, schaalopbrengsten en robuustheidschecks uit."""
    dea_cfg = cfg["dea"]
    df_clean = load_dea_dataframe(cfg)
    dmus = df_clean["Company"].tolist()

    X = df_clean[dea_cfg["base_inputs"]].values.astype(float)
    Y = df_clean[dea_cfg["base_outputs"]].values.astype(float)

    scores_crs, lambdas_crs = solve_dea_output_oriented(X, Y, rts="CRS")
    scores_vrs, lambdas_vrs = solve_dea_output_oriented(X, Y, rts="VRS")
    scores_nirs, _ = solve_dea_output_oriented(X, Y, rts="NIRS")

    scale_eff = scores_crs / scores_vrs
    tol = dea_cfg["rts_tolerance"]
    peer_thr = dea_cfg["peer_weight_threshold"]

    rts_labels = []
    peer_summaries = []
    for k in range(len(dmus)):
        if abs(scores_crs[k] - scores_vrs[k]) <= tol:
            rts_labels.append("CRS (MPSS)")
        elif abs(scores_vrs[k] - scores_nirs[k]) <= tol:
            rts_labels.append("DRS")
        else:
            rts_labels.append("IRS")

        sig_peers = [
            f"{dmus[j]} ({lambdas_vrs[k, j]:.3f})"
            for j in range(len(dmus))
            if lambdas_vrs[k, j] > peer_thr
        ]
        peer_summaries.append(", ".join(sig_peers))

    df_scores = pd.DataFrame({
        "DMU (Company)": dmus,
        "CRS_Efficiency": np.round(scores_crs, 4),
        "VRS_Efficiency": np.round(scores_vrs, 4),
        "Scale_Efficiency": np.round(scale_eff, 4),
        "RTS": rts_labels,
        "Sum_Lambda_CRS": np.round(np.sum(lambdas_crs, axis=1), 4),
        f"Significante_Peers_VRS_gt_{peer_thr}": peer_summaries,
    })

    df_lambdas_crs = pd.DataFrame(
        np.round(lambdas_crs, 4),
        columns=[f"L_{name}" for name in dmus],
        index=dmus,
    )
    df_lambdas_vrs = pd.DataFrame(
        np.round(lambdas_vrs, 4),
        columns=[f"L_{name}" for name in dmus],
        index=dmus,
    )

    # Robuustheidschecks (alternatieve input/output-specificaties)
    df_robust = pd.DataFrame({
        "DMU (Company)": dmus,
        "Basis_CRS": np.round(scores_crs, 4),
        "Basis_VRS": np.round(scores_vrs, 4),
        "Basis_SE": np.round(scale_eff, 4),
    })
    for model_name, spec in dea_cfg["robustness_models"].items():
        X_r = df_clean[spec["inputs"]].values.astype(float)
        Y_r = df_clean[spec["outputs"]].values.astype(float)
        s_crs_r, _ = solve_dea_output_oriented(X_r, Y_r, rts="CRS")
        s_vrs_r, _ = solve_dea_output_oriented(X_r, Y_r, rts="VRS")
        df_robust[f"{model_name}_CRS"] = np.round(s_crs_r, 4)
        df_robust[f"{model_name}_VRS"] = np.round(s_vrs_r, 4)
        df_robust[f"{model_name}_SE"] = np.round(s_crs_r / s_vrs_r, 4)

    return {
        "df_data": df_clean,
        "df_scores": df_scores,
        "df_lambdas_crs": df_lambdas_crs,
        "df_lambdas_vrs": df_lambdas_vrs,
        "df_robustness": df_robust,
    }


def plot_dea_efficiency(df_scores: pd.DataFrame, focus_prefix: str, filepath: str) -> None:
    """Genereert een horizontaal staafdiagram van de CRS- en VRS-efficiëntiescores."""
    df_plot = df_scores.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    height = 0.38

    fig, ax = plt.subplots(figsize=(11, 7))
    crs_colors = [
        "#D62728" if focus_prefix.lower() in name.lower() else "#4C78A8"
        for name in df_plot["DMU (Company)"]
    ]
    vrs_colors = [
        "#FF9896" if focus_prefix.lower() in name.lower() else "#A6CEE3"
        for name in df_plot["DMU (Company)"]
    ]

    ax.barh(y_pos - height / 2, df_plot["CRS_Efficiency"], height=height, color=crs_colors, label="CRS (CCR)")
    ax.barh(y_pos + height / 2, df_plot["VRS_Efficiency"], height=height, color=vrs_colors, label="VRS (BCC)")
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, label="Efficiënte grens (1.0)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["DMU (Company)"], fontsize=9)
    ax.set_xlim(0.4, 1.08)
    ax.set_xlabel("Technische efficiëntiescore (1 / phi)")
    ax.set_title("Taak 2: Output-georiënteerde DEA Efficiëntiescores (Equinix uitgelicht in rood)", fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filepath, dpi=200)
    plt.close(fig)


# =============================================================================
# 3. TAAK 3: CAPACITEIT DIMENSIONEREN (MULTIPERIODE NEWSVENDOR)
# =============================================================================
def run_task3_sizing(cfg: dict) -> dict:
    """
    Berekent de 10-jaars vraagprojectie en dimensioneert toegewezen capaciteit
    via het multiperiode Newsvendor-model (Hoofdstuk 4).
    """
    T = cfg["T"]
    r = cfg["r"]
    c_K = cfg["c_K"]
    c_fix = cfg["c_fix"]
    A_T = (1.0 - (1.0 + r) ** (-T)) / r

    years = np.arange(1, T + 1)
    projection = {"Jaar": years}
    D_tot_t = np.zeros(T, dtype=float)

    rows = []
    stream_results = {}
    tot_npv = 0.0
    tot_k_star = 0.0
    tot_mu_bar = 0.0

    for name, s in cfg["streams"].items():
        mu_t = s["mu_y1"] * (1.0 + s["g"]) ** (years - 1)
        projection[name] = mu_t
        D_tot_t += mu_t

        mu_bar = float(np.mean(mu_t))
        sigma_bar = s["CV"] * mu_bar
        cr = 1.0 - c_K / ((s["m"] + s["c_p"]) * A_T)
        z_star = float(norm.ppf(cr))
        safety_cap = z_star * sigma_bar
        k_star = mu_bar + safety_cap
        l_z = float(norm.pdf(z_star) - z_star * (1.0 - norm.cdf(z_star)))

        exp_shortage = sigma_bar * l_z
        exp_sales = mu_bar - exp_shortage
        annual_profit = s["m"] * exp_sales - s["c_p"] * exp_shortage
        pv_profit = A_T * annual_profit
        capex = c_K * k_star
        npv = pv_profit - capex

        res_s = {
            "Stroom": name,
            "D_y1_MW": s["mu_y1"],
            "g_pct": s["g"] * 100.0,
            "D_yT_MW": float(mu_t[-1]),
            "mu_bar_MW": mu_bar,
            "CV": s["CV"],
            "sigma_bar_MW": sigma_bar,
            "A_T": A_T,
            "CR": cr,
            "z_star": z_star,
            "L_z": l_z,
            "Veiligheidscapaciteit_MW": safety_cap,
            "K_star_MW": k_star,
            "Verwacht_Tekort_MW_jr": exp_shortage,
            "Verwachte_Verkoop_MW_jr": exp_sales,
            "Jaarlijkse_Winst_MEUR": annual_profit,
            "PV_Winst_MEUR": pv_profit,
            "CapEx_MEUR": capex,
            "Geplande_NPV_MEUR": npv,
        }
        stream_results[name] = res_s
        rows.append(res_s)
        tot_npv += npv
        tot_k_star += k_star
        tot_mu_bar += mu_bar

    projection["Totaal"] = D_tot_t
    df_projection = pd.DataFrame(projection)
    g_tot = (D_tot_t[-1] / D_tot_t[0]) ** (1.0 / (T - 1)) - 1.0 if T > 1 else 0.0

    tot_npv_net = tot_npv - c_fix
    rows.append({
        "Stroom": "Totaal_SG6",
        "D_y1_MW": float(D_tot_t[0]),
        "g_pct": g_tot * 100.0,
        "D_yT_MW": float(D_tot_t[-1]),
        "mu_bar_MW": tot_mu_bar,
        "CV": np.nan,
        "sigma_bar_MW": np.nan,
        "A_T": A_T,
        "CR": np.nan,
        "z_star": np.nan,
        "L_z": np.nan,
        "Veiligheidscapaciteit_MW": sum(r_["Veiligheidscapaciteit_MW"] for r_ in rows),
        "K_star_MW": tot_k_star,
        "Verwacht_Tekort_MW_jr": sum(r_["Verwacht_Tekort_MW_jr"] for r_ in rows),
        "Verwachte_Verkoop_MW_jr": sum(r_["Verwachte_Verkoop_MW_jr"] for r_ in rows),
        "Jaarlijkse_Winst_MEUR": sum(r_["Jaarlijkse_Winst_MEUR"] for r_ in rows),
        "PV_Winst_MEUR": sum(r_["PV_Winst_MEUR"] for r_ in rows),
        "CapEx_MEUR": c_fix + sum(r_["CapEx_MEUR"] for r_ in rows),
        "Geplande_NPV_MEUR": tot_npv_net,
    })

    return {
        "A_T": A_T,
        "g_tot": g_tot,
        "df_projection": df_projection,
        "df_summary": pd.DataFrame(rows),
        "streams": stream_results,
        "total_planned_NPV": tot_npv_net,
    }


# =============================================================================
# 4. TAAK 4: TIMING, UITBREIDINGSBELEID & WAARDE VAN WACHTEN
# =============================================================================
def build_dynamic_policies(
    cfg: dict,
    task3_res: dict,
    uitbreidingen_B: list[tuple[int, float]],
    D1_t: np.ndarray,
    D_tot_t: np.ndarray,
) -> dict[str, dict[str, list[float]]]:
    """
    Construeert alle capaciteitsbeleidsopties (vectoren van lengte T) dynamisch
    op basis van Taak 3 en Taak 4 (geen hardgecodeerde capaciteitslijsten).
    """
    T = cfg["T"]
    t_cfg = cfg["timing"]
    rd = t_cfg["round_decimals"]

    k1_opt = task3_res["streams"]["Cloud"]["K_star_MW"]
    k2_opt = task3_res["streams"]["AI"]["K_star_MW"]
    if rd is not None:
        k1_opt = round(k1_opt, rd)
        k2_opt = round(k2_opt, rd)

    # Uitbreiding A: volledige K_max op t=0
    k_max = t_cfg["K_max"]
    share_a = t_cfg["alt_a_cloud_share"]
    k_a_cloud = round(k_max * share_a, 4)
    k_a_ai = round(k_max * (1.0 - share_a), 4)

    # Uitbreiding B: gefaseerde modules
    cap_b_cloud = np.zeros(T, dtype=float)
    cap_b_ai = np.zeros(T, dtype=float)

    step_shares = t_cfg["alt_b_step_cloud_shares"]
    cum_c = 0.0
    cum_a = 0.0
    step_idx = 0
    for idx_u, (t_exp, dK) in enumerate(uitbreidingen_B):
        if idx_u == 0:
            s_c = t_cfg["alt_b_init_cloud_share"]
        elif step_idx < len(step_shares):
            s_c = step_shares[step_idx]
            step_idx += 1
        else:
            # Proportionele fallback op basis van vraagaandeel indien extra fasen nodig zijn
            s_c = float(D1_t[t_exp] / D_tot_t[t_exp]) if D_tot_t[t_exp] > 0 else 0.5
            step_idx += 1

        cum_c += dK * s_c
        cum_a += dK * (1.0 - s_c)
        cap_b_cloud[t_exp:] = round(cum_c, 4)
        cap_b_ai[t_exp:] = round(cum_a, 4)

    return {
        "Originele capaciteitsbeslissing zonder uitbreiding": {
            "Cloud": [k1_opt] * T,
            "AI": [k2_opt] * T,
        },
        "UitbreidingA": {
            "Cloud": [k_a_cloud] * T,
            "AI": [k_a_ai] * T,
        },
        "UitbreidingB": {
            "Cloud": cap_b_cloud.tolist(),
            "AI": cap_b_ai.tolist(),
        },
    }


def run_task4_timing(cfg: dict, task3_res: dict) -> dict:
    """
    Voert Taak 4 uit:
      - Vergelijkt Alternatief A (1 grote uitbreiding) vs. Alternatief B (gefaseerd leading)
      - Berekent de Optiewaarde van Wachten (OVW) via een 3-punts scenarioboom
      - Voert de gevoeligheidsanalyse uit voor omslagpunten waar OVW <= 0
    """
    T = cfg["T"]
    r = cfg["r"]
    c_fix = cfg["c_fix"]
    c_K = cfg["c_K"]
    t_cfg = cfg["timing"]
    rd = t_cfg["round_decimals"]

    s1 = cfg["streams"]["Cloud"]
    s2 = cfg["streams"]["AI"]
    D1_t = task3_res["df_projection"]["Cloud"].values
    D2_t = task3_res["df_projection"]["AI"].values
    D_tot_t = task3_res["df_projection"]["Totaal"].values

    # 1. Uitbreidingsbeleid: Alternatief A vs. Alternatief B
    K_max = t_cfg["K_max"]
    PV_CA = c_fix + c_K * K_max

    K_huidig = t_cfg["K_init_B"]
    step_B = t_cfg["step_B"]
    uitbreidingen_B = [(0, K_huidig)]
    for t in range(1, T):
        while D_tot_t[t] > K_huidig:
            uitbreidingen_B.append((t, step_B))
            K_huidig += step_B

    expansion_rows = []
    PV_CB = 0.0
    cum_K = 0.0
    for fase_nr, (t_exp, dK) in enumerate(uitbreidingen_B, start=1):
        cum_K += dK
        pv_stap = (c_fix + c_K * dK) / ((1.0 + r) ** t_exp)
        PV_CB += pv_stap
        expansion_rows.append({
            "Alternatief": "Alternatief B (Gefaseerd)",
            "Fase": fase_nr,
            "Tijdstip_t": t_exp,
            "Delta_K_MW": dK,
            "Cumulatieve_K_MW": cum_K,
            "PV_CapEx_MEUR": pv_stap,
        })

    delta_NPV_timing = PV_CA - PV_CB
    df_expansion = pd.DataFrame([
        {
            "Alternatief": "Alternatief A (Eén grote uitbreiding)",
            "Fase": 1,
            "Tijdstip_t": 0,
            "Delta_K_MW": K_max,
            "Cumulatieve_K_MW": K_max,
            "PV_CapEx_MEUR": PV_CA,
        }
    ] + expansion_rows)

    # 2. Waarde van Wachten (OVW) via 3-punts scenarioboom
    K0 = s1["mu_y1"] + s2["mu_y1"]
    mu1 = task3_res["streams"]["Cloud"]["mu_bar_MW"]
    mu2 = task3_res["streams"]["AI"]["mu_bar_MW"]

    # Vraaggewogen geaggregeerde marge en tekortkost (identiek als beide stromen gelijk zijn)
    tot_mu = mu1 + mu2
    m_agg = (mu1 * s1["m"] + mu2 * s2["m"]) / tot_mu if tot_mu > 0 else s1["m"]
    cp_agg = (mu1 * s1["c_p"] + mu2 * s2["c_p"]) / tot_mu if tot_mu > 0 else s1["c_p"]

    d_mu1 = (round(mu1, rd) if rd is not None else mu1) - s1["mu_y1"]
    d_mu2 = (round(mu2, rd) if rd is not None else mu2) - s2["mu_y1"]

    A_T = (1.0 - (1.0 + r) ** (-T)) / r
    A_Tm1 = (1.0 - (1.0 + r) ** (-(T - 1))) / r
    A_Tm1_shift = A_Tm1 / (1.0 + r)
    CR = 1.0 - c_K / ((m_agg + cp_agg) * A_T)

    probs = np.asarray(t_cfg["scenario_probs"], dtype=float)
    factoren = np.asarray(t_cfg["scenario_z_factors"], dtype=float)

    d_cloud = d_mu1 * (1.0 + factoren * s1["CV"])
    d_ai = d_mu2 * (1.0 + factoren * s2["CV"])
    if rd is not None:
        d_cloud = np.round(d_cloud, rd)
        d_ai = np.round(d_ai, rd)

    delta_D = d_cloud + d_ai
    D_scen = K0 + delta_D

    # Nu uitbreiden (t = 0)
    cum_probs = np.cumsum(probs)
    idx_star = int(np.clip(np.searchsorted(cum_probs, CR, side="left"), 0, len(D_scen) - 1))
    K_star = float(D_scen[idx_star])
    delta_K_star = K_star - K0
    C_nu = c_fix + c_K * delta_K_star

    Pi_nu = m_agg * np.minimum(K_star, D_scen) - cp_agg * np.maximum(D_scen - K_star, 0.0)
    PV_Pi_nu = Pi_nu * A_T
    E_PV_Pi_nu = float(np.sum(probs * PV_Pi_nu))
    E_NPV_nu = E_PV_Pi_nu - C_nu

    # Één jaar wachten (t = 1)
    PV_jaar1 = (m_agg * K0 - cp_agg * delta_D) / (1.0 + r)
    PV_jaren2_T = (m_agg * D_scen) * A_Tm1_shift
    PV_capex_wacht = (c_fix + c_K * delta_D) / (1.0 + r)
    NPV_wacht = PV_jaar1 + PV_jaren2_T - PV_capex_wacht
    E_NPV_wacht = float(np.sum(probs * NPV_wacht))
    OVW = E_NPV_wacht - E_NPV_nu

    df_ovw_scenarios = pd.DataFrame({
        "Scenario": ["Laag", "Midden", "Hoog"],
        "Kans": probs,
        "Groei_Cloud_MW": d_cloud,
        "Groei_AI_MW": d_ai,
        "Totale_Groei_dD_MW": delta_D,
        "Totale_Vraag_D_MW": D_scen,
        "Jaarwinst_Nu_MEUR": Pi_nu,
        "PV_Winst_Nu_MEUR": PV_Pi_nu,
        "NPV_Wacht_MEUR": NPV_wacht,
    })

    # 3. Gevoeligheidsanalyse (dynamisch rond D_midden en basisspreiding)
    D_midden = float(D_scen[1])
    spreiding_basis = float(D_scen[2] - D_scen[1])

    def bereken_ovw(T_val: int = T, spreiding: float = spreiding_basis, restwaarde_per_mw: float = 0.0):
        a_t = (1.0 - (1.0 + r) ** (-T_val)) / r
        a_tm1_shift = ((1.0 - (1.0 + r) ** (-(T_val - 1))) / r) / (1.0 + r)
        cr_t = 1.0 - c_K / ((m_agg + cp_agg) * a_t)

        D_s = np.array([D_midden - spreiding, D_midden, D_midden + spreiding], dtype=float)
        dD_s = D_s - K0

        idx_t = int(np.clip(np.searchsorted(np.cumsum(probs), cr_t, side="left"), 0, len(D_s) - 1))
        K_st = float(D_s[idx_t])
        pi_n = m_agg * np.minimum(K_st, D_s) - cp_agg * np.maximum(D_s - K_st, 0.0)
        salvage = restwaarde_per_mw * np.maximum(K_st - D_s, 0.0)
        npv_n = float(np.sum(probs * (pi_n * a_t + salvage)) - (c_fix + c_K * (K_st - K0)))

        npv_w_s = (
            (m_agg * K0 - cp_agg * dD_s) / (1.0 + r)
            + (m_agg * D_s) * a_tm1_shift
            - (c_fix + c_K * dD_s) / (1.0 + r)
        )
        npv_w = float(np.sum(probs * npv_w_s))
        return npv_n, npv_w, npv_w - npv_n, K_st

    _, _, ovw_0, _ = bereken_ovw(T_val=T, spreiding=0.0)
    _, _, ovw_1, _ = bereken_ovw(T_val=T, spreiding=1.0)
    if abs(ovw_1 - ovw_0) > 1e-12:
        spreiding_omslag = -ovw_0 / (ovw_1 - ovw_0)
    else:
        spreiding_omslag = np.nan

    overcap_laag = K_star - float(D_scen[0])
    if overcap_laag > 1e-12 and probs[0] > 0:
        restwaarde_omslag = OVW / (float(probs[0]) * overcap_laag)
        totale_dekking = restwaarde_omslag * overcap_laag
    else:
        restwaarde_omslag = np.nan
        totale_dekking = np.nan

    T_sens = min(t_cfg["T_sensitivity"], T) if t_cfg["T_sensitivity"] >= 2 else T
    npv_n_sens, npv_w_sens, ovw_sens, K_st_sens = bereken_ovw(T_val=T_sens)

    df_sensitivity = pd.DataFrame([
        {
            "Gevoeligheid": "1. Omslagpunt vraagonzekerheid (spreiding)",
            "Waarde": round(spreiding_omslag, 2) if not np.isnan(spreiding_omslag) else np.nan,
            "Eenheid": "MW",
            "Toelichting": (
                f"Vraaginterval [{D_midden - spreiding_omslag:.2f}, {D_midden + spreiding_omslag:.2f}] MW"
                if not np.isnan(spreiding_omslag) else "Niet van toepassing"
            ),
        },
        {
            "Gevoeligheid": "2. Omslagpunt restwaarde onbenutte capaciteit",
            "Waarde": round(restwaarde_omslag, 2) if not np.isnan(restwaarde_omslag) else np.nan,
            "Eenheid": "EUR M / MW",
            "Toelichting": (
                f"Totale dekking EUR {totale_dekking:.2f}M op {overcap_laag:.2f} MW overcapaciteit"
                if not np.isnan(totale_dekking) else "Geen overcapaciteit in laag scenario"
            ),
        },
        {
            "Gevoeligheid": f"3. Verkorting economische levensduur (T={T_sens} jaar)",
            "Waarde": round(ovw_sens, 2),
            "Eenheid": "EUR M (OVW)",
            "Toelichting": f"K*={K_st_sens:.2f} MW | E[NPV_nu]=EUR {npv_n_sens:.2f}M vs E[NPV_wacht]=EUR {npv_w_sens:.2f}M",
        },
    ])

    policies = build_dynamic_policies(cfg, task3_res, uitbreidingen_B, D1_t, D_tot_t)

    return {
        "PV_CA": PV_CA,
        "PV_CB": PV_CB,
        "delta_NPV_timing": delta_NPV_timing,
        "uitbreidingen_B": uitbreidingen_B,
        "df_expansion": df_expansion,
        "policies": policies,
        "A_T": A_T,
        "A_Tm1": A_Tm1,
        "A_Tm1_shift": A_Tm1_shift,
        "CR": CR,
        "K0": K0,
        "K_star": K_star,
        "delta_K_star": delta_K_star,
        "C_nu": C_nu,
        "E_PV_Pi_nu": E_PV_Pi_nu,
        "E_NPV_nu": E_NPV_nu,
        "E_NPV_wacht": E_NPV_wacht,
        "OVW": OVW,
        "df_ovw_scenarios": df_ovw_scenarios,
        "df_sensitivity": df_sensitivity,
    }


def plot_timing_capacity(cfg: dict, task3_res: dict, task4_res: dict, filepath: str) -> None:
    """Plot de verwachte totale vraagcurve tegenover Alternatief A en B."""
    years = task3_res["df_projection"]["Jaar"].values
    D_tot = task3_res["df_projection"]["Totaal"].values

    cap_A = np.sum([task4_res["policies"]["UitbreidingA"][s] for s in cfg["streams"]], axis=0)
    cap_B = np.sum([task4_res["policies"]["UitbreidingB"][s] for s in cfg["streams"]], axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, D_tot, marker="o", color="#1F3B5C", linewidth=2.2, label="Verwachte totale vraag D_t (MW)")
    ax.step(years, cap_A, where="mid", color="#7F7F7F", linestyle="--", linewidth=2.0,
            label=f"Alternatief A (PV CapEx = €{task4_res['PV_CA']:.2f}M)")
    ax.step(years, cap_B, where="mid", color="#D62728", linewidth=2.4,
            label=f"Alternatief B - Gefaseerd (PV CapEx = €{task4_res['PV_CB']:.2f}M)")

    ax.set_title("Taak 4: Verwachte vraag vs. Uitbreidingsbeleid (Alternatief A vs. B)", fontweight="bold")
    ax.set_xlabel("Jaar")
    ax.set_ylabel("Capaciteit / Vraag (MW)")
    ax.set_xticks(years)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(filepath, dpi=200)
    plt.close(fig)


# =============================================================================
# 5. TAAK 5: EVALUATIE MET MONTE CARLO-SIMULATIE
# =============================================================================
def generate_demand_paths(
    cfg: dict,
    n_paths: int,
    scenario_overrides: dict | None = None,
    seed_offset: int = 0,
) -> dict[str, np.ndarray]:
    """
    Genereert n_paths onafhankelijke vraagpaden over T jaar per vraagstroom.
    Negatieve trekkingen worden op 0 gezet (np.maximum(0.0, ...)).
    """
    rng = np.random.default_rng(cfg["simulation"]["seed"] + seed_offset)
    T = cfg["T"]
    years = np.arange(1, T + 1)
    overrides = scenario_overrides or {}

    demand = {}
    for name, base_params in cfg["streams"].items():
        params = {**base_params, **overrides.get(name, {})}
        mu_t = params["mu_y1"] * (1.0 + params["g"]) ** (years - 1)
        sigma_t = params["CV"] * mu_t
        draws = rng.normal(loc=mu_t, scale=sigma_t, size=(n_paths, T))
        demand[name] = np.maximum(0.0, draws)
    return demand


def export_demand_paths_to_csv(demand: dict[str, np.ndarray], filepath: str) -> pd.DataFrame:
    """Slaat gegenereerde vraagpaden op als CSV voor hergebruik en transparantie."""
    records = []
    n_paths, T = next(iter(demand.values())).shape
    for p in range(n_paths):
        for t in range(T):
            row = {"Pad": p + 1, "Jaar": t + 1}
            tot = 0.0
            for name, arr in demand.items():
                val = float(arr[p, t])
                row[f"Vraag_{name}_MW"] = round(val, 4)
                tot += val
            row["Vraag_Totaal_MW"] = round(tot, 4)
            records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(filepath, index=False)
    return df


def evaluate_policy(
    cfg: dict,
    policy_caps: dict[str, list[float]],
    demand: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evalueert een toegewezen capaciteitsbeleid (K_{i,t}) op een set vraagpaden.
    Kasstromen in jaar t (1..T) worden verdisconteerd met 1/(1+r)^t;
    CapEx-stappen aan het begin van jaar t met 1/(1+r)^(t-1).
    """
    T = cfg["T"]
    r = cfg["r"]
    c_K = cfg["c_K"]
    c_fix = cfg["c_fix"]

    years = np.arange(1, T + 1)
    df_cashflows = (1.0 + r) ** (-years)
    df_capex = (1.0 + r) ** (-(years - 1))

    n_paths = next(iter(demand.values())).shape[0]
    stream_names = list(cfg["streams"].keys())

    per_path_rows = []
    tot_npv_paths = np.zeros(n_paths)
    tot_sales_paths = np.zeros((n_paths, T))
    tot_shortage_paths = np.zeros((n_paths, T))
    tot_demand_paths = np.zeros((n_paths, T))
    tot_cap_vec = np.zeros(T)
    tot_pv_capex = c_fix

    for name in stream_names:
        s = cfg["streams"][name]
        D = demand[name]
        K = np.asarray(policy_caps[name], dtype=float)
        if K.shape != (T,):
            raise ValueError(f"Capaciteitsvector voor {name} moet lengte {T} hebben.")

        delta_K = np.empty(T, dtype=float)
        delta_K[0] = K[0]
        delta_K[1:] = np.maximum(0.0, np.diff(K))
        pv_capex = float(np.sum(c_K * delta_K * df_capex))

        sales = np.minimum(D, K[None, :])
        shortage = np.maximum(0.0, D - K[None, :])
        annual_profit = s["m"] * sales - s["c_p"] * shortage
        pv_profit = annual_profit @ df_cashflows
        npv = pv_profit - pv_capex

        tot_npv_paths += npv
        tot_sales_paths += sales
        tot_shortage_paths += shortage
        tot_demand_paths += D
        tot_cap_vec += K
        tot_pv_capex += pv_capex

        for p in range(n_paths):
            sum_d = float(np.sum(D[p]))
            sum_s = float(np.sum(sales[p]))
            sum_sh = float(np.sum(shortage[p]))
            fill_rate = (sum_s / sum_d) if sum_d > 0 else 1.0
            csl = float(np.mean(D[p] <= K))
            avg_util = float(np.mean(sales[p] / np.where(K > 0, K, np.nan)))

            per_path_rows.append({
                "Pad": p + 1,
                "Stroom": name,
                "Gem_Vraag_MW": float(np.mean(D[p])),
                "Gem_Verkoop_MW": float(np.mean(sales[p])),
                "Gem_Tekort_MW": float(np.mean(shortage[p])),
                "Totaal_Tekort_MWjr": sum_sh,
                "Fill_Rate_%": fill_rate * 100.0,
                "Cycle_Service_Level_%": csl * 100.0,
                "Gem_Bezettingsgraad_%": avg_util * 100.0,
                "PV_CapEx_MEUR": pv_capex,
                "NPV_MEUR": float(npv[p]),
            })

    tot_npv_paths -= c_fix
    for p in range(n_paths):
        sum_d = float(np.sum(tot_demand_paths[p]))
        sum_s = float(np.sum(tot_sales_paths[p]))
        sum_sh = float(np.sum(tot_shortage_paths[p]))
        fill_rate = (sum_s / sum_d) if sum_d > 0 else 1.0
        csl = float(np.mean(tot_shortage_paths[p] <= 1e-9))
        avg_util = float(np.mean(tot_sales_paths[p] / np.where(tot_cap_vec > 0, tot_cap_vec, np.nan)))

        per_path_rows.append({
            "Pad": p + 1,
            "Stroom": "Totaal_SG6",
            "Gem_Vraag_MW": float(np.mean(tot_demand_paths[p])),
            "Gem_Verkoop_MW": float(np.mean(tot_sales_paths[p])),
            "Gem_Tekort_MW": float(np.mean(tot_shortage_paths[p])),
            "Totaal_Tekort_MWjr": sum_sh,
            "Fill_Rate_%": fill_rate * 100.0,
            "Cycle_Service_Level_%": csl * 100.0,
            "Gem_Bezettingsgraad_%": avg_util * 100.0,
            "PV_CapEx_MEUR": tot_pv_capex,
            "NPV_MEUR": float(tot_npv_paths[p]),
        })

    df_paths = pd.DataFrame(per_path_rows)
    df_summary = (
        df_paths.groupby("Stroom", sort=False)
        .agg(
            Gem_Vraag_MW=("Gem_Vraag_MW", "mean"),
            Gem_Verkoop_MW=("Gem_Verkoop_MW", "mean"),
            Gem_Tekort_MW=("Gem_Tekort_MW", "mean"),
            Fill_Rate_pct=("Fill_Rate_%", "mean"),
            CSL_pct=("Cycle_Service_Level_%", "mean"),
            Bezettingsgraad_pct=("Gem_Bezettingsgraad_%", "mean"),
            PV_CapEx_MEUR=("PV_CapEx_MEUR", "first"),
            Gem_NPV_MEUR=("NPV_MEUR", "mean"),
            Std_NPV_MEUR=("NPV_MEUR", "std"),
            Min_NPV_MEUR=("NPV_MEUR", "min"),
            Max_NPV_MEUR=("NPV_MEUR", "max"),
            Kans_Positieve_NPV_pct=("NPV_MEUR", lambda x: float(np.mean(x > 0) * 100.0)),
        )
        .reset_index()
    )
    return df_paths, df_summary


def run_task5_simulation(cfg: dict, policies: dict[str, dict[str, list[float]]]) -> dict:
    """Voert de volledige Monte Carlo-simulatie (10 paden + stresstests + 10.000 check) uit."""
    sim_cfg = cfg["simulation"]
    first_sc = next(iter(sim_cfg["scenarios"]))

    demand_base_10 = generate_demand_paths(
        cfg,
        n_paths=sim_cfg["n_paths_report"],
        scenario_overrides=sim_cfg["scenarios"][first_sc],
        seed_offset=0,
    )
    df_demand_csv = export_demand_paths_to_csv(demand_base_10, cfg["outputs"]["paths_csv"])

    all_path_dfs = []
    all_summary_dfs = []
    for sc_idx, (sc_name, sc_overrides) in enumerate(sim_cfg["scenarios"].items()):
        if sc_idx == 0:
            demand_sc = demand_base_10
        else:
            demand_sc = generate_demand_paths(
                cfg,
                n_paths=sim_cfg["n_paths_report"],
                scenario_overrides=sc_overrides,
                seed_offset=sc_idx * sim_cfg["seed_offset_stress_step"],
            )

        for pol_name, pol_caps in policies.items():
            df_p, df_s = evaluate_policy(cfg, pol_caps, demand_sc)
            df_p.insert(0, "Beleid", pol_name)
            df_p.insert(0, "Scenario", sc_name)
            df_s.insert(0, "Beleid", pol_name)
            df_s.insert(0, "Scenario", sc_name)
            all_path_dfs.append(df_p)
            all_summary_dfs.append(df_s)

    df_all_paths = pd.concat(all_path_dfs, ignore_index=True)
    df_all_summary = pd.concat(all_summary_dfs, ignore_index=True)

    # Stabiliteitscontrole op N=10.000 paden
    demand_base_mc = generate_demand_paths(
        cfg,
        n_paths=sim_cfg["n_paths_mc_check"],
        scenario_overrides=sim_cfg["scenarios"][first_sc],
        seed_offset=sim_cfg["seed_offset_mc"],
    )
    mc_summaries = []
    for pol_name, pol_caps in policies.items():
        _, df_s_mc = evaluate_policy(cfg, pol_caps, demand_base_mc)
        df_s_mc.insert(0, "Beleid", pol_name)
        df_s_mc.insert(0, "Scenario", f"Basis_MC_{sim_cfg['n_paths_mc_check']}")
        mc_summaries.append(df_s_mc)
    df_mc_summary = pd.concat(mc_summaries, ignore_index=True)

    return {
        "demand_base_10": demand_base_10,
        "df_demand_csv": df_demand_csv,
        "df_all_paths": df_all_paths,
        "df_all_summary": df_all_summary,
        "df_mc_summary": df_mc_summary,
    }


def plot_demand_paths(
    cfg: dict,
    demand_base: dict[str, np.ndarray],
    policies: dict[str, dict[str, list[float]]],
    policy_name: str,
    filepath: str,
) -> None:
    """Plot de gesimuleerde basis-vraagpaden tegenover de beschikbare capaciteit."""
    years = np.arange(1, cfg["T"] + 1)
    policy_caps = policies[policy_name]
    stream_names = list(cfg["streams"].keys())

    fig, axes = plt.subplots(1, len(stream_names), figsize=(12, 5), sharey=False)
    if len(stream_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, stream_names):
        arr = demand_base[name]
        for p in range(arr.shape[0]):
            ax.plot(
                years, arr[p], color="#4C78A8", alpha=0.45, linewidth=1.2,
                label="Gesimuleerde paden" if p == 0 else None,
            )

        ax.plot(
            years, np.mean(arr, axis=0), color="#1F3B5C", linewidth=2.2,
            linestyle="--", label="Gemiddelde gesimuleerde vraag",
        )
        ax.step(
            years, policy_caps[name], where="mid", color="#D62728", linewidth=2.4,
            label=f"Capaciteit ({policy_name})",
        )

        ax.set_title(cfg["streams"][name]["label"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Jaar")
        ax.set_ylabel("Vermogen (MW)")
        ax.set_xticks(years)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="upper left")

    sim_cfg = cfg["simulation"]
    fig.suptitle(
        f"Equinix SG6 - Gesimuleerde vraagpaden (N={sim_cfg['n_paths_report']}, seed={sim_cfg['seed']})",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(filepath, dpi=200)
    plt.close(fig)


def plot_npv_stresstest(
    df_all_paths: pd.DataFrame,
    planned_npv_total: float,
    policy_name: str,
    filepath: str,
) -> None:
    """Boxplot van de gerealiseerde totale SG6-NPV over alle stresstest-scenario's."""
    sub = df_all_paths[
        (df_all_paths["Beleid"] == policy_name) & (df_all_paths["Stroom"] == "Totaal_SG6")
    ]
    scenarios = list(sub["Scenario"].unique())
    data = [sub.loc[sub["Scenario"] == sc, "NPV_MEUR"].values for sc in scenarios]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(data, tick_labels=scenarios, patch_artist=True)
    for box in bp["boxes"]:
        box.set(facecolor="#A6CEE3", edgecolor="#1F3B5C", linewidth=1.3)
    for median in bp["medians"]:
        median.set(color="#D62728", linewidth=2.0)

    ax.axhline(
        planned_npv_total, color="#2CA02C", linestyle="--", linewidth=1.8,
        label=f"Geplande analytische NPV Taak 3 (€{planned_npv_total:.2f}M)",
    )
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.0)

    ax.set_title(f"Stresstest Gerealiseerde NPV (Totaal SG6) - {policy_name}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Gerealiseerde NPV (EUR miljoen)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="best")
    plt.xticks(rotation=12)
    plt.tight_layout()
    plt.savefig(filepath, dpi=200)
    plt.close(fig)


# =============================================================================
# 6. TAAK 6: HERBEKIJKEN MET FLEXIBILITEIT (ALLOCATION FLEXIBILITY)
# =============================================================================
def generate_correlated_demand_paths(
    cfg: dict,
    n_paths: int,
    rho: float,
    seed_offset: int,
) -> dict[str, np.ndarray]:
    """
    Genereert n_paths gecorreleerde vraagpaden over T jaar voor Cloud en AI.
    Bij rho = 0.0 levert dit exact dezelfde trekkingen op als generate_demand_paths.
    """
    if not (-1.0 <= rho <= 1.0):
        raise ValueError("Correlatie rho moet tussen -1 en 1 liggen.")

    rng = np.random.default_rng(cfg["simulation"]["seed"] + seed_offset)
    T = cfg["T"]
    years = np.arange(1, T + 1)

    z_cloud = rng.standard_normal(size=(n_paths, T))
    z_orth = rng.standard_normal(size=(n_paths, T))
    z_ai = rho * z_cloud + np.sqrt(1.0 - rho ** 2) * z_orth

    z_map = {"Cloud": z_cloud, "AI": z_ai}
    demand = {}
    for name, params in cfg["streams"].items():
        mu_t = params["mu_y1"] * (1.0 + params["g"]) ** (years - 1)
        sigma_t = params["CV"] * mu_t
        demand[name] = np.maximum(0.0, mu_t[None, :] + sigma_t[None, :] * z_map[name])
    return demand


def evaluate_flexible_portfolio(
    cfg: dict,
    k_ded_cloud: float,
    k_ded_ai: float,
    k_flex: float,
    c_flex: float,
    demand: dict[str, np.ndarray],
) -> dict:
    """
    Evalueert een statisch portfolio (K_ded_Cloud, K_ded_AI, K_flex) op t=0
    via de Rule of Thumb voor de inner loop (Hoofdstuk 6):
      1. Vul eerst de dedicated capaciteit per stroom maximaal op.
      2. Wijs de flexibele capaciteit toe aan de resterende onbediende vraag,
         geprioriteerd op hoogste totale contributie per MW (m_i + c_p,i).
    """
    T = cfg["T"]
    r = cfg["r"]
    c_ded = cfg["c_K"]
    c_fix = cfg["c_fix"]

    years = np.arange(1, T + 1)
    df_cashflows = (1.0 + r) ** (-years)

    D_c = demand["Cloud"]
    D_a = demand["AI"]
    n_paths = D_c.shape[0]

    s_c = cfg["streams"]["Cloud"]
    s_a = cfg["streams"]["AI"]

    x_ded_c = np.minimum(D_c, k_ded_cloud)
    x_ded_a = np.minimum(D_a, k_ded_ai)

    unmet_c = np.maximum(0.0, D_c - k_ded_cloud)
    unmet_a = np.maximum(0.0, D_a - k_ded_ai)

    val_c = s_c["m"] + s_c["c_p"]
    val_a = s_a["m"] + s_a["c_p"]

    if val_c >= val_a:
        x_flex_c = np.minimum(unmet_c, k_flex)
        rem_flex = np.maximum(0.0, k_flex - x_flex_c)
        x_flex_a = np.minimum(unmet_a, rem_flex)
    else:
        x_flex_a = np.minimum(unmet_a, k_flex)
        rem_flex = np.maximum(0.0, k_flex - x_flex_a)
        x_flex_c = np.minimum(unmet_c, rem_flex)

    sales_c = x_ded_c + x_flex_c
    sales_a = x_ded_a + x_flex_a
    shortage_c = np.maximum(0.0, D_c - sales_c)
    shortage_a = np.maximum(0.0, D_a - sales_a)

    annual_profit = (
        s_c["m"] * sales_c - s_c["c_p"] * shortage_c
        + s_a["m"] * sales_a - s_a["c_p"] * shortage_a
    )
    pv_profit = annual_profit @ df_cashflows
    capex = c_fix + c_ded * (k_ded_cloud + k_ded_ai) + c_flex * k_flex
    npv_paths = pv_profit - capex

    tot_cap = k_ded_cloud + k_ded_ai + k_flex
    tot_sales = sales_c + sales_a
    tot_demand = D_c + D_a
    tot_shortage = shortage_c + shortage_a

    path_shortage_mw = np.mean(tot_shortage, axis=1)
    path_fill_rate_pct = np.where(
        np.sum(tot_demand, axis=1) > 0,
        np.sum(tot_sales, axis=1) / np.sum(tot_demand, axis=1) * 100.0,
        100.0,
    )
    path_csl_pct = np.mean(tot_shortage <= 1e-9, axis=1) * 100.0
    path_util_pct = (
        np.mean(tot_sales / tot_cap, axis=1) * 100.0
        if tot_cap > 0 else np.zeros(n_paths)
    )

    return {
        "K_ded_Cloud": k_ded_cloud,
        "K_ded_AI": k_ded_ai,
        "K_flex": k_flex,
        "K_totaal": tot_cap,
        "Aandeel_Flex_pct": (k_flex / tot_cap * 100.0) if tot_cap > 0 else 0.0,
        "CapEx_MEUR": capex,
        "Gem_NPV_MEUR": float(np.mean(npv_paths)),
        "Std_NPV_MEUR": float(np.std(npv_paths)),
        "Min_NPV_MEUR": float(np.min(npv_paths)),
        "Max_NPV_MEUR": float(np.max(npv_paths)),
        "Fill_Rate_Totaal_pct": float(np.sum(tot_sales) / np.sum(tot_demand) * 100.0),
        "CSL_Totaal_pct": float(np.mean(tot_shortage <= 1e-9) * 100.0),
        "Bezettingsgraad_Totaal_pct": float(np.mean(tot_sales / tot_cap) * 100.0) if tot_cap > 0 else 0.0,
        "Gem_Tekort_MW": float(np.mean(tot_shortage)),
        "npv_paths": npv_paths,
        "path_shortage_mw": path_shortage_mw,
        "path_fill_rate_pct": path_fill_rate_pct,
        "path_csl_pct": path_csl_pct,
        "path_util_pct": path_util_pct,
    }


def optimize_capacity_mix(
    cfg: dict,
    c_flex: float,
    demand: dict[str, np.ndarray],
    k1_ref: float,
    k2_ref: float,
    allow_flex: bool = True,
) -> dict:
    """
    Outer loop optimalisatie: zoekt (K_ded_Cloud, K_ded_AI, K_flex) >= 0
    die de verwachte NPV maximaliseert op de gegeven vraagpaden.
    Beginwaarden worden dynamisch geschaald vanaf (k1_ref, k2_ref) uit Taak 3.
    """
    flex_cfg = cfg["flexibility"]
    tol = flex_cfg["opt_tol"]

    if not allow_flex:
        def obj_ded(x):
            if x[0] < 0.0 or x[1] < 0.0:
                return 1e12
            res = evaluate_flexible_portfolio(cfg, x[0], x[1], 0.0, c_flex, demand)
            return -res["Gem_NPV_MEUR"]

        starts_ded = [
            (k1_ref, k2_ref),
            (0.9 * k1_ref, 0.8 * k2_ref),
            (1.1 * k1_ref, 1.1 * k2_ref),
        ]
        best = None
        for init in starts_ded:
            opt = minimize(
                obj_ded, x0=init, method="Nelder-Mead",
                options={"xatol": tol, "fatol": tol, "maxiter": flex_cfg["opt_maxiter_ded"]},
            )
            if best is None or opt.fun < best.fun:
                best = opt
        k1, k2 = np.maximum(0.0, best.x)
        return evaluate_flexible_portfolio(cfg, float(k1), float(k2), 0.0, c_flex, demand)

    def obj_flex(x):
        if x[0] < 0.0 or x[1] < 0.0 or x[2] < 0.0:
            return 1e12
        res = evaluate_flexible_portfolio(cfg, x[0], x[1], x[2], c_flex, demand)
        return -res["Gem_NPV_MEUR"]

    starts_flex = [
        (0.9 * k1_ref, 0.8 * k2_ref, 0.15 * (k1_ref + k2_ref)),
        (0.8 * k1_ref, 0.6 * k2_ref, 0.30 * (k1_ref + k2_ref)),
        (k1_ref, k2_ref, 0.02 * (k1_ref + k2_ref)),
        (0.5 * k1_ref, 0.4 * k2_ref, 0.55 * (k1_ref + k2_ref)),
    ]
    best = None
    for init in starts_flex:
        opt = minimize(
            obj_flex, x0=init, method="Nelder-Mead",
            options={"xatol": tol, "fatol": tol, "maxiter": flex_cfg["opt_maxiter_flex"]},
        )
        if best is None or opt.fun < best.fun:
            best = opt

    k1, k2, kflex = np.maximum(0.0, best.x)
    if kflex < flex_cfg["min_flex_threshold"]:
        kflex = 0.0
    return evaluate_flexible_portfolio(cfg, float(k1), float(k2), float(kflex), c_flex, demand)


def compare_on_10_task5_paths(
    cfg: dict,
    opt_ded: dict,
    opt_flex: dict,
    c_flex: float,
    demand_base_10: dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Laat zowel het geoptimaliseerde dedicated ontwerp als het flexibele ontwerp lopen
    op exact dezelfde 10 basis-vraagpaden als Taak 5.
    """
    n_paths = demand_base_10["Cloud"].shape[0]
    res_ded_10 = evaluate_flexible_portfolio(
        cfg, opt_ded["K_ded_Cloud"], opt_ded["K_ded_AI"], 0.0, c_flex, demand_base_10
    )
    res_flex_10 = evaluate_flexible_portfolio(
        cfg, opt_flex["K_ded_Cloud"], opt_flex["K_ded_AI"], opt_flex["K_flex"], c_flex, demand_base_10
    )

    rows = []
    for p in range(n_paths):
        npv_d = float(res_ded_10["npv_paths"][p])
        npv_f = float(res_flex_10["npv_paths"][p])
        rows.append({
            "Pad": str(p + 1),
            "NPV_Dedicated_MEUR": npv_d,
            "NPV_Flexibel_MEUR": npv_f,
            "Verschil_NPV_MEUR": npv_f - npv_d,
            "Gem_Tekort_Ded_MW": float(res_ded_10["path_shortage_mw"][p]),
            "Gem_Tekort_Flex_MW": float(res_flex_10["path_shortage_mw"][p]),
            "Fill_Rate_Ded_pct": float(res_ded_10["path_fill_rate_pct"][p]),
            "Fill_Rate_Flex_pct": float(res_flex_10["path_fill_rate_pct"][p]),
            "CSL_Ded_pct": float(res_ded_10["path_csl_pct"][p]),
            "CSL_Flex_pct": float(res_flex_10["path_csl_pct"][p]),
            "Bezetting_Ded_pct": float(res_ded_10["path_util_pct"][p]),
            "Bezetting_Flex_pct": float(res_flex_10["path_util_pct"][p]),
        })

    df_10 = pd.DataFrame(rows)
    avg_row = {col: float(df_10[col].mean()) for col in df_10.columns if col != "Pad"}
    avg_row["Pad"] = f"Gemiddelde_{n_paths}_Paden"
    return pd.concat([df_10, pd.DataFrame([avg_row])], ignore_index=True)


def run_task6_flexibility(
    cfg: dict,
    task3_res: dict,
    demand_base_10: dict[str, np.ndarray],
    progress_cb=None,
) -> dict:
    """Voert de volledige rekenanalyse voor Taak 6 uit."""
    flex_cfg = cfg["flexibility"]
    sim_cfg = cfg["simulation"]
    rho_base = flex_cfg["rho"]
    prem_base = flex_cfg["flex_premium_base"]
    c_ded = cfg["c_K"]
    c_flex_base = c_ded * (1.0 + prem_base)

    rd = cfg["timing"]["round_decimals"]
    k1_ref = task3_res["streams"]["Cloud"]["K_star_MW"]
    k2_ref = task3_res["streams"]["AI"]["K_star_MW"]
    if rd is not None:
        k1_ref = round(k1_ref, rd)
        k2_ref = round(k2_ref, rd)

    if progress_cb:
        progress_cb("Taak 6: basisoptimalisatie dedicated/flexibel")
    demand_mc_corr = generate_correlated_demand_paths(
        cfg, n_paths=sim_cfg["n_paths_mc_check"], rho=rho_base, seed_offset=sim_cfg["seed_offset_mc"]
    )

    opt_ded = optimize_capacity_mix(
        cfg, c_flex=c_flex_base, demand=demand_mc_corr, k1_ref=k1_ref, k2_ref=k2_ref, allow_flex=False
    )
    opt_flex = optimize_capacity_mix(
        cfg, c_flex=c_flex_base, demand=demand_mc_corr, k1_ref=k1_ref, k2_ref=k2_ref, allow_flex=True
    )
    ref_taak3_sim = evaluate_flexible_portfolio(cfg, k1_ref, k2_ref, 0.0, c_flex_base, demand_mc_corr)

    comparison_rows = []
    for label, res in [
        (f"Taak 3 (vast {k1_ref:.2f} / {k2_ref:.2f} MW)", ref_taak3_sim),
        ("Geoptimaliseerd Dedicated (K_flex=0)", opt_ded),
        (f"Geoptimaliseerd Flexibel (+{prem_base * 100:.0f}% CapEx, rho={rho_base:.2f})", opt_flex),
    ]:
        comparison_rows.append({
            "Ontwerp": label,
            "K_ded_Cloud_MW": res["K_ded_Cloud"],
            "K_ded_AI_MW": res["K_ded_AI"],
            "K_flex_MW": res["K_flex"],
            "Totale_Capaciteit_MW": res["K_totaal"],
            "Aandeel_Flex_pct": res["Aandeel_Flex_pct"],
            "CapEx_MEUR": res["CapEx_MEUR"],
            "Gem_NPV_MEUR": res["Gem_NPV_MEUR"],
            "Std_NPV_MEUR": res["Std_NPV_MEUR"],
            "Fill_Rate_pct": res["Fill_Rate_Totaal_pct"],
            "CSL_pct": res["CSL_Totaal_pct"],
            "Bezettingsgraad_pct": res["Bezettingsgraad_Totaal_pct"],
        })
    df_comparison = pd.DataFrame(comparison_rows)

    # Gevoeligheid meerprijs & breakeven
    premium_rows = []
    max_prem_pct = 0.0
    for prem in flex_cfg["premium_grid"]:
        if progress_cb:
            progress_cb(f"Taak 6: meerprijs +{prem * 100:.0f}%")
        c_f = c_ded * (1.0 + prem)
        res_p = optimize_capacity_mix(
            cfg, c_flex=c_f, demand=demand_mc_corr, k1_ref=k1_ref, k2_ref=k2_ref, allow_flex=True
        )
        winst_tov_ded = res_p["Gem_NPV_MEUR"] - opt_ded["Gem_NPV_MEUR"]
        if res_p["K_flex"] > flex_cfg["min_flex_threshold"] and winst_tov_ded > 0:
            max_prem_pct = prem * 100.0
        premium_rows.append({
            "Meerprijs_pct": prem * 100.0,
            "c_flex_MEUR_MW": c_f,
            "Meerprijs_MEUR_MW": c_f - c_ded,
            "K_ded_Cloud_MW": res_p["K_ded_Cloud"],
            "K_ded_AI_MW": res_p["K_ded_AI"],
            "K_flex_MW": res_p["K_flex"],
            "Totale_Capaciteit_MW": res_p["K_totaal"],
            "Gem_NPV_MEUR": res_p["Gem_NPV_MEUR"],
            "Meerwaarde_tov_Dedicated_MEUR": winst_tov_ded,
        })
    df_premium = pd.DataFrame(premium_rows)

    breakeven_pct = max_prem_pct
    for i in range(len(df_premium) - 1):
        v0 = df_premium.loc[i, "Meerwaarde_tov_Dedicated_MEUR"]
        v1 = df_premium.loc[i + 1, "Meerwaarde_tov_Dedicated_MEUR"]
        if v0 > 0 and v1 <= 1e-3:
            p0 = df_premium.loc[i, "Meerprijs_pct"]
            p1 = df_premium.loc[i + 1, "Meerprijs_pct"]
            if abs(v0 - v1) > 1e-6:
                breakeven_pct = p0 + (p1 - p0) * (v0 / (v0 - v1))
            break

    # Gevoeligheid correlatie (rho)
    rho_rows = []
    for r_val in flex_cfg["rho_sensitivity"]:
        if progress_cb:
            progress_cb(f"Taak 6: correlatie rho={r_val:.2f}")
        d_r = generate_correlated_demand_paths(
            cfg, n_paths=sim_cfg["n_paths_mc_check"], rho=r_val, seed_offset=sim_cfg["seed_offset_mc"]
        )
        ded_r = optimize_capacity_mix(
            cfg, c_flex=c_flex_base, demand=d_r, k1_ref=k1_ref, k2_ref=k2_ref, allow_flex=False
        )
        flx_r = optimize_capacity_mix(
            cfg, c_flex=c_flex_base, demand=d_r, k1_ref=k1_ref, k2_ref=k2_ref, allow_flex=True
        )
        rho_rows.append({
            "Correlatie_rho": r_val,
            "K_ded_Cloud_MW": flx_r["K_ded_Cloud"],
            "K_ded_AI_MW": flx_r["K_ded_AI"],
            "K_flex_MW": flx_r["K_flex"],
            "Totale_Capaciteit_MW": flx_r["K_totaal"],
            "NPV_Dedicated_MEUR": ded_r["Gem_NPV_MEUR"],
            "NPV_Flexibel_MEUR": flx_r["Gem_NPV_MEUR"],
            "Waarde_Flexibiliteit_MEUR": flx_r["Gem_NPV_MEUR"] - ded_r["Gem_NPV_MEUR"],
        })
    df_rho = pd.DataFrame(rho_rows)

    df_10paths_kpis = compare_on_10_task5_paths(
        cfg, opt_ded=opt_ded, opt_flex=opt_flex, c_flex=c_flex_base, demand_base_10=demand_base_10
    )

    return {
        "opt_ded": opt_ded,
        "opt_flex": opt_flex,
        "breakeven_pct": breakeven_pct,
        "breakeven_meur_mw": c_ded * (breakeven_pct / 100.0),
        "df_comparison": df_comparison,
        "df_premium": df_premium,
        "df_rho": df_rho,
        "df_10paths_kpis": df_10paths_kpis,
    }


def plot_taak6_premium(df_premium: pd.DataFrame, breakeven_pct: float, filepath: str) -> None:
    """Plot optimale capaciteitsmix en NPV-meerwaarde i.f.v. de meerprijs voor flexibiliteit."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    x = df_premium["Meerprijs_pct"]
    ax1.plot(x, df_premium["K_ded_Cloud_MW"], marker="o", label="K_ded Cloud (MW)")
    ax1.plot(x, df_premium["K_ded_AI_MW"], marker="s", label="K_ded AI (MW)")
    ax1.plot(x, df_premium["K_flex_MW"], marker="^", linewidth=2.2, color="#D62728", label="K_flex (MW)")
    ax1.plot(x, df_premium["Totale_Capaciteit_MW"], linestyle="--", color="black", label="Totale capaciteit (MW)")
    ax1.axvline(breakeven_pct, color="gray", linestyle=":", label=f"Max meerprijs ≈ {breakeven_pct:.1f}%")
    ax1.set_title("Optimale capaciteitsmix per meerprijs", fontweight="bold")
    ax1.set_xlabel("Meerprijs flexibele capaciteit (%)")
    ax1.set_ylabel("Capaciteit (MW)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.plot(x, df_premium["Meerwaarde_tov_Dedicated_MEUR"], marker="o", linewidth=2.2, color="#2CA02C")
    ax2.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax2.axvline(breakeven_pct, color="gray", linestyle=":", label=f"Breakeven ≈ {breakeven_pct:.1f}%")
    ax2.set_title("Extra E[NPV] t.o.v. puur dedicated", fontweight="bold")
    ax2.set_xlabel("Meerprijs flexibele capaciteit (%)")
    ax2.set_ylabel("Meerwaarde E[NPV] (EUR miljoen)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filepath, dpi=200)
    plt.close(fig)


# =============================================================================
# 7. TAAK 7: OVERZICHTSTABEL "WAT VERANDERDE ER" & EXCEL-EXPORT
# =============================================================================
def build_parameters_table(cfg: dict) -> pd.DataFrame:
    """Bouwt een overzichtstabel van alle centrale invoerparameters uit CONFIG."""
    rows = [
        {"Parameter": "T", "Waarde": cfg["T"], "Eenheid": "jaar", "Beschrijving": "Economische levensduur / horizon"},
        {"Parameter": "r", "Waarde": cfg["r"], "Eenheid": "-", "Beschrijving": "Discontovoet (WACC)"},
        {"Parameter": "c_fix", "Waarde": cfg["c_fix"], "Eenheid": "EUR M", "Beschrijving": "Vaste investeringskost"},
        {"Parameter": "c_K", "Waarde": cfg["c_K"], "Eenheid": "EUR M / MW", "Beschrijving": "Variabele CapEx dedicated"},
    ]
    for name, s in cfg["streams"].items():
        rows.extend([
            {"Parameter": f"{name}.mu_y1", "Waarde": s["mu_y1"], "Eenheid": "MW", "Beschrijving": f"Startvraag jaar 1 ({name})"},
            {"Parameter": f"{name}.g", "Waarde": s["g"], "Eenheid": "-", "Beschrijving": f"Jaarlijkse groeivoet ({name})"},
            {"Parameter": f"{name}.CV", "Waarde": s["CV"], "Eenheid": "-", "Beschrijving": f"Variatiecoëfficiënt ({name})"},
            {"Parameter": f"{name}.m", "Waarde": s["m"], "Eenheid": "EUR M / MW / jr", "Beschrijving": f"Contributiemarge ({name})"},
            {"Parameter": f"{name}.c_p", "Waarde": s["c_p"], "Eenheid": "EUR M / MW / jr", "Beschrijving": f"Tekort-/strafkost ({name})"},
        ])

    t_cfg = cfg["timing"]
    sim_cfg = cfg["simulation"]
    flex_cfg = cfg["flexibility"]
    rows.extend([
        {"Parameter": "timing.K_max", "Waarde": t_cfg["K_max"], "Eenheid": "MW", "Beschrijving": "Volledige uitbouwcapaciteit SG6"},
        {"Parameter": "timing.K_init_B", "Waarde": t_cfg["K_init_B"], "Eenheid": "MW", "Beschrijving": "Startcapaciteit gefaseerd beleid B"},
        {"Parameter": "timing.step_B", "Waarde": t_cfg["step_B"], "Eenheid": "MW", "Beschrijving": "Uitbreidingsmodule beleid B"},
        {"Parameter": "simulation.seed", "Waarde": sim_cfg["seed"], "Eenheid": "-", "Beschrijving": "Vaste random seed"},
        {"Parameter": "simulation.n_paths_report", "Waarde": sim_cfg["n_paths_report"], "Eenheid": "paden", "Beschrijving": "Aantal rapportage-vraagpaden"},
        {"Parameter": "simulation.n_paths_mc_check", "Waarde": sim_cfg["n_paths_mc_check"], "Eenheid": "paden", "Beschrijving": "Aantal Monte Carlo stabiliteitspaden"},
        {"Parameter": "flexibility.rho", "Waarde": flex_cfg["rho"], "Eenheid": "-", "Beschrijving": "Correlatie Cloud vs. AI"},
        {"Parameter": "flexibility.flex_premium_base", "Waarde": flex_cfg["flex_premium_base"], "Eenheid": "-", "Beschrijving": "Meerprijs flexibele capaciteit t.o.v. c_K"},
    ])
    return pd.DataFrame(rows)


def build_task7_comparison(task6_res: dict) -> pd.DataFrame:
    """Vergelijkt Deel I (Geoptimaliseerd Dedicated) met Deel II (Geoptimaliseerd Flexibel)."""
    ded = task6_res["opt_ded"]
    flx = task6_res["opt_flex"]

    metrics = [
        ("K_ded_Cloud (MW)", "K_ded_Cloud", 2),
        ("K_ded_AI (MW)", "K_ded_AI", 2),
        ("K_flex (MW)", "K_flex", 2),
        ("Totale capaciteit K_tot (MW)", "K_totaal", 2),
        ("Aandeel flexibel (%)", "Aandeel_Flex_pct", 2),
        ("CapEx (EUR M)", "CapEx_MEUR", 2),
        ("Mean NPV (EUR M)", "Gem_NPV_MEUR", 2),
        ("Fill rate (%)", "Fill_Rate_Totaal_pct", 2),
        ("Bezettingsgraad (%)", "Bezettingsgraad_Totaal_pct", 2),
    ]
    rows = []
    for label, key, dec in metrics:
        v1 = float(ded[key])
        v2 = float(flx[key])
        rows.append({
            "Onderdeel": label,
            "Deel_I_Dedicated": round(v1, dec),
            "Deel_II_Flexibel": round(v2, dec),
            "Verschil_II_min_I": round(v2 - v1, dec),
        })
    return pd.DataFrame(rows)


def export_master_excel(
    cfg: dict,
    df_params: pd.DataFrame,
    t2: dict,
    t3: dict,
    t4: dict,
    t5: dict,
    t6: dict,
    df_t7: pd.DataFrame,
) -> None:
    """Exporteert alle tabellen uit Taken 2 t.e.m. 7 naar één geconsolideerd Excel-bestand."""
    filepath = cfg["outputs"]["excel_master"]
    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        df_params.to_excel(writer, sheet_name="0_Parameters", index=False)
        t2["df_scores"].to_excel(writer, sheet_name="T2_DEA_Scores", index=False)
        t2["df_robustness"].to_excel(writer, sheet_name="T2_DEA_Robuustheid", index=False)
        t2["df_lambdas_vrs"].to_excel(writer, sheet_name="T2_DEA_Peers_VRS")
        t3["df_projection"].to_excel(writer, sheet_name="T3_Vraagprojectie", index=False)
        t3["df_summary"].to_excel(writer, sheet_name="T3_Newsvendor", index=False)
        t4["df_expansion"].to_excel(writer, sheet_name="T4_Uitbreidingsbeleid", index=False)
        t4["df_ovw_scenarios"].to_excel(writer, sheet_name="T4_WaardeVanWachten", index=False)
        t4["df_sensitivity"].to_excel(writer, sheet_name="T4_Gevoeligheid_OVW", index=False)
        t5["df_all_summary"].to_excel(writer, sheet_name="T5_Sim_10_Paden", index=False)
        t5["df_mc_summary"].to_excel(writer, sheet_name="T5_Controle_10000", index=False)
        t5["df_all_paths"].to_excel(writer, sheet_name="T5_Details_Per_Pad", index=False)
        t5["df_demand_csv"].to_excel(writer, sheet_name="T5_Basis_Vraagpaden", index=False)
        t6["df_comparison"].to_excel(writer, sheet_name="T6_Mix_NPV", index=False)
        t6["df_premium"].to_excel(writer, sheet_name="T6_Meerprijs", index=False)
        t6["df_rho"].to_excel(writer, sheet_name="T6_Correlatie", index=False)
        t6["df_10paths_kpis"].to_excel(writer, sheet_name="T6_10_Paden_KPIs", index=False)
        df_t7.to_excel(writer, sheet_name="T7_Wat_Veranderde_Er", index=False)


# =============================================================================
# 8. HOOFDPROGRAMMA
# =============================================================================
def run_all(cfg: dict, generate_files: bool = True, show_progress: bool = True) -> dict:
    """Voert de volledige rekenpijplijn (Taken 2 t.e.m. 7) uit op basis van `cfg`."""
    total_steps = (
        5
        + len(cfg["flexibility"]["premium_grid"])
        + len(cfg["flexibility"]["rho_sensitivity"])
        + (1 if generate_files else 0)
    )
    step = 0

    def advance(label: str) -> None:
        nonlocal step
        step += 1
        if show_progress:
            _print_progress(step, total_steps, label)

    df_params = build_parameters_table(cfg)
    advance("Taak 2: DEA Benchmarking")
    t2 = run_task2_dea(cfg)
    advance("Taak 3: Capaciteit dimensioneren")
    t3 = run_task3_sizing(cfg)
    advance("Taak 4: Timing & Waarde van Wachten")
    t4 = run_task4_timing(cfg, t3)
    advance("Taak 5: Monte Carlo-simulatie")
    t5 = run_task5_simulation(cfg, t4["policies"])
    t6 = run_task6_flexibility(cfg, t3, t5["demand_base_10"], progress_cb=advance)
    df_t7 = build_task7_comparison(t6)

    if generate_files:
        advance("Grafieken & Excel exporteren")
        plot_dea_efficiency(t2["df_scores"], cfg["dea"]["focus_company_prefix"], cfg["outputs"]["plot_dea"])
        plot_timing_capacity(cfg, t3, t4, cfg["outputs"]["plot_timing"])
        plot_demand_paths(
            cfg,
            t5["demand_base_10"],
            t4["policies"],
            policy_name=cfg["simulation"]["plot_policy_name"],
            filepath=cfg["outputs"]["plot_paths"],
        )
        plot_npv_stresstest(
            t5["df_all_paths"],
            planned_npv_total=t3["total_planned_NPV"],
            policy_name=cfg["simulation"]["plot_policy_name"],
            filepath=cfg["outputs"]["plot_npv"],
        )
        plot_taak6_premium(t6["df_premium"], t6["breakeven_pct"], cfg["outputs"]["plot_taak6"])
        export_master_excel(cfg, df_params, t2, t3, t4, t5, t6, df_t7)

    return {
        "df_params": df_params,
        "t2": t2,
        "t3": t3,
        "t4": t4,
        "t5": t5,
        "t6": t6,
        "df_t7": df_t7,
    }


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)

    print("=" * 84)
    print("EQUINIX SG6 (SINGAPORE) - VOLLEDIG OPERATIONS-STRATEGIEMODEL (TAKEN 2 T.E.M. 7)")
    print("=" * 84)

    res = run_all(CONFIG, generate_files=True)
    t2, t3, t4, t5, t6, df_t7 = res["t2"], res["t3"], res["t4"], res["t5"], res["t6"], res["df_t7"]

    # --- TAAK 2 ---
    print("\n" + "-" * 84)
    print("TAAK 2: BENCHMARKING MET DEA (OUTPUT-GEORIËNTEERD)")
    print("-" * 84)
    print(t2["df_scores"].to_string(index=False))
    print("\n[Robuustheidschecks - CRS & VRS bij weglaten van OPEX, MW of EBITDA]:")
    print(t2["df_robustness"].to_string(index=False))

    # --- TAAK 3 ---
    print("\n" + "-" * 84)
    print("TAAK 3: CAPACITEIT DIMENSIONEREN (MULTIPERIODE NEWSVENDOR)")
    print("-" * 84)
    print("10-jaars vraagprojectie (MW):")
    print(t3["df_projection"].round(2).to_string(index=False))
    print(f"Samengestelde totale jaarlijkse groei: {t3['g_tot'] * 100:.2f}%\n")
    cols_t3 = [
        "Stroom", "mu_bar_MW", "sigma_bar_MW", "CR", "z_star",
        "Veiligheidscapaciteit_MW", "K_star_MW", "CapEx_MEUR", "Geplande_NPV_MEUR",
    ]
    print(t3["df_summary"][cols_t3].round(4).to_string(index=False))

    # --- TAAK 4 ---
    print("\n" + "-" * 84)
    print("TAAK 4: TIMING, UITBREIDINGSBELEID & WAARDE VAN WACHTEN")
    print("-" * 84)
    print(t4["df_expansion"].round(2).to_string(index=False))
    print(
        f"-> PV(C_A) = EUR {t4['PV_CA']:.2f}M | PV(C_B) = EUR {t4['PV_CB']:.2f}M | "
        f"Besparing (B - A) = EUR {t4['delta_NPV_timing']:.2f}M"
    )
    print("\n3-punts scenarioboom Waarde van Wachten:")
    print(t4["df_ovw_scenarios"].round(4).to_string(index=False))
    print(
        f"-> Nu uitbreiden: K* = {t4['K_star']:.2f} MW (dK* = {t4['delta_K_star']:.2f} MW) | "
        f"E[NPV_nu] = EUR {t4['E_NPV_nu']:.2f}M"
    )
    print(
        f"-> Eén jaar wachten: E[NPV_wacht] = EUR {t4['E_NPV_wacht']:.2f}M | "
        f"OVW = EUR {t4['OVW']:+.2f}M"
    )
    print("\nGevoeligheidsanalyse omslagpunten (OVW <= 0):")
    print(t4["df_sensitivity"].to_string(index=False))

    # --- TAAK 5 ---
    print("\n" + "-" * 84)
    print("TAAK 5: EVALUATIE MET MONTE CARLO-SIMULATIE")
    print("-" * 84)
    cols_t5 = [
        "Scenario", "Beleid", "Stroom", "Gem_Tekort_MW",
        "Fill_Rate_pct", "Bezettingsgraad_pct", "Gem_NPV_MEUR", "Min_NPV_MEUR", "Max_NPV_MEUR",
    ]
    print(f"Simulatieresultaten (N = {CONFIG['simulation']['n_paths_report']} paden):")
    print(t5["df_all_summary"][cols_t5].round(2).to_string(index=False))
    print(f"\nStabiliteitscontrole basisscenario (N = {CONFIG['simulation']['n_paths_mc_check']} paden):")
    print(t5["df_mc_summary"][cols_t5].round(2).to_string(index=False))

    # --- TAAK 6 ---
    print("\n" + "-" * 84)
    print("TAAK 6: HERBEKIJKEN MET FLEXIBILITEIT")
    print("-" * 84)
    print("Vergelijking Dedicated vs. Flexibel (10.000 MC-paden):")
    print(t6["df_comparison"].round(2).to_string(index=False))
    print("\nGevoeligheid voor meerprijs van flexibiliteit:")
    print(t6["df_premium"].round(2).to_string(index=False))
    print(
        f"-> Maximale meerprijs voor flexibiliteit: ~{t6['breakeven_pct']:.1f}% "
        f"(+EUR {t6['breakeven_meur_mw']:.2f}M/MW bovenop EUR {CONFIG['c_K']:.2f}M/MW)"
    )
    print("\nGevoeligheid voor correlatie (rho) bij basis-meerprijs:")
    print(t6["df_rho"].round(2).to_string(index=False))
    print(f"\nVergelijking op exact dezelfde {CONFIG['simulation']['n_paths_report']} basispaden als Taak 5:")
    print(t6["df_10paths_kpis"].round(2).to_string(index=False))

    # --- TAAK 7 ---
    print("\n" + "-" * 84)
    print("TAAK 7: WAT VERANDERDE ER? (DEEL I VS. DEEL II)")
    print("-" * 84)
    print(df_t7.to_string(index=False))

    print("\n" + "=" * 84)
    print("EXPORT VOLTOOID:")
    for key, fname in CONFIG["outputs"].items():
        print(f"  - {key:14s}: {fname}")
    print("=" * 84)


if __name__ == "__main__":
    main()
