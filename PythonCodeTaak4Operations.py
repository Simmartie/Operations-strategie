import numpy as np

# ==============================================================================
# 1. PARAMETERS (UIT TAAK 3)
# ==============================================================================
T = 10                  # Economische levensduur / horizon (jaar)
r = 0.075               # Discontovoet (WACC)
c_fix = 0.0             # Vaste investeringskost (€ miljoen)
c_K = 13.99             # Variabele investeringskost (€ miljoen / MW)
m = 2.84                # Marge (€ miljoen / MW / jaar)
c_p = 0.28              # Strafkost niet-ingevulde vraag (€ miljoen / MW / jaar)

# Startvraag jaar 1 (pre-leased), jaarlijkse groei en variatiecoëfficiënt
D1_start, g1, CV1 = 5.00, 0.03, 0.15   # Vraagstroom 1: Traditionele cloud
D2_start, g2, CV2 = 3.00, 0.15, 0.45   # Vraagstroom 2: AI-rekenwerk

# ==============================================================================
# 2. VRAAGPROJECTIE OVER 10 JAAR
# ==============================================================================
jaren = np.arange(1, T + 1)
D1_t = D1_start * (1 + g1) ** (jaren - 1)
D2_t = D2_start * (1 + g2) ** (jaren - 1)
D_tot_t = D1_t + D2_t

mu1, mu2, mu_tot = np.mean(D1_t), np.mean(D2_t), np.mean(D_tot_t)
g_tot = (D_tot_t[-1] / D_tot_t[0]) ** (1 / (T - 1)) - 1

print("=== 1. VRAAGPROJECTIE (MW) ===")
for j, d1, d2, dt in zip(jaren, D1_t, D2_t, D_tot_t):
    print(f"Jaar {j:2d}: Cloud = {d1:5.2f} | AI = {d2:5.2f} | Totaal = {dt:5.2f}")
print(f"Gemiddelde over {T} jaar: Cloud = {mu1:.2f} | AI = {mu2:.2f} | Totaal = {mu_tot:.2f}")
print(f"Samengestelde totale groei: {g_tot * 100:.2f}%\n")

# ==============================================================================
# 3. UITBREIDINGSBELEID: ALTERNATIEF A VS. ALTERNATIEF B
# ==============================================================================
# Alternatief A: 1 grote uitbreiding van 20 MW op t = 0
K_max = 20.0
PV_CA = c_fix + c_K * K_max

# Alternatief B: Gefaseerd (start 10 MW op t=0, +5 MW aan einde van jaar t zodra D_{t+1} > K_t)
K_huidig = 10.0
uitbreidingen_B = [(0, 10.0)]  # (tijdstip t, delta_K)
for t in range(1, T):
    if D_tot_t[t] > K_huidig:  # D_{t+1} staat op index t
        uitbreidingen_B.append((t, 5.0))
        K_huidig += 5.0

PV_CB = sum((c_fix + c_K * dK) / ((1 + r) ** t) for t, dK in uitbreidingen_B)
delta_NPV = PV_CA - PV_CB

print("=== 2. UITBREIDINGSBELEID ===")
print(f"Alternatief A (20 MW op t=0): PV(C_A) = €{PV_CA:.2f}M")
print("Alternatief B (gefaseerd):")
for t, dK in uitbreidingen_B:
    pv_stap = (c_fix + c_K * dK) / ((1 + r) ** t)
    print(f"  t = {t}: +{dK:.0f} MW -> PV = €{pv_stap:.2f}M")
print(f"Alternatief B totaal: PV(C_B) = €{PV_CB:.2f}M")
print(f"Besparing / Delta NPV (B - A) = €{delta_NPV:.2f}M\n")

# ==============================================================================
# 4. WAARDE VAN WACHTEN (OVW)
# ==============================================================================
K0 = D1_start + D2_start            # 8,00 MW pre-leased basis
d_mu1 = round(mu1, 2) - D1_start    # 0,73 MW gemiddelde groei cloud
d_mu2 = round(mu2, 2) - D2_start    # 3,09 MW gemiddelde groei AI

# Annuïteitsfactoren en Critical Ratio
A_10 = (1 - (1 + r) ** (-T)) / r
A_9 = (1 - (1 + r) ** (-(T - 1))) / r
A_9_shift = A_9 / (1 + r)
CR = 1 - c_K / ((m + c_p) * A_10)

# 3-punts scenarioboom (Laag, Midden, Hoog)
probs = np.array([0.25, 0.50, 0.25])
factoren = np.array([-np.sqrt(2), 0.0, np.sqrt(2)])

d_cloud = np.round(d_mu1 * (1 + factoren * CV1), 2)
d_ai = np.round(d_mu2 * (1 + factoren * CV2), 2)
delta_D = d_cloud + d_ai
D_scen = K0 + delta_D

# Nu uitbreiden (t = 0)
cum_probs = np.cumsum(probs)
idx_star = np.argmax(cum_probs >= CR)
K_star = D_scen[idx_star]
delta_K_star = K_star - K0
C_nu = c_fix + c_K * delta_K_star

Pi_nu = m * np.minimum(K_star, D_scen) - c_p * np.maximum(D_scen - K_star, 0)
PV_Pi_nu = Pi_nu * A_10
E_PV_Pi_nu = np.sum(probs * PV_Pi_nu)
E_NPV_nu = E_PV_Pi_nu - C_nu

# Één jaar wachten (t = 1)
PV_jaar1 = (m * K0 - c_p * delta_D) / (1 + r)
PV_jaren2_10 = (m * D_scen) * A_9_shift
PV_capex_wacht = (c_fix + c_K * delta_D) / (1 + r)
NPV_wacht = PV_jaar1 + PV_jaren2_10 - PV_capex_wacht
E_NPV_wacht = np.sum(probs * NPV_wacht)

OVW = E_NPV_wacht - E_NPV_nu

print("=== 3. WAARDE VAN WACHTEN (OVW) ===")
print(f"A_10 = {A_10:.4f} | A_9 = {A_9:.4f} | A_9^shift = {A_9_shift:.4f} | CR = {CR:.4f}")
print(f"Scenario's: D = {D_scen} MW | Groei delta_D = {delta_D} MW")
print(f"Nu uitbreiden: K* = {K_star:.2f} MW | dK* = {delta_K_star:.2f} MW | C(dK*) = €{C_nu:.2f}M")
for naam, d, pi, pv in zip(["Laag", "Midden", "Hoog"], D_scen, Pi_nu, PV_Pi_nu):
    print(f"  {naam:6s} (D={d:5.2f}): Pi = €{pi:6.4f}M/jr -> PV = €{pv:6.2f}M")
print(f"E[PV(Pi_nu)] = €{E_PV_Pi_nu:.2f}M | E[NPV_nu] = €{E_NPV_nu:.2f}M\n")

print("Één jaar wachten:")
for naam, d, dd, pv1, pv210, pvc, npvw in zip(
    ["Laag", "Midden", "Hoog"], D_scen, delta_D, PV_jaar1, PV_jaren2_10, PV_capex_wacht, NPV_wacht
):
    print(f"  {naam:6s} (D={d:5.2f}, dK={dd:4.2f}): {pv1:5.2f} + {pv210:6.2f} - {pvc:5.2f} = €{npvw:6.2f}M")
print(f"E[NPV_wacht] = €{E_NPV_wacht:.2f}M")
print(f"OVW = €{OVW:+.2f}M\n")

# ==============================================================================
# 5. GEVOELIGHEIDSANALYSE (OMSLAGPUNTEN WAAR OVW <= 0)
# ==============================================================================
def bereken_ovw(T_val=10, spreiding=2.12, restwaarde_per_mw=0.0):
    A_T = (1 - (1 + r) ** (-T_val)) / r
    A_Tm1_shift = ((1 - (1 + r) ** (-(T_val - 1))) / r) / (1 + r)
    CR_T = 1 - c_K / ((m + c_p) * A_T)

    D_s = np.array([11.82 - spreiding, 11.82, 11.82 + spreiding])
    dD_s = D_s - K0

    # Optimale capaciteit K* op t=0 herberekenen via CR_T
    K_st = D_s[np.argmax(np.cumsum(probs) >= CR_T)]
    pi_n = m * np.minimum(K_st, D_s) - c_p * np.maximum(D_s - K_st, 0)
    salvage = restwaarde_per_mw * np.maximum(K_st - D_s, 0)
    npv_n = np.sum(probs * (pi_n * A_T + salvage)) - (c_fix + c_K * (K_st - K0))

    # Wachten tot t=1
    npv_w_s = (m * K0 - c_p * dD_s) / (1 + r) + (m * D_s) * A_Tm1_shift - (c_fix + c_K * dD_s) / (1 + r)
    npv_w = np.sum(probs * npv_w_s)
    return npv_n, npv_w, npv_w - npv_n, K_st

print("=== 4. GEVOELIGHEIDSANALYSE ===")

# 4a. Omslagpunt vraagonzekerheid (OVW is lineair in de spreiding rond 11,82 MW)
_, _, ovw_0, _ = bereken_ovw(spreiding=0.0)
_, _, ovw_1, _ = bereken_ovw(spreiding=1.0)
spreiding_omslag = -ovw_0 / (ovw_1 - ovw_0)
print(
    f"1) Omslagpunt vraagonzekerheid: afwijking = {spreiding_omslag:.2f} MW "
    f"(vraag tussen {11.82 - spreiding_omslag:.2f} en {11.82 + spreiding_omslag:.2f} MW)"
)

# 4b. Omslagpunt restwaarde / herinzetbaarheid (op 2,12 MW overcapaciteit in het lage scenario)
overcap_laag = K_star - D_scen[0]
restwaarde_omslag = OVW / (probs[0] * overcap_laag)
totale_dekking = restwaarde_omslag * overcap_laag
print(
    f"2) Omslagpunt restwaarde: €{restwaarde_omslag:.2f}M/MW "
    f"(totale dekking €{totale_dekking:.2f}M op {overcap_laag:.2f} MW)"
)

# 4c. Verkorting economische levensduur naar T = 7 jaar
npv_n_7, npv_w_7, ovw_7, K_st_7 = bereken_ovw(T_val=7)
print(
    f"3) Levensduur T = 7 jaar (K* zakt naar {K_st_7:.2f} MW): "
    f"E[NPV_nu] = €{npv_n_7:.2f}M | E[NPV_wacht] = €{npv_w_7:.2f}M | OVW = €{ovw_7:+.2f}M"
)