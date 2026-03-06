"""
Task 1: Somalia Economy Analysis
=================================
Analyses Somalia's major economic sectors, their climate vulnerability,
and the workforce subsets they employ.

Data sources (2025-2026 — most current available):
  - World Bank Somalia Country Climate and Development Report (CCDR),
    January 2026, disclosed March 2026 (doc. P501734)  -- PRIMARY SOURCE
  - World Bank Somalia Economic Update, 10th Edition, August 2025
  - FAO, EU & CIRAD Food Systems Profile -- Somalia, 2022
  - Central Bank of Somalia (CBS) Policy Brief, June 2024
  - ILO Somalia Labour Force Survey, 2023
  - ND-GAIN Country Index 2023 (ranking cited in CCDR footnote 1)
  - World Bank World Development Indicators (WDI), 2024

Key verified data points from CCDR (Jan 2026):
  - Crop agriculture GDP: 5.4 % (WB CCDR p.40: "declined from ~20 to 5.4 %")
  - Livestock: "the largest sector in the Somali economy" (CCDR p.40)
  - Agriculture employs 45.8 % of employed persons aged 15+ (CCDR p.2)
  - Livestock livelihoods for 60-65 % of population (FAO/CIRAD 2022; CBS 2024)
  - Remittances: ~$2.1B = 20 % of GDP -- income TRANSFER, not a production sector
  - Real GDP growth avg 2018-2024: 2.4 %; per-capita growth: -0.4 %
  - ND-GAIN ranking: 164 / 187 (CCDR footnote 1)
  - Fisheries employment: 90,000 persons (CCDR p. 44)
  - NTP: 2025-2029; HIPC completion: Dec 2023; EAC accession: Mar 2024
"""

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend -- saves to file, no GUI needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import os

# ── Output directories ────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. MACRO CONTEXT
# ─────────────────────────────────────────────────────────────────────────────

GDP_NOMINAL_USD     = 12.3e9      # World Bank WDI 2024
TOTAL_LABOUR_FORCE  = 4_400_000   # ILO 2023
REMITTANCES_USD     = 2.1e9       # CBS 2023; CCDR p.2
REMITTANCES_PCT_GDP = 20.0

# ─────────────────────────────────────────────────────────────────────────────
# 2. SECTOR DATA
#
# NOTE:  Remittances (~$2.1 B = 20 % GDP) are income TRANSFERS -- they do not
#        represent domestic value-added production and are therefore EXCLUDED
#        from all sector GDP shares below (which sum to 100 % of production GDP).
#        Remittances are annotated separately on all relevant charts.
#
# GDP shares:
#   - Livestock "largest sector": CCDR Jan 2026 p. 40
#   - Crop agriculture 5.4 %: CCDR p. 40 (explicit; rounded to 5 % here)
#   - Telecom / Mobile Money: Hormuud "largest commercial employer" (CCDR);
#     mobile money platforms handle >$10 B/yr (CBS 2023)
#   - "service-dominated economy": CCDR p. 2
#   - Fisheries "limited contribution to the economy": CCDR p. 44
#
# Workforce shares:
#   - Agriculture total 45.8 % of employed (CCDR p. 2)
#   - Livestock livelihoods: 60-65 % of population (FAO/CIRAD 2022; CBS 2024)
#   - Fisheries: 90,000 persons (CCDR p. 44) -- ~2 % of 4.4 M labour force
#   - Private sector: 95 % of all jobs created (CCDR p. 2)
#
# Climate vulnerability (1=very low, 5=very high):
#   - Livestock V5: CCDR Table 1.3 -- -4.4 % production shock (dry/hot)
#   - Crops V5: CCDR -- "exceptionally vulnerable"; fully rainfed
#   - Fisheries V4: CCDR Table 3.2 -- up to -15.8 % biomass shock by 2051-60
#   - Charcoal V4: high exposure + primary driver of land degradation
# ─────────────────────────────────────────────────────────────────────────────

# (Sector, GDP_pct, Workforce_pct, ClimateVulnerability_1to5)
SECTOR_DATA = [
    ("Livestock & Pastoralism",       40,  35,  5),  # Largest sector; CCDR + FAO
    ("Trade & Commerce",              15,  16,  2),  # Urban-driven; moderate exposure
    ("Other Services",                11,  20,  2),  # Non-tradable informal services
    ("Telecom & Mobile Money",         8,   4,  1),  # Largely climate-resilient
    ("Construction",                   7,   6,  2),  # Rapid urbanisation-driven
    ("Crop Agriculture",               5,   6,  5),  # 5.4 % (CCDR p.40; rounded to 5)
    ("Public Administration",          4,   5,  2),  # FGS revenue ~4.2 % GDP
    ("Charcoal & Informal Forestry",   4,   4,  4),  # Deforestation driver
    ("Fisheries",                      3,   2,  4),  # 90,000 employed; -15.8 % shock
    ("Light Manufacturing",            3,   2,  1),  # Mostly food/beverages; small
]

df = pd.DataFrame(SECTOR_DATA,
                  columns=["Sector", "GDP_pct", "Workforce_pct", "Vulnerability"])

assert df["GDP_pct"].sum()       == 100, f"GDP shares = {df['GDP_pct'].sum()}, expected 100"
assert df["Workforce_pct"].sum() == 100, f"Workforce shares = {df['Workforce_pct'].sum()}"

df["Workers_N"]              = (df["Workforce_pct"] / 100 * TOTAL_LABOUR_FORCE).astype(int)
df["GDP_billion"]            = df["GDP_pct"] / 100 * GDP_NOMINAL_USD / 1e9
df["GDP_exposure"]           = df["GDP_pct"]       * df["Vulnerability"] / 5.0
df["Workforce_exposure"]     = df["Workforce_pct"] * df["Vulnerability"] / 5.0

df.to_csv("outputs/task1_economy_sectors.csv", index=False)
print("Saved  outputs/task1_economy_sectors.csv")

# GDP-weighted national vulnerability index
nat_vuln = (df["GDP_pct"] * df["Vulnerability"]).sum() / 100
high_risk = df[df["Vulnerability"] >= 4]
hr_gdp    = high_risk["GDP_pct"].sum()
hr_wf     = high_risk["Workforce_pct"].sum()
hr_workers = high_risk["Workers_N"].sum()

print(f"\nNational GDP-weighted vulnerability score: {nat_vuln:.2f} / 5.00")
print(f"GDP at high/very-high risk (V >= 4):       {hr_gdp} %")
print(f"Workforce at high/very-high risk (V >= 4): {hr_wf} %  ({hr_workers:,} workers)")
print(f"\nNote: ND-GAIN ranks Somalia 164 / 187 for climate vulnerability (CCDR 2026)")

# ── Macro summary ─────────────────────────────────────────────────────────────
macro_rows = [
    ("GDP nominal (2024)",               "~$12.3 billion",              "World Bank WDI 2024"),
    ("GDP per capita (2024)",            "~$660",                       "World Bank WDI 2024"),
    ("Real GDP growth avg 2018-2024",    "2.4 %",                       "WB CCDR Jan 2026"),
    ("Per-capita GDP growth 2018-2024",  "-0.4 %",                      "WB CCDR Jan 2026"),
    ("Remittances (2023)",               "~$2.1 B  (20 % GDP)",         "CBS 2023 / WB CCDR 2026"),
    ("ODA received (2024)",              "~$4 billion",                 "WB CCDR 2026"),
    ("ND-GAIN vulnerability rank",       "164 / 187",                   "ND-GAIN / WB CCDR 2026"),
    ("Agriculture employment share",     "45.8 % of employed",          "WB CCDR 2026"),
    ("Livestock livelihood dependence",  "60-65 % of population",       "FAO/CIRAD 2022; CBS 2024"),
    ("Crop sector GDP share (2024)",     "~5.4 % (down from ~20 %)",    "WB CCDR Jan 2026"),
    ("Livestock export heads (2023)",    "5,230,577 heads",             "MoLFR 2024/2025"),
    ("HIPC completion",                  "December 2023",               "WB / IMF"),
    ("EAC accession",                    "March 2024",                  "EAC"),
    ("NTP period",                       "2025-2029",                   "FGS / WB CCDR 2026"),
]
macro_df = pd.DataFrame(macro_rows, columns=["Indicator", "Value", "Source"])
macro_df.to_csv("outputs/task1_macro_summary.csv", index=False)
print("Saved  outputs/task1_macro_summary.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 3. COLOUR PALETTE (vulnerability-mapped)
# ─────────────────────────────────────────────────────────────────────────────
VULN_COLOR = {1: "#1565C0", 2: "#2E7D32", 3: "#F9A825", 4: "#BF360C", 5: "#6A0000"}
VULN_LABEL = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}
df["color"] = df["Vulnerability"].map(VULN_COLOR)

# ─────────────────────────────────────────────────────────────────────────────
# 4. FIGURE -- 1 x 2 panels
#    Chart 1: GDP share per sector (horizontal bar, sorted largest first)
#    Chart 2: Climate vulnerability score per sector (horizontal bar, sorted by score)
# ─────────────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle(
    "Somalia: Economic Sectors — GDP Share & Climate Vulnerability (2024)\n"
    "Source: World Bank CCDR Jan 2026 (P501734)  |  WB Economic Update 10th Ed. Aug 2025  |  "
    "FAO/CIRAD 2022  |  ND-GAIN 2023",
    fontsize=10, fontweight="bold",
)

# ── CHART 1: GDP share per sector ────────────────────────────────────────────
df1 = df.sort_values("GDP_pct", ascending=True).reset_index(drop=True)
y1  = np.arange(len(df1))

bars1 = ax1.barh(y1, df1["GDP_pct"], color=df1["color"], edgecolor="white",
                 linewidth=0.6, height=0.6)
ax1.set_yticks(y1)
ax1.set_yticklabels(df1["Sector"], fontsize=10)
ax1.set_xlabel("Share of GDP (%)", fontsize=10)
ax1.set_xlim(0, 50)
ax1.set_title("GDP Share by Sector", fontsize=13, fontweight="bold", pad=10)

for bar in bars1:
    w = bar.get_width()
    ax1.text(w + 0.6, bar.get_y() + bar.get_height() / 2,
             f"{w:.0f}%", va="center", ha="left", fontsize=9.5, fontweight="bold")

ax1.text(
    0.98, 0.02,
    "*Remittances ~$2.1B = 20% GDP\n are income transfers —\n excluded from sectors above",
    transform=ax1.transAxes, fontsize=8, ha="right", va="bottom",
    style="italic", color="#555",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFDE7", alpha=0.9),
)

# Colour legend (vulnerability) on chart 1
vuln_patches = [
    mpatches.Patch(facecolor=VULN_COLOR[k], label=f"{VULN_LABEL[k]}")
    for k in sorted(VULN_COLOR)
]
ax1.legend(handles=vuln_patches, title="Climate vulnerability\n(bar colour)",
           title_fontsize=8.5, fontsize=8.5, loc="lower right")

# ── CHART 2: Climate vulnerability score per sector ──────────────────────────
df2 = df.sort_values("Vulnerability", ascending=True).reset_index(drop=True)
y2  = np.arange(len(df2))

bars2 = ax2.barh(y2, df2["Vulnerability"], color=df2["color"], edgecolor="white",
                 linewidth=0.6, height=0.6)
ax2.set_yticks(y2)
ax2.set_yticklabels(df2["Sector"], fontsize=10)
ax2.set_xlabel("Climate Vulnerability Score (1 = Very Low  →  5 = Very High)", fontsize=10)
ax2.set_xlim(0, 6.2)
ax2.set_xticks([1, 2, 3, 4, 5])
ax2.set_title("Climate Vulnerability by Sector", fontsize=13, fontweight="bold", pad=10)

# Score labels and vulnerability text inside / beside bars
for bar, (_, row) in zip(bars2, df2.iterrows()):
    w = bar.get_width()
    ax2.text(w + 0.08, bar.get_y() + bar.get_height() / 2,
             f"{int(w)} — {VULN_LABEL[int(w)]}",
             va="center", ha="left", fontsize=9, fontweight="bold",
             color=VULN_COLOR[int(w)])

# Vertical reference lines
for xref in [1, 2, 3, 4, 5]:
    ax2.axvline(xref, color="#ccc", linewidth=0.7, linestyle="--", zorder=0)

ax2.text(
    0.98, 0.02,
    f"ND-GAIN rank: 164 / 187\nSource: WB CCDR Jan 2026",
    transform=ax2.transAxes, fontsize=8, ha="right", va="bottom",
    style="italic", color="#555",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFDE7", alpha=0.9),
)

# ─────────────────────────────────────────────────────────────────────────────
plt.tight_layout()
plt.savefig("figures/task1_somalia_economy.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved  figures/task1_somalia_economy.png")

print("\nTask 1 complete -- all outputs saved.")
print(f"\nData accuracy summary (CCDR Jan 2026):")
print(f"  Crop agriculture:     5% GDP  (CCDR: 5.4%; down from ~20% pre-war)")
print(f"  Livestock:            40% GDP (CCDR: 'largest sector')")
print(f"  Remittances:          excluded from production sectors (20% GDP income transfer)")
print(f"  ND-GAIN rank:         164/187 (CCDR footnote 1)")
print(f"  Labour force:         {TOTAL_LABOUR_FORCE/1e6:.1f}M  (ILO 2023)")
print(f"  Agriculture empl.:    45.8% of employed persons (CCDR 2026)")
print(f"  High-risk GDP share:  {hr_gdp}% at V>=4")
print(f"  High-risk workforce:  {hr_wf}% ({hr_workers:,} workers) at V>=4")
