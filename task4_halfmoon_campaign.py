"""
Task 4: Halfmoon Campaign  -  Rangeland Restoration Model
=========================================================
Models the benefits of halfmoon (demi-lune) earthworks for healing
degraded rangelands in Somalia, quantifies per-unit benefits,
and calculates the campaign scale needed to reach pastoralists.

A HALFMOON (demi-lune) is a semi-circular earthen bund 2-10 m in
radius that captures sheet runoff, creating a micro-catchment that
allows vegetation to re-establish on degraded lands.

Key references:
  - Valentin et al. (2008)  -  runoff harvesting & halfmoon productivity
  - Mekuria et al. (2012)  -  exclosure restoration productivity gains
  - FAO (2011)  -  Water harvesting guidelines Sub-Saharan drylands
  - IUCN (2019)  -  Regreening Africa: halfmoons & farmer-managed NR
  - WFP (2018)  -  FFA halfmoon manual for HOA
  - Liniger et al. (2011)  -  WOCAT sustainable land management
  - Sawadogo (2011)  -  farmer-managed natural regeneration (FMNR)
  - World Bank (2020)  -  Somalia rangeland restoration feasibility
"""

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.patches import Arc, FancyArrowPatch
import seaborn as sns
from scipy.optimize import fsolve
import os

os.makedirs("outputs", exist_ok=True)
os.makedirs("figures", exist_ok=True)

np.random.seed(42)

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 1: HALFMOON PHYSICAL PARAMETERS
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

print("=" * 70)
print("HALFMOON (DEMI-LUNE) PHYSICAL & DESIGN SPECIFICATIONS")
print("=" * 70)

halfmoon_specs = {
    "Radius (m)":                   5.0,
    "Bund height (m)":              0.25,
    "Bund base width (m)":          0.6,
    "Catchment area per unit (m2)": np.pi * 5**2 / 2,   # = 39.3 m2
    "Earth excavated per unit (m3)": 0.25 * 0.6 * (np.pi * 5) / 2,   # ~ 1.2 m3
    "Water storage capacity (L)":   500,   # approx 500 L per event at r=5m
    "Construction labour (person-days)": 3,
    "Lifespan with maintenance (years)": 20,
}

R   = halfmoon_specs["Radius (m)"]
A_c = halfmoon_specs["Catchment area per unit (m2)"]

for k, v in halfmoon_specs.items():
    print(f"  {k:45s}: {v}")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 2: PER-HALFMOON BENEFITS (quantified)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

print("\n" + "=" * 70)
print("QUANTIFIED BENEFITS PER HALFMOON UNIT")
print("=" * 70)

# --- Hydrology ---
ANNUAL_RAINFALL_MM    = 250      # Somalia dryland average
RUNOFF_COEFF          = 0.30     # typical for degraded bare soil
INFILTRATION_INCREASE = 0.60     # 60% more water infiltrates vs bare soil (Valentin 2008)

runoff_captured_m3    = (A_c * ANNUAL_RAINFALL_MM / 1000 * RUNOFF_COEFF)
extra_infiltration_m3 = runoff_captured_m3 * INFILTRATION_INCREASE

# --- Vegetation ---
BARE_SOIL_COVER_PCT   = 5        # % vegetation on degraded land
RESTORED_COVER_PCT    = 55       # % vegetation after 5-10 yrs with halfmoon (IUCN 2019)
BIOMASS_INCREASE_KG_HA= 650      # kg DM/ha/yr productivity gain (Valentin 2008; IUCN 2019)

biomass_gain_per_unit_kg = BIOMASS_INCREASE_KG_HA * A_c / 10000  # per 39.3 m2

# --- Livestock feed ---
TLU_FEED_REQ_KG_DAY       = 6.25  # Tropical Livestock Unit feed requirement (kg DM/day)
FEED_DAYS_FROM_HALFMOON   = biomass_gain_per_unit_kg / TLU_FEED_REQ_KG_DAY

# --- Carbon sequestration ---
BIOMASS_C_FRACTION    = 0.45
ROOT_SHOOT_RATIO      = 2.5      # dryland shrubs  -  large belowground
kg_C_sequestered      = biomass_gain_per_unit_kg * BIOMASS_C_FRACTION * (1 + 1/ROOT_SHOOT_RATIO)
kg_CO2_seq            = kg_C_sequestered * (44/12)

# --- Soil erosion reduction ---
EROSION_RATE_BARE     = 12.0     # t/ha/yr on degraded bare soil
EROSION_RATE_RESTORED = 1.2      # t/ha/yr with halfmoon + vegetation
erosion_saved_kg      = (EROSION_RATE_BARE - EROSION_RATE_RESTORED) * A_c / 10000 * 1000

# --- Economic value ---
GRASS_PRICE_USD_KG    = 0.04     # USD per kg DM (local market Somalia)
benefit_forage_usd    = biomass_gain_per_unit_kg * GRASS_PRICE_USD_KG
benefit_water_usd     = extra_infiltration_m3 * 0.5   # USD per m3 equivalent
benefit_carbon_usd    = kg_CO2_seq / 1000 * 5         # USD at $5/tCO2 (voluntary market)
total_benefit_usd_yr  = benefit_forage_usd + benefit_water_usd + benefit_carbon_usd

CONSTRUCTION_COST_USD = 15       # typical WFP FFA Somalia cost per halfmoon
MAINTENANCE_COST_USD  = 1.5      # per year
LIFESPAN              = 20
total_cost_npv        = CONSTRUCTION_COST_USD + MAINTENANCE_COST_USD * LIFESPAN

# NPV of benefits over lifespan (simple undiscounted)
total_benefit_npv     = total_benefit_usd_yr * LIFESPAN
BCR                   = total_benefit_npv / total_cost_npv  # benefit-cost ratio

benefits_table = pd.DataFrame({
    "Benefit_metric": [
        "Annual runoff captured (m3)",
        "Extra water infiltrated (m3/yr)",
        "Biomass productivity gain (kg DM/yr)",
        "Vegetation cover increase (% pts)",
        "Livestock feed days generated",
        "CO2 sequestered (kg/yr)",
        "Soil erosion prevented (kg/yr)",
        "Economic value  -  forage (USD/yr)",
        "Economic value  -  water (USD/yr)",
        "Economic value  -  carbon (USD/yr)",
        "TOTAL annual economic benefit (USD/yr)",
        "Construction cost (USD)",
        "Annual maintenance cost (USD/yr)",
        "NPV benefit over 20 yrs (USD)",
        "Benefit-Cost Ratio (20 yrs)",
    ],
    "Value_per_halfmoon": [
        f"{runoff_captured_m3:.2f}",
        f"{extra_infiltration_m3:.2f}",
        f"{biomass_gain_per_unit_kg:.2f}",
        f"{RESTORED_COVER_PCT - BARE_SOIL_COVER_PCT}",
        f"{FEED_DAYS_FROM_HALFMOON:.1f}",
        f"{kg_CO2_seq:.3f}",
        f"{erosion_saved_kg:.2f}",
        f"${benefit_forage_usd:.3f}",
        f"${benefit_water_usd:.3f}",
        f"${benefit_carbon_usd:.4f}",
        f"${total_benefit_usd_yr:.3f}",
        f"${CONSTRUCTION_COST_USD:.0f}",
        f"${MAINTENANCE_COST_USD:.1f}",
        f"${total_benefit_npv:.2f}",
        f"{BCR:.2f}x",
    ],
})

print(benefits_table.to_string(index=False))

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 3: CAMPAIGN SCALE  -  HOW MANY HALFMOONS TO HELP PASTORALISTS?
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

print("\n" + "=" * 70)
print("CAMPAIGN SCALE CALCULATIONS")
print("=" * 70)

# Somalia pastoral context
TOTAL_PASTORALISTS        = 2_280_000   # Task 1: ~60% of 3.8M labour force
HOUSEHOLDS_PER_PASTORAL   = 6           # avg household size Somalia
PASTORAL_HOUSEHOLDS       = TOTAL_PASTORALISTS // HOUSEHOLDS_PER_PASTORAL
DEGRADED_RANGELAND_HA     = 22_000_000  # ha of degraded rangeland (UNCCD Somalia)

# Rangeland carrying capacity
HA_PER_TLU_DEGRADED       = 25          # ha needed per TLU on degraded land
HA_PER_TLU_RESTORED       = 10          # ha needed per TLU after restoration
AVG_TLU_PER_HOUSEHOLD     = 8           # average herd size (TLU)
HA_RANGELAND_PER_HH       = AVG_TLU_PER_HOUSEHOLD * HA_PER_TLU_DEGRADED

# Halfmoons needed to restore 1 ha (based on density recommendation FAO):
HM_DENSITY_PER_HA         = 30          # halfmoons per ha (typical spacing)
# Each halfmoon directly benefits 39.3 m2 -> 30 halfmoons = 1,179 m2 ~ 12% of 1 ha
# but indirect (catchment seeding, FMNR facilitation) extends to ~1 ha if maintained

# Scale options  -  three intervention scenarios
scenarios = pd.DataFrame({
    "Scenario": [
        "Pilot (10% pastoral HHs, 10% ranch restored)",
        "Medium (30% pastoral HHs, 25% ranch restored)",
        "Full (80% pastoral HHs, 60% ranch restored)",
    ],
    "HH_reached_pct":     [10, 30, 80],
    "Rangeland_restored_pct": [10, 25, 60],
})

for _, sc in scenarios.iterrows():
    hh_reached       = int(PASTORAL_HOUSEHOLDS * sc["HH_reached_pct"] / 100)
    ha_restored      = DEGRADED_RANGELAND_HA * sc["Rangeland_restored_pct"] / 100
    halfmoons_needed = ha_restored * HM_DENSITY_PER_HA
    labour_days      = halfmoons_needed * halfmoon_specs["Construction labour (person-days)"]
    direct_workers   = int(labour_days / 250)   # 250 working days/year
    total_cost_usd   = halfmoons_needed * (CONSTRUCTION_COST_USD + MAINTENANCE_COST_USD * 5)
    annual_benefit   = halfmoons_needed * total_benefit_usd_yr
    tlu_capacity_gain= ha_restored / HA_PER_TLU_RESTORED - ha_restored / HA_PER_TLU_DEGRADED

    print(f"\n{'â”€'*65}")
    print(f"SCENARIO: {sc['Scenario']}")
    print(f"{'â”€'*65}")
    print(f"  Pastoral households reached:       {hh_reached:>12,}")
    print(f"  Pastoralists reached (x6 HH size): {hh_reached*HOUSEHOLDS_PER_PASTORAL:>12,}")
    print(f"  Rangeland to restore:              {ha_restored:>12,.0f} ha")
    print(f"  Halfmoons required:                {halfmoons_needed:>12,.0f}")
    print(f"  Construction labour days:          {labour_days:>12,.0f}")
    print(f"  Full-time jobs created (5 yrs):    {direct_workers:>12,}")
    print(f"  Total cost (construction+5yr mnt): ${total_cost_usd:>11,.0f}")
    print(f"  Annual economic benefit (USD):     ${annual_benefit:>11,.0f}")
    print(f"  Extra TLU carrying capacity:       {tlu_capacity_gain:>12,.0f} TLU")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 4: PRE-SEEDED VISUALISATION ELEMENTS  (deterministic)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

# Vegetation inside catchment zone  (maps to x âˆˆ [-3.8, 3.8] in scene)
_rv   = np.random.RandomState(99)
VEG_IX = _rv.uniform(-3.8, 3.8, 90)   # x position
VEG_IH = _rv.uniform(0.0,  1.0, 90)   # height seed (0-1)

# Vegetation spreading outside the bund (already in scene x-coords)
_ro   = np.random.RandomState(77)
VEG_OX = np.concatenate([_ro.uniform(-9.0, -4.9, 30), _ro.uniform(4.9, 9.0, 30)])
VEG_OH = _ro.uniform(0.0, 1.0, 60)

# Rain drop positions
_rr   = np.random.RandomState(55)
RAIN_X = _rr.uniform(-8.0, 8.0, 40)
RAIN_Y = _rr.uniform(0.5,  4.0, 40)

# Crack lines in the dry earth (cx, cy, dx, dy)
_rc   = np.random.RandomState(33)
CRACKS = list(zip(
    _rc.uniform(-8.0, 8.0, 28),
    _rc.uniform(-1.8, -0.05, 28),
    _rc.uniform(-1.2,  1.2,  28),
    _rc.uniform(-0.45, 0.45, 28),
))

# Root branches per plant anchor (rx, [(dx, dy), ...])
_rroot = np.random.RandomState(22)
ROOTS = [
    (_rroot.uniform(-3.8, 3.8),
     [(_rroot.uniform(-1.0, 1.0), _rroot.uniform(-1.5, -0.2)) for _ in range(4)])
    for _ in range(20)
]

# ── Aerial animation: halfmoon layout + pre-seeded scene elements ────────────
HM_R_A = 3.2   # halfmoon radius in aerial canvas units (canvas is 0-60 x 0-60)

# 15 halfmoon centres in 3 staggered contour rows
HM_POSITIONS = [
    (6,  8), (17,  8), (28,  8), (39,  8), (50,  8),   # row 1
    (11, 26), (22, 26), (33, 26), (44, 26), (55, 26),  # row 2
    (6,  44), (17, 44), (28, 44), (39, 44), (50, 44),  # row 3
]

_ra  = np.random.RandomState(111)
AERO_CRACK_X  = _ra.uniform(1, 59, 70)
AERO_CRACK_Y  = _ra.uniform(1, 59, 70)
AERO_CRACK_DX = _ra.uniform(-2.8, 2.8, 70)
AERO_CRACK_DY = _ra.uniform(-2.8, 2.8, 70)

_ra2 = np.random.RandomState(222)
AERO_RAIN_X = _ra2.uniform(0, 60, 150)
AERO_RAIN_Y = _ra2.uniform(0, 60, 150)

_ra3 = np.random.RandomState(333)
AERO_VEG_X = _ra3.uniform(0, 60, 90)
AERO_VEG_Y = _ra3.uniform(0, 60, 90)
AERO_VEG_R = _ra3.uniform(0.5, 1.8, 90)

_ra4 = np.random.RandomState(444)
AERO_LSTK_X = _ra4.uniform(3, 57, 22)
AERO_LSTK_Y = _ra4.uniform(3, 57, 22)
_rs1 = np.random.RandomState(501)
AERO_DEAD_SHRUB_X = _rs1.uniform(2, 58, 24)
AERO_DEAD_SHRUB_Y = _rs1.uniform(2, 58, 24)
AERO_DEAD_SHRUB_R = _rs1.uniform(0.5, 1.5, 24)

_rs2 = np.random.RandomState(502)
AERO_DUST_X  = _rs2.uniform(0, 60, 80)
AERO_DUST_Y  = _rs2.uniform(0, 60, 80)
AERO_DUST_DX = _rs2.uniform(-0.25, 0.25, 80)

_rs3 = np.random.RandomState(503)
AERO_BIRD_X0 = _rs3.uniform(58, 68, 14)
AERO_BIRD_Y0 = _rs3.uniform(4, 56, 14)
AERO_BIRD_VX = _rs3.uniform(-0.55, -0.20, 14)

_rs4 = np.random.RandomState(504)
AERO_PERSON_Y = _rs4.uniform(6, 54, 10)

_rs5 = np.random.RandomState(505)
AERO_THIN_LSTK_X  = _rs5.uniform(3, 57, 14)
AERO_THIN_LSTK_Y  = _rs5.uniform(3, 57, 14)
AERO_THIN_LSTK_VX = _rs5.uniform(-0.12, 0.12, 14)
AERO_THIN_LSTK_VY = _rs5.uniform(-0.08, 0.08, 14)

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 5: ELEVATION SCENE DRAWING FUNCTION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def draw_scene(ax, t):
    """
    Draw ecological recovery in cross-section / elevation view at time t âˆˆ [0,1].

    View orientation: looking along the bund diameter from inside the catchment.
    The two raised Gaussian mounds at ~ x = Â±4.6 are the two ends of the
    semicircular bund visible in cross-section.  Runoff flows from both flanks
    toward the centre catchment zone.

    Phase timeline:
      0.00-0.12  bare degraded land (cracked earth, harsh sun)
      0.13-0.25  halfmoon bund constructed  (mounds appear)
      0.26-0.46  rain event / water captured
      0.42-1.00  vegetation growing inside (accelerates)
      0.55-1.00  roots visible below ground
      0.70-1.00  vegetation spreading outside bund
      0.78-1.00  birds appear
      0.83-1.00  livestock return
    """
    ax.clear()
    ax.set_xlim(-9, 9)
    ax.set_ylim(-2.2, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # â”€â”€ phase helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    bund_alpha  = np.clip((t - 0.13) / 0.10, 0.0, 1.0)
    rain_alpha  = (np.clip((t - 0.26) / 0.06, 0.0, 1.0)
                   * np.clip((0.46 - t) / 0.06, 0.0, 1.0))
    water_amt   = (np.clip((t - 0.28) / 0.08, 0.0, 1.0)
                   * np.clip((0.58 - t) / 0.10, 0.0, 1.0))
    veg_frac    = np.clip((t - 0.42) / 0.58, 0.0, 1.0)
    root_frac   = np.clip((t - 0.55) / 0.45, 0.0, 1.0)
    spread_frac = np.clip((t - 0.70) / 0.30, 0.0, 1.0)
    bird_vis    = np.clip((t - 0.78) / 0.12, 0.0, 1.0)
    live_vis    = np.clip((t - 0.83) / 0.12, 0.0, 1.0)
    crack_alpha = np.clip((0.40 - t) / 0.40, 0.0, 1.0)

    # â”€â”€ sky â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    ax.set_facecolor((
        np.clip(0.96 - 0.46 * t, 0.40, 1.00),
        np.clip(0.89 + 0.08 * veg_frac, 0.56, 1.00),
        np.clip(0.74 + 0.26 * t,  0.00, 1.00),
    ))

    # â”€â”€ subsurface soil (colour enriches as biology builds up) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    ax.add_patch(mpatches.FancyBboxPatch(
        (-9, -2.2), 18, 2.25, boxstyle="square,pad=0", ec="none", zorder=1,
        fc=(
            np.clip(0.68 - 0.25 * veg_frac, 0.28, 1.0),
            np.clip(0.43 + 0.24 * veg_frac + 0.07 * root_frac, 0.22, 1.0),
            np.clip(0.19 - 0.09 * veg_frac, 0.06, 1.0),
        ),
    ))

    # â”€â”€ ground surface strip â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    ax.fill_between([-9, 9], [-0.04, -0.04], [0.09, 0.09], zorder=2, color=(
        np.clip(0.76 - 0.50 * veg_frac, 0.28, 1.0),
        np.clip(0.55 + 0.34 * veg_frac, 0.30, 1.0),
        np.clip(0.28 - 0.12 * veg_frac, 0.10, 1.0),
    ))

    # â”€â”€ cracked earth (bare stages only) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if crack_alpha > 0:
        for (cx, cy, dx, dy) in CRACKS:
            ax.plot([cx, cx + dx], [cy * 0.82, (cy + dy) * 0.82],
                    color="#9A7B4F", lw=0.7, alpha=crack_alpha * 0.85, zorder=3)

    # â”€â”€ halfmoon bund: two Gaussian mounds at Â±4.6 (cross-section ends) â”€â”€â”€
    if bund_alpha > 0:
        bund_h = 0.62 * bund_alpha
        for side in [-1, 1]:
            cx_b = side * 4.6
            bx   = np.linspace(cx_b - 2.7, cx_b + 2.7, 120)
            by   = bund_h * np.exp(-((bx - cx_b) / 1.1) ** 2)
            ax.fill_between(bx, 0, by, color="#795548",
                            alpha=0.92 * bund_alpha, zorder=5, linewidth=0)
            ax.plot(bx, by, color="#6D4C41", lw=1.5,
                    alpha=0.90 * bund_alpha, zorder=6)
        # runoff arrows flowing toward centre catchment
        if t < 0.56 and bund_alpha > 0.4:
            for fx in [-7.8, -6.5, 6.5, 7.8]:
                ax.annotate("", xy=(np.sign(fx) * 4.3, 0.06), xytext=(fx, 0.28),
                            arrowprops=dict(arrowstyle="-|>", color="#6EA6D0",
                                           lw=1.0, mutation_scale=8),
                            zorder=7, alpha=0.50)

    # â”€â”€ water pool (inside catchment, held by bund) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if water_amt > 0.02:
        pool_h = 0.28 * water_amt
        ax.fill_between([-4.1, 4.1], [0, 0], [pool_h, pool_h],
                        color="#4A90D9", alpha=0.42 * water_amt, zorder=4)
        for ri in [1.6, 3.2]:
            ax.add_patch(mpatches.Arc(
                (0, 0.03), ri * 2, pool_h * 2.2,
                theta1=8, theta2=172, color="#4A90D9",
                lw=0.9, alpha=0.32 * water_amt, zorder=4,
            ))

    # â”€â”€ vegetation (inside catchment) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if veg_frac > 0:
        n_in = int(veg_frac * len(VEG_IX))
        for xi, hi in zip(VEG_IX[:n_in], VEG_IH[:n_in]):
            plant_h = np.clip(
                (0.16 + 0.68 * veg_frac + 0.28 * hi - 0.14) * veg_frac ** 0.38,
                0.06, 1.30,
            )
            g_ch = np.clip(0.36 + 0.52 * veg_frac, 0.0, 1.0)
            col  = (0.10, g_ch, 0.13)
            ax.plot([xi, xi], [0.05, 0.05 + plant_h],
                    color=col, lw=1.3, alpha=0.88, zorder=8)
            ax.add_patch(mpatches.Circle(
                (xi, 0.05 + plant_h), 0.09 + 0.17 * veg_frac,
                fc=col, ec="none", alpha=0.82, zorder=9,
            ))

    # â”€â”€ roots (subsurface, shows soil carbon buildup) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if root_frac > 0.04:
        for rx, branches in ROOTS[:int(root_frac * len(ROOTS))]:
            for (rdx, rdy) in branches:
                ax.plot([rx, rx + rdx * 0.85], [0, rdy * root_frac * 1.05],
                        color="#5D4037", lw=0.65,
                        alpha=root_frac * 0.52, zorder=2)

    # â”€â”€ vegetation spreading beyond bund â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if spread_frac > 0:
        n_out = int(spread_frac * len(VEG_OX))
        for xi, hi in zip(VEG_OX[:n_out], VEG_OH[:n_out]):
            ph  = np.clip(0.10 + 0.26 * spread_frac + 0.16 * hi, 0.06, 0.60)
            g   = np.clip(0.42 + 0.30 * spread_frac, 0.0, 1.0)
            ax.plot([xi, xi], [0.05, 0.05 + ph],
                    color=(0.14, g, 0.14), lw=1.0, alpha=0.70, zorder=7)

    # â”€â”€ rain â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if rain_alpha > 0:
        for rx, ry in zip(RAIN_X, RAIN_Y):
            ax.plot([rx, rx - 0.09], [ry, ry - 0.28],
                    color="#4A90D9", lw=1.2, alpha=rain_alpha * 0.82, zorder=12)

    # â”€â”€ clouds (rain phase) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if rain_alpha > 0.05:
        for (cx_c, cy_c, cr_c) in [(-4.5, 4.0, 1.1), (0, 4.35, 1.3), (4.8, 3.9, 0.95)]:
            for offset in [(0, 0), (0.7, 0.2)]:
                ax.add_patch(mpatches.Circle(
                    (cx_c + offset[0], cy_c + offset[1]), cr_c * (0.65 if offset[0] else 1.0),
                    fc="#B0C0CC", ec="none",
                    alpha=min(0.90, rain_alpha * 0.9), zorder=3,
                ))

    # â”€â”€ birds (late recovery) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if bird_vis > 0.05:
        for (bx_b, by_b) in [(-5.5, 3.8), (1.5, 4.3), (6.0, 3.6)]:
            ax.plot([bx_b - 0.26, bx_b, bx_b + 0.26],
                    [by_b + 0.10, by_b, by_b + 0.10],
                    color="#444", lw=1.2, alpha=bird_vis * 0.65, zorder=13)

    # â”€â”€ livestock (restored phase) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if live_vis > 0.05:
        for lx_l in [-5.5, -1.8, 2.2]:
            ax.add_patch(mpatches.Ellipse(
                (lx_l, 0.33), 1.3, 0.44,
                fc="#8D6E63", ec="none", alpha=live_vis, zorder=11,
            ))
            ax.add_patch(mpatches.Ellipse(
                (lx_l + 0.68, 0.52), 0.42, 0.30,
                fc="#795548", ec="none", alpha=live_vis, zorder=11,
            ))
            for ll in [lx_l - 0.35, lx_l + 0.10, lx_l + 0.42]:
                ax.plot([ll, ll], [0.11, -0.22],
                        color="#6D4C41", lw=1.5, alpha=live_vis, zorder=11)

    # â”€â”€ sun â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if rain_alpha < 0.6:
        sx, sy, sr_s = 7.6, 4.2, 0.52
        sun_g  = np.clip(0.62 + 0.34 * veg_frac, 0.0, 1.0)
        sun_b  = np.clip(0.12 + 0.28 * veg_frac, 0.0, 1.0)
        sun_a  = np.clip(0.90 * (1.0 - rain_alpha * 1.5), 0, 0.92)
        ax.add_patch(mpatches.Circle(
            (sx, sy), sr_s, fc=(1.0, sun_g, sun_b), ec="none", alpha=sun_a, zorder=3,
        ))
        if t < 0.35:
            for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                ax.plot(
                    [sx + (sr_s + 0.06) * np.cos(ang), sx + (sr_s + 0.30) * np.cos(ang)],
                    [sy + (sr_s + 0.06) * np.sin(ang), sy + (sr_s + 0.30) * np.sin(ang)],
                    color=(1.0, sun_g, sun_b), lw=1.1, alpha=0.72, zorder=3,
                )


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 5: FIGURES
#   Panel 1   -  original plan-view halfmoon schematic (as designed)
#   Panels 2-6   -  elevation-view ecological recovery stages
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

STAGES = [
    # (t_val=None -> plan-view schematic,  title,  caption)
    (None, "A. Halfmoon Design  -  Plan View",
     f"r = {R} m  |  Catchment = {A_c:.1f} m2\n"
     f"Cost: ${CONSTRUCTION_COST_USD}/unit  |  {halfmoon_specs['Construction labour (person-days)']} person-days  |  "
     f"Lifespan: {LIFESPAN} yrs"),
    (0.02, "B. Degraded Rangeland",
     "Vegetation: <5%  |  Erosion: 12 t/ha/yr\n"
     "Carrying capacity: 1 TLU per 25 ha"),
    (0.19, "C. Halfmoon Constructed",
     "Bund height: 0.25 m  |  Runoff catchment zone formed\n"
     "Community labour  |  $15 per unit"),
    (0.38, "D. First Rains Stored",
     f"Runoff stored: ~{runoff_captured_m3:.2f} m3/yr  |  Soil moisture +60%\n"
     "Seeds germinate  |  Infiltration increases"),
    (0.76, "E. Rangeland Recovering",
     f"Biomass gain: +{biomass_gain_per_unit_kg:.2f} kg DM/yr/unit\n"
     f"CO2 sequestered: {kg_CO2_seq:.1f} kg/yr  |  Seeds spreading"),
    (1.00, "F. Restored Rangeland",
     f"Vegetation cover: ~{RESTORED_COVER_PCT}%  |  Livestock return\n"
     "1 TLU per 10 ha  |  Active carbon sink"),
]

fig_sb = plt.figure(figsize=(21, 10))
fig_sb.patch.set_facecolor("#F8F8F8")
fig_sb.suptitle(
    "Somalia Halfmoon Campaign - Ecological Recovery Stages",
    fontsize=14, fontweight="bold", y=1.01, color="#1A1A1A",
)
fig_sb.text(
    0.5, -0.014,
    "Sources: WFP FFA Manual HOA (2018)  |  FAO Water Harvesting Guidelines (2011)  |  "
    "Valentin et al. (2008)  |  IUCN Regreening Africa (2019)  |  World Bank CCDR Jan 2026 (P501734)",
    ha="center", fontsize=8.2, color="#888",
)

gs_sb   = fig_sb.add_gridspec(2, 3, hspace=0.22, wspace=0.06)
axes_sb = [fig_sb.add_subplot(gs_sb[r, c]) for r in range(2) for c in range(3)]

for idx, (ax_s, (t_val, title, caption)) in enumerate(zip(axes_sb, STAGES)):

    if t_val is None:
        # â”€â”€ Panel A: original plan-view halfmoon schematic â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        theta  = np.linspace(0, np.pi, 200)
        x_bund = R * np.cos(theta)
        y_bund = R * np.sin(theta)
        ax_s.set_facecolor("#E8F5E9")
        ax_s.fill(np.append(x_bund, [R, -R]),
                  np.append(y_bund, [0, 0]),
                  alpha=0.30, color="#27ae60")
        ax_s.plot(x_bund, y_bund, color="#795548", lw=4)
        ax_s.plot([-R, R], [0, 0], color="#795548", lw=4)
        for xp in np.linspace(-R * 0.72, R * 0.72, 7):
            ax_s.annotate("", xy=(xp, 0.6), xytext=(xp, R * 0.82),
                          arrowprops=dict(arrowstyle="->", color="#3498db", lw=1.3))
        ax_s.add_patch(mpatches.Circle((0, 1.2), 1.0, color="#3498db", alpha=0.28))
        ax_s.text(0, 1.2, "Water\npool", ha="center", va="center",
                  fontsize=8.5, color="#1A237E", fontweight="bold")
        # dimension labels
        ax_s.annotate("", xy=(R, -0.3), xytext=(-R, -0.3),
                      arrowprops=dict(arrowstyle="<->", color="#555", lw=1.0))
        ax_s.text(0, -0.45, f"Diameter = {2*R:.0f} m", ha="center",
                  fontsize=7.5, color="#555")
        ax_s.set_xlim(-R * 1.45, R * 1.45)
        ax_s.set_ylim(-0.85, R * 1.20)
        ax_s.set_aspect("equal")
        ax_s.axis("off")
        title_y  = R * 1.08
        caption_y = -0.75

    else:
        draw_scene(ax_s, t_val)
        title_y   =  4.55
        caption_y = -1.68

    # title badge
    ax_s.text(0, title_y, title,
              ha="center", va="top", fontsize=9.0, fontweight="bold",
              color="white", transform=ax_s.transData, zorder=20,
              bbox=dict(boxstyle="round,pad=0.30", fc="#1A1A1A", alpha=0.72, ec="none"))
    # caption
    ax_s.text(0, caption_y, caption,
              ha="center", va="bottom", fontsize=8.0, color="#222",
              style="italic", transform=ax_s.transData, zorder=20,
              bbox=dict(boxstyle="round,pad=0.28", fc="white", alpha=0.82, ec="none"))
    # stage number badge
    badge_x = -R * 1.30 if t_val is None else -8.3
    badge_y = R * 1.00  if t_val is None else  4.65
    ax_s.text(badge_x, badge_y, str(idx + 1),
              ha="center", va="center", fontsize=11, fontweight="bold",
              color="white", transform=ax_s.transData, zorder=21,
              bbox=dict(boxstyle="circle,pad=0.30", fc="#1565C0", ec="none"))

fig_sb.savefig("figures/task4_halfmoon_stages.png", dpi=150, bbox_inches="tight")
plt.close(fig_sb)
print("Saved  figures/task4_halfmoon_stages.png")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# ===========================================================================
# SECTION 6: ANIMATION  -  30-second ground-perspective narrative
# ===========================================================================

import matplotlib.animation as manimate

# -- Scene timing: (first_frame, last_frame_exclusive) -----------------------
_SCENES = [(0, 50), (50, 100), (100, 150), (150, 220), (220, 270), (270, 300)]

N_FRAMES = 300

# -- Deterministic seeds for ground-level scene elements ---------------------
_rng = np.random.default_rng(77)

# Ground cracks (x, y, dx, dy)
_GC_X  = _rng.uniform(-9.0,  9.0, 60)
_GC_Y  = _rng.uniform( 0.0,  3.0, 60)
_GC_DX = _rng.uniform(-0.8,  0.8, 60)
_GC_DY = _rng.uniform(-0.5,  0.5, 60)

# Dead shrubs (x, y, size)
_DS_X = _rng.uniform(-9.5, 9.5, 18)
_DS_Y = _rng.uniform( 0.1, 3.2, 18)
_DS_S = _rng.uniform( 0.08, 0.22, 18)

# Rain streaks (x, length)
_RX = _rng.uniform(-10, 10, 80)
_RL = _rng.uniform( 0.18, 0.45, 80)

# Vegetation inside bunds
_VI_BND = _rng.integers(0, 3, 55)
_VI_ANG = _rng.uniform(0, np.pi, 55)
_VI_R   = _rng.uniform(0.1, 0.9, 55)
_VI_H   = _rng.uniform(0.04, 0.16, 55)

# Background vegetation near horizon
_VO_X = _rng.uniform(-10, 10, 45)
_VO_Y = _rng.uniform(3.4, 4.6, 45)
_VO_H = _rng.uniform(0.08, 0.25, 45)

# Pastoralists
_PP_X   = np.array([-6.5, -3.8, -1.2, 1.6, 4.0, 6.8, -5.0, 3.2])
_PP_COL = ["#C07050", "#A05030", "#C07050", "#906040",
           "#C07050", "#A05030", "#B06040", "#C08060"]

# Birds
_BRD_X0 = _rng.uniform(-11,  11, 14)
_BRD_VX = _rng.uniform(  0.05, 0.14, 14) * _rng.choice([-1, 1], 14)
_BRD_SY = _rng.uniform(  4.8,  5.8, 14)

# Livestock
_LK_X = _rng.uniform(-8.5, 8.5, 20)
_LK_Y = _rng.uniform( 0.3, 2.8, 20)

# -- Halfmoon bund definitions (perspective-projected) -----------------------
# Each bund: cx=centre_x, gy=ground_y, rx=half-width, ry=vertical scale (foreshorten)
_BUNDS = [
    dict(cx= 0.0, gy=1.2, rx=4.0, ry=0.55, row='fg'),   # foreground centre
    dict(cx=-5.5, gy=2.4, rx=2.5, ry=0.32, row='mg'),   # midground left
    dict(cx= 5.5, gy=2.6, rx=2.3, ry=0.28, row='mg'),   # midground right
]

_HORIZON = 4.5
_SKY_TOP = 6.0


def _st(fr, s):
    a, b = _SCENES[s]
    return float(np.clip((fr - a) / max(b - a - 1, 1), 0.0, 1.0))


def _sm(v, lo, hi):
    return float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.0, 1.0))


def _draw_sky(ax, sky_top_col, sky_bot_col, sun_alpha=0.0, cloud_alpha=0.0, frame=0):
    # Single imshow gradient — much faster than many fill_between calls
    n = 32
    grad = np.zeros((n, 1, 3), dtype=np.float32)
    for i in range(n):
        frac = i / (n - 1)
        for c in range(3):
            grad[i, 0, c] = float(sky_top_col[c] + (sky_bot_col[c] - sky_top_col[c]) * frac)
    grad = np.clip(grad, 0, 1)
    ax.imshow(grad, aspect='auto', origin='lower',
              extent=[-10, 10, _HORIZON, _SKY_TOP],
              zorder=0, interpolation='bilinear')
    if sun_alpha > 0.02:
        ax.add_patch(mpatches.Circle((5.5, 5.6), 0.45,
                     color="#FFF176", alpha=float(sun_alpha), zorder=1))
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            dx, dy = 0.72 * np.cos(ang), 0.72 * np.sin(ang)
            ax.plot([5.5, 5.5 + dx], [5.6, 5.6 + dy],
                    color="#FFEE58", lw=1.8, alpha=float(sun_alpha * 0.55), zorder=1)
    if cloud_alpha > 0.02:
        for cxc, cyc, crc in [(-4.5, 5.4, 1.5), (0.5, 5.6, 1.8), (5.0, 5.2, 1.2)]:
            ax.add_patch(mpatches.Ellipse(
                (cxc, cyc), crc * 2.2, crc * 0.9,
                color=(0.38, 0.38, 0.40), alpha=float(cloud_alpha * 0.82), zorder=2))


def _draw_ground(ax, soil_col, crack_alpha=0.0, water_pools=None, green_frac=0.0):
    ax.fill_between([-10, 10], 0, _HORIZON, color=soil_col, zorder=1)
    shadow_col = tuple(np.clip(np.array(soil_col) * 0.72, 0, 1))
    ax.fill_between([-10, 10], _HORIZON - 0.18, _HORIZON,
                    color=shadow_col, alpha=0.6, zorder=2)
    if crack_alpha > 0.02:
        for cx, cy, dx, dy in zip(_GC_X, _GC_Y, _GC_DX, _GC_DY):
            ax.plot([cx, cx + dx], [cy, cy + dy],
                    color="#3D2008", lw=0.7, alpha=float(crack_alpha * 0.7), zorder=3)
    if water_pools is not None:
        ta = np.linspace(0, np.pi, 80)
        for bidx, wp in enumerate(water_pools):
            if wp < 0.02:
                continue
            b = _BUNDS[bidx]
            xp = b['cx'] + b['rx'] * np.cos(ta)
            yp = b['gy'] + b['ry'] * np.sin(ta)
            xfill = np.concatenate([xp, [b['cx'] + b['rx'], b['cx'] - b['rx']]])
            yfill = np.concatenate([yp, [b['gy'], b['gy']]])
            ax.fill(xfill, yfill,
                    color=(0.25, 0.55, 0.90),
                    alpha=float(np.clip(wp * 0.55, 0, 0.55)), zorder=4)
    if green_frac > 0.02:
        for vx, vy, vh in zip(_VO_X, _VO_Y, _VO_H):
            vc = (0.15 + 0.05 * (1 - green_frac), 0.5 + 0.22 * green_frac, 0.14)
            ax.add_patch(mpatches.Ellipse(
                (vx, vy), vh * 1.6, vh * 0.7,
                color=vc, alpha=float(green_frac * 0.6), zorder=3))


def _draw_bunds(ax, n_complete=3, build_progress=None, earth_alpha=1.0):
    ta = np.linspace(0, np.pi, 100)
    for bi, b in enumerate(_BUNDS):
        if bi > n_complete:
            break
        if bi == n_complete and build_progress is not None:
            n_pts = max(2, int(build_progress * 100))
            show_full = False
        else:
            n_pts = 100
            show_full = True
        xarc = b['cx'] + b['rx'] * np.cos(ta[:n_pts])
        yarc = b['gy'] + b['ry'] * np.sin(ta[:n_pts])
        lw = 5.0 if b['row'] == 'fg' else 3.2
        ax.plot(xarc, yarc, color="#7B4B1A",
                lw=lw + 1.5, solid_capstyle="round",
                alpha=float(earth_alpha * 0.40), zorder=10)
        ax.plot(xarc, yarc, color="#A0673A",
                lw=lw, solid_capstyle="round",
                alpha=float(earth_alpha * 0.90), zorder=11)
        if show_full or (build_progress is not None and build_progress > 0.85):
            ax.plot([b['cx'] - b['rx'], b['cx'] + b['rx']],
                    [b['gy'], b['gy']],
                    color="#996633", lw=lw * 0.55, alpha=float(earth_alpha * 0.72), zorder=11)
        if show_full:
            xinner = np.concatenate([b['cx'] + b['rx'] * np.cos(ta),
                                     [b['cx'] + b['rx'], b['cx'] - b['rx']]])
            yinner = np.concatenate([b['gy'] + b['ry'] * np.sin(ta),
                                     [b['gy'], b['gy']]])
            ax.fill(xinner, yinner, color="#3D2008", alpha=0.12, zorder=9)


def _draw_veg_inside(ax, growth_frac):
    if growth_frac < 0.01:
        return
    for bi, b in enumerate(_BUNDS):
        mask = (_VI_BND == bi)
        ang = _VI_ANG[mask]
        rf  = _VI_R[mask]
        hh  = _VI_H[mask]
        col = (max(0.1, 0.35 - 0.25 * growth_frac),
               min(1.0, 0.55 + 0.30 * growth_frac),
               0.12)
        for a, r, h in zip(ang, rf, hh):
            px = b['cx'] + b['rx'] * r * np.cos(a)
            py = b['gy'] + b['ry'] * r * np.sin(a) * 0.6
            if py < b['gy'] or py > b['gy'] + b['ry'] * 1.1:
                continue
            stem_h = h * growth_frac * (b['ry'] / 0.55) * 2.0
            ax.plot([px, px], [py, py + stem_h],
                    color=col, lw=1.0, alpha=float(0.55 + 0.35 * growth_frac), zorder=12)
            ax.add_patch(mpatches.Circle(
                (px, py + stem_h), stem_h * 0.55,
                color=col, alpha=float(0.5 + 0.4 * growth_frac), zorder=13))


def _draw_people(ax, n_people, walk_offset=0.0, alpha=1.0):
    for i in range(min(n_people, len(_PP_X))):
        px = float(_PP_X[i] + walk_offset * (0.8 + i * 0.05))
        py = float(0.5 + (i % 3) * 0.3)
        col = _PP_COL[i]
        ax.add_patch(mpatches.Circle((px, py + 0.28), 0.13,
                     color=col, alpha=alpha, zorder=20))
        ax.plot([px, px], [py, py + 0.26],
                color=col, lw=1.5, alpha=alpha, zorder=20)
        leg_phase = walk_offset * 4.0 + i * 1.1
        ax.plot([px, px - 0.11 * np.cos(leg_phase)], [py, py - 0.18],
                color=col, lw=1.2, alpha=alpha, zorder=20)
        ax.plot([px, px + 0.11 * np.cos(leg_phase + np.pi)], [py, py - 0.18],
                color=col, lw=1.2, alpha=alpha, zorder=20)


def _draw_birds(ax, alpha, frame):
    if alpha < 0.01:
        return
    for bi in range(14):
        bx = float((_BRD_X0[bi] + _BRD_VX[bi] * frame * 0.8) % 22 - 11)
        by = float(_BRD_SY[bi])
        wng = float(0.32 * (0.65 + 0.35 * np.sin(frame * 0.7 + bi * 1.3)))
        ax.plot([bx - wng, bx, bx + wng],
                [by + wng * 0.5, by, by + wng * 0.5],
                color="#222222", lw=0.9,
                alpha=float(np.clip(alpha, 0, 1)), zorder=25)


def _draw_livestock(ax, alpha):
    if alpha < 0.01:
        return
    for lx, ly in zip(_LK_X, _LK_Y):
        ax.add_patch(mpatches.Ellipse(
            (lx, ly), 0.38, 0.18,
            color="#8D6E63", alpha=float(alpha), zorder=18))
        ax.add_patch(mpatches.Circle(
            (lx + 0.22, ly + 0.05), 0.09,
            color="#795548", alpha=float(alpha), zorder=19))


def _add_caption(ax, text, alpha):
    if alpha < 0.05 or not text:
        return
    ax.text(0.50, 0.04, text, transform=ax.transAxes,
            ha='center', va='bottom', fontsize=11, fontweight='bold',
            color='white', alpha=float(alpha),
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#00000088',
                      edgecolor='none'))


def draw_ground_scene(ax, frame):
    ax.clear()
    ax.set_xlim(-10, 10)
    ax.set_ylim(0, _SKY_TOP)
    ax.axis("off")

    scene = 5
    for _si, (_sa, _sb) in enumerate(_SCENES):
        if _sa <= frame < _sb:
            scene = _si
            break

    # Scene 1: Bare Dryland
    if scene == 0:
        ts = _st(frame, 0)
        shimmer = 0.015 * np.sin(frame * 0.6)
        soil = (float(0.76 + shimmer), 0.60, 0.36)
        _draw_sky(ax,
                  sky_top_col=(0.93, 0.82, 0.55),
                  sky_bot_col=(0.99, 0.91, 0.70),
                  sun_alpha=float(0.85 + 0.12 * np.sin(frame * 0.3)),
                  cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=1.0)
        for sx, sy, ss in zip(_DS_X, _DS_Y, _DS_S):
            ax.add_patch(mpatches.Ellipse(
                (sx, sy), ss * 2.8, ss * 1.1,
                color="#7A6018", alpha=0.55, zorder=6))
            ax.plot([sx, sx + ss * 0.9], [sy + ss * 0.4, sy + ss * 1.6],
                    color="#5C441A", lw=0.8, alpha=0.5, zorder=6)
        lstk_alpha = float(_sm(ts, 0.2, 0.7))
        if lstk_alpha > 0.02:
            _draw_livestock(ax, alpha=float(0.55 * lstk_alpha))
        _add_caption(ax, "Degraded dryland  -  cracked soil, sparse vegetation",
                     alpha=float(_sm(ts, 0.15, 0.35) * (1 - _sm(ts, 0.80, 0.98))))

    # Scene 2: Pastoralists Dig
    elif scene == 1:
        ts = _st(frame, 1)
        soil = (0.70, 0.58, 0.34)
        _draw_sky(ax,
                  sky_top_col=(0.88, 0.78, 0.52),
                  sky_bot_col=(0.96, 0.87, 0.66),
                  sun_alpha=0.65, cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=float(1.0 - ts * 0.4))
        p_arrive = _sm(ts, 0.00, 0.25)
        n_ppl = int(round(p_arrive * 6)) + 1
        _draw_people(ax, n_people=n_ppl,
                     walk_offset=float(ts * 2.5),
                     alpha=float(min(p_arrive * 3.0, 1.0)))
        dig_p = _sm(ts, 0.14, 0.92)
        n_full = min(int(dig_p * (len(_BUNDS) + 0.01)), len(_BUNDS))
        partial_p = float(np.clip((dig_p * len(_BUNDS)) - max(n_full - 1, 0), 0, 1))
        if n_full > 0:
            _draw_bunds(ax, n_complete=n_full - 1, build_progress=None)
        if n_full < len(_BUNDS):
            _draw_bunds(ax, n_complete=n_full, build_progress=partial_p)
        _add_caption(ax, "Pastoralists shape semicircular earthen bunds",
                     alpha=float(_sm(ts, 0.20, 0.40) * (1 - _sm(ts, 0.82, 0.98))))

    # Scene 3: Rainfall
    elif scene == 2:
        ts = _st(frame, 2)
        storm = float(_sm(ts, 0.0, 0.4) * (1.0 - _sm(ts, 0.6, 1.0)))
        soil = (float(np.clip(0.70 - 0.20 * storm, 0, 1)),
                float(np.clip(0.58 - 0.10 * storm, 0, 1)),
                float(np.clip(0.34 + 0.15 * storm, 0, 1)))
        sky_top = (float(0.40 - 0.25 * storm), float(0.45 - 0.18 * storm), float(0.52 + 0.22 * storm))
        sky_bot = (float(0.60 - 0.22 * storm), float(0.62 - 0.14 * storm), float(0.72 + 0.18 * storm))
        _draw_sky(ax, sky_top_col=sky_top, sky_bot_col=sky_bot,
                  sun_alpha=float(max(0, 0.65 - storm * 1.2)),
                  cloud_alpha=float(storm), frame=frame)
        rain_a = float(_sm(ts, 0.12, 0.30) * (1.0 - _sm(ts, 0.72, 0.94)))
        water_p = [float(_sm(ts, 0.28, 0.80))] * 3
        _draw_ground(ax, soil_col=soil, crack_alpha=float(1.0 - ts * 0.5),
                     water_pools=water_p)
        _draw_bunds(ax, n_complete=len(_BUNDS) - 1)
        if rain_a > 0.02:
            off = (frame * 4.5) % (_SKY_TOP - _HORIZON)
            ry_top = _HORIZON + ((_rng.uniform(0, 1, 80) * (_SKY_TOP - _HORIZON) - off) % (_SKY_TOP - _HORIZON))
            ry_bot = ry_top - _RL
            ax.vlines(_RX, ry_bot, ry_top,
                      color="#A8D8F0", lw=0.7, alpha=float(rain_a * 0.80), zorder=30)
            grnd_ry = _rng.uniform(0.0, 1.5, 50)
            grnd_rx = _rng.uniform(-10, 10, 50)
            ax.vlines(grnd_rx, grnd_ry, grnd_ry + 0.12,
                      color="#A8D8F0", lw=0.6, alpha=float(rain_a * 0.45), zorder=15)
        flow_a = float(_sm(ts, 0.20, 0.55))
        if flow_a > 0.02:
            for b in _BUNDS:
                for side in [-0.55, 0.55]:
                    ax.annotate("",
                                xy=(b['cx'] + side * b['rx'] * 0.5, b['gy'] + b['ry'] * 0.3),
                                xytext=(b['cx'] + side * b['rx'] * 1.5, b['gy'] + b['ry'] * 1.8),
                                arrowprops=dict(arrowstyle="-|>", color="#5B9BD5",
                                                lw=1.2, alpha=float(flow_a * 0.70)))
        _add_caption(ax, "Rainfall funnels downslope  -  water collects inside halfmoons",
                     alpha=float(_sm(ts, 0.20, 0.38) * (1 - _sm(ts, 0.82, 0.98))))

    # Scene 4: Regeneration
    elif scene == 3:
        ts = _st(frame, 3)
        bg_gr  = float(_sm(ts, 0.05, 0.90))
        veg_in = float(_sm(ts, 0.08, 0.88))
        water_fade = float(max(0.0, 1.0 - ts / 0.30))
        soil = (float(np.clip(0.60 - 0.28 * bg_gr, 0, 1)),
                float(np.clip(0.54 + 0.28 * bg_gr, 0, 1)),
                float(np.clip(0.30 - 0.05 * bg_gr, 0, 1)))
        sky_top = (float(0.35 + 0.30 * bg_gr), float(0.58 + 0.18 * bg_gr), float(0.72 + 0.20 * bg_gr))
        sky_bot = (float(0.55 + 0.22 * bg_gr), float(0.70 + 0.12 * bg_gr), float(0.80 + 0.14 * bg_gr))
        _draw_sky(ax, sky_top_col=sky_top, sky_bot_col=sky_bot,
                  sun_alpha=float(bg_gr * 0.55), cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=float(1.0 - ts * 0.85),
                     water_pools=[float(water_fade * 0.45)] * 3,
                     green_frac=float(bg_gr * 0.60))
        _draw_bunds(ax, n_complete=len(_BUNDS) - 1)
        _draw_veg_inside(ax, growth_frac=veg_in)
        _add_caption(ax, "Soil moisture rises  -  grass and shrubs regenerate inside bunds",
                     alpha=float(_sm(ts, 0.12, 0.30) * (1 - _sm(ts, 0.84, 0.98))))

    # Scene 5: Ecosystem Returns
    elif scene == 4:
        ts = _st(frame, 4)
        bird_a = float(_sm(ts, 0.00, 0.36))
        lstk_a = float(_sm(ts, 0.12, 0.56))
        psn_a  = float(_sm(ts, 0.22, 0.70))
        soil = (0.28, 0.56, 0.24)
        _draw_sky(ax, sky_top_col=(0.28, 0.60, 0.86), sky_bot_col=(0.55, 0.78, 0.94),
                  sun_alpha=0.65, cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=0.0, green_frac=0.90)
        _draw_bunds(ax, n_complete=len(_BUNDS) - 1)
        _draw_veg_inside(ax, growth_frac=1.0)
        _draw_birds(ax, alpha=bird_a, frame=frame)
        _draw_livestock(ax, alpha=float(lstk_a * 0.88))
        _draw_people(ax, n_people=5, walk_offset=float(ts * 1.8), alpha=float(psn_a))
        _add_caption(ax, "Livestock return  -  pastoralists walk through restored land",
                     alpha=float(_sm(ts, 0.22, 0.42) * (1 - _sm(ts, 0.82, 0.98))))

    # Scene 6: Restored Landscape
    elif scene == 5:
        ts = _st(frame, 5)
        soil = (float(0.25 + 0.03 * ts), float(0.58 + 0.05 * ts), 0.22)
        _draw_sky(ax, sky_top_col=(0.22, 0.55, 0.88), sky_bot_col=(0.50, 0.76, 0.96),
                  sun_alpha=0.70, cloud_alpha=0.0, frame=frame)
        _draw_ground(ax, soil_col=soil, crack_alpha=0.0, green_frac=1.0)
        _draw_bunds(ax, n_complete=len(_BUNDS) - 1)
        _draw_veg_inside(ax, growth_frac=1.0)
        _draw_birds(ax, alpha=0.85, frame=frame)
        _draw_livestock(ax, alpha=0.90)
        fade_in = float(_sm(ts, 0.10, 0.55))
        if fade_in > 0.05:
            ax.text(0.50, 0.92, "Halfmoon Restoration",
                    transform=ax.transAxes, ha='center', va='top',
                    fontsize=13, fontweight='bold',
                    color='white', alpha=float(fade_in),
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='#00000099',
                              edgecolor='none'), zorder=30)
            ax.text(0.50, 0.82,
                    "Earthen bunds  ->  Water capture  ->  Vegetation recovery",
                    transform=ax.transAxes, ha='center', va='top',
                    fontsize=9, color='#DDFFDD', alpha=float(fade_in * 0.90), zorder=30)


fig_anim, ax_anim = plt.subplots(figsize=(14, 7))
fig_anim.patch.set_facecolor("#111111")
fig_anim.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)


def _animate(frame):
    draw_ground_scene(ax_anim, frame)


try:
    anim = manimate.FuncAnimation(
        fig_anim, _animate, frames=N_FRAMES, interval=100, repeat=True,
    )
    anim.save("figures/task4_halfmoon_animation.gif",
              writer=manimate.PillowWriter(fps=10), dpi=95)
    print("Saved  figures/task4_halfmoon_animation.gif")
except Exception as e:
    print(f"Animation not saved  -  {e}")
plt.close(fig_anim)

# ── Scene timing: (first_frame, last_frame_exclusive) ─────────────────────────
_SCENES = [(0, 50), (50, 100), (100, 150), (150, 220), (220, 270), (270, 300)]


def _st(fr, s):
    """Scene-local progress t in [0, 1] for scene index s."""
    a, b = _SCENES[s]
    return float(__import__('numpy').clip((fr - a) / max(b - a - 1, 1), 0.0, 1.0))


def _sm(v, lo, hi):
    return float(__import__('numpy').clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0))


def draw_aerial_scene(ax, frame):
    """
    30-second, 6-scene top-down aerial animation of halfmoon restoration.

    Scene breakdown (10 fps):
      Scene 1 (  0- 49)  Degraded dryland  - pan, cracks, dying shrubs, thin livestock
      Scene 2 ( 50- 99)  Pastoralists dig  - zoom in/out, arcs progressive
      Scene 3 (100-149)  Rainfall          - storm darkens, rain drops, water pools
      Scene 4 (150-219)  Regeneration      - time-lapse, green inside/outside halfmoons
      Scene 5 (220-269)  Ecosystem returns - birds, livestock, pastoralists walking
      Scene 6 (270-299)  Drone pullback    - wide restored landscape, birds crossing
    """
    ax.clear()
    ax.set_aspect("equal")
    ax.axis("off")

    ta = np.linspace(0, np.pi, 100)

    scene = 5
    for _si, (_sa, _sb) in enumerate(_SCENES):
        if _sa <= frame < _sb:
            scene = _si
            break

    # ─── Scene 1: Degraded Dryland (0-5 s) ───────────────────────────────────
    if scene == 0:
        ts = _st(frame, 0)
        pan = ts * 5.0
        ax.set_xlim(pan, 50.0 + pan)
        ax.set_ylim(2.0, 52.0)

        shimmer = float(0.016 * np.sin(frame * 0.52))
        ax.set_facecolor((float(0.83 + shimmer), 0.67, 0.40))

        # cracked soil
        for cx, cy, dx, dy in zip(AERO_CRACK_X, AERO_CRACK_Y,
                                   AERO_CRACK_DX, AERO_CRACK_DY):
            ax.plot([cx, cx + dx], [cy, cy + dy],
                    color="#3D2008", lw=0.9, alpha=0.55, zorder=2)

        # dried-out shrubs
        for sx, sy, sr in zip(AERO_DEAD_SHRUB_X, AERO_DEAD_SHRUB_Y,
                               AERO_DEAD_SHRUB_R):
            ax.add_patch(mpatches.Circle((sx, sy), sr,
                         color="#7A6018", alpha=0.55, zorder=3))
            ax.plot([sx - sr*0.55, sx + sr*0.45],
                    [sy + sr*0.20, sy + sr*0.75],
                    color="#5C441A", lw=0.7, alpha=0.45, zorder=3)

        # drifting dust
        dust_x = (AERO_DUST_X + AERO_DUST_DX * frame * 1.2) % 60
        ax.scatter(dust_x, AERO_DUST_Y,
                   s=4, color="#C8A870", alpha=0.28, linewidths=0, zorder=4)

        # thin, slow livestock
        lstk_x = (AERO_THIN_LSTK_X + AERO_THIN_LSTK_VX * frame * 0.7) % 57
        lstk_y = (AERO_THIN_LSTK_Y + AERO_THIN_LSTK_VY * frame * 0.5) % 57
        ax.scatter(lstk_x, lstk_y, s=14, color="#9E7B4A",
                   alpha=0.58, edgecolors="#6B4E25", linewidths=0.5, zorder=5)

    # ─── Scene 2: Pastoralists Arrive + Digging (5-10 s) ─────────────────────
    elif scene == 1:
        ts = _st(frame, 1)

        # camera: zoom into digging area first half, then pull back wide
        if ts < 0.42:
            zoom_f = ts / 0.42
            xl = float(np.interp(zoom_f, [0, 1], [4.0, 10.0]))
            xw = float(np.interp(zoom_f, [0, 1], [48.0, 32.0]))
        else:
            ease = (ts - 0.42) / 0.58
            xl = float(np.interp(ease, [0, 0.5, 1], [10.0, 4.0, -1.0]))
            xw = float(np.interp(ease, [0, 0.5, 1], [32.0, 46.0, 62.0]))
        ax.set_xlim(xl, xl + xw)
        ax.set_ylim(-1.0, 62.0)

        ax.set_facecolor((0.78, 0.63, 0.38))

        # fading cracks
        ca = float(max(0.0, 1.0 - ts * 1.4))
        if ca > 0.02:
            for cx, cy, dx, dy in zip(AERO_CRACK_X, AERO_CRACK_Y,
                                       AERO_CRACK_DX, AERO_CRACK_DY):
                ax.plot([cx, cx + dx], [cy, cy + dy],
                        color="#3D2008", lw=0.9, alpha=float(ca * 0.55), zorder=2)

        for sx, sy, sr in zip(AERO_DEAD_SHRUB_X[:16], AERO_DEAD_SHRUB_Y[:16],
                               AERO_DEAD_SHRUB_R[:16]):
            ax.add_patch(mpatches.Circle((sx, sy), sr,
                         color="#7A6018", alpha=0.42, zorder=3))

        # pastoralists walking from edge toward digging positions
        p_arr = _sm(ts, 0.00, 0.38)
        for ii, py_v in enumerate(AERO_PERSON_Y):
            px_v = float(np.interp(p_arr, [0, 1],
                                   [-4.0 + ii * 0.5, 7.0 + (ii % 5) * 9.0]))
            ax.add_patch(mpatches.Circle((px_v, py_v), 0.75,
                         color="#C07050", alpha=0.78, zorder=8))
            ax.plot([px_v, px_v], [py_v - 0.75, py_v - 2.1],
                    color="#8B4513", lw=1.3, alpha=0.72, zorder=8)

        # halfmoon arcs appearing one by one
        dig_p = _sm(ts, 0.12, 0.96)
        n_dug = int(round(dig_p * len(HM_POSITIONS)))
        for ii, (hpx, hpy) in enumerate(HM_POSITIONS):
            if ii >= n_dug:
                continue
            uf = float(np.clip(dig_p * len(HM_POSITIONS) - ii, 0.0, 1.0))
            x_arc = hpx + HM_R_A * np.cos(ta)
            y_arc = hpy + HM_R_A * np.sin(ta)
            n_pts = max(2, int(uf * len(ta)))
            bc = (float(0.52 + 0.12*(1-uf)), float(0.32 + 0.08*(1-uf)), 0.12)
            ax.plot(x_arc[:n_pts], y_arc[:n_pts], color=bc, lw=4.5,
                    solid_capstyle="round", alpha=float(0.55 + uf * 0.45), zorder=5)
            ax.plot([hpx - HM_R_A, hpx + HM_R_A], [hpy, hpy],
                    color=bc, lw=2.8, alpha=float(uf * 0.72), zorder=5)

    # ─── Scene 3: Rainfall (10-15 s) ─────────────────────────────────────────
    elif scene == 2:
        ts = _st(frame, 2)
        ax.set_xlim(-1.0, 61.0)
        ax.set_ylim(-1.0, 62.0)

        storm = float(_sm(ts, 0.0, 0.5) * (1.0 - _sm(ts, 0.55, 1.0)))
        ax.set_facecolor((
            float(np.clip(0.78 - 0.22*storm, 0, 1)),
            float(np.clip(0.63 - 0.08*storm, 0, 1)),
            float(np.clip(0.38 + 0.30*storm, 0, 1)),
        ))

        for hpx, hpy in HM_POSITIONS:
            x_arc = hpx + HM_R_A * np.cos(ta)
            y_arc = hpy + HM_R_A * np.sin(ta)
            ax.plot(x_arc, y_arc, color="#5D3A1A", lw=4.2,
                    solid_capstyle="round", alpha=0.88, zorder=5)
            ax.plot([hpx - HM_R_A, hpx + HM_R_A], [hpy, hpy],
                    color="#5D3A1A", lw=2.6, alpha=0.80, zorder=5)

        rain_a = float(_sm(ts, 0.12, 0.32) * (1.0 - _sm(ts, 0.72, 0.94)))
        if rain_a > 0.02:
            off = (frame * 3.8) % 60
            rx = (AERO_RAIN_X + off * 0.08) % 60
            ry = (AERO_RAIN_Y - off * 0.22) % 60
            ax.scatter(rx, ry, s=9, color="#7AC8F4",
                       alpha=float(rain_a * 0.88), linewidths=0, zorder=7)

        wf = float(_sm(ts, 0.28, 0.78))
        if wf > 0.02:
            for hpx, hpy in HM_POSITIONS:
                fx = np.append(hpx + HM_R_A*np.cos(ta), [hpx+HM_R_A, hpx-HM_R_A])
                fy = np.append(hpy + HM_R_A*np.sin(ta), [hpy, hpy])
                ax.fill(fx, fy, color=(0.16, 0.50, 0.86),
                        alpha=float(np.clip(wf * 0.62, 0, 0.62)), zorder=4)

    # ─── Scene 4: Regeneration / Time-lapse (15-22 s) ────────────────────────
    elif scene == 3:
        ts = _st(frame, 3)
        ax.set_xlim(-1.0, 61.0)
        ax.set_ylim(-1.0, 62.0)

        veg_in   = float(_sm(ts, 0.06, 0.80))
        spread_f = float(_sm(ts, 0.40, 1.00))
        water_f  = float(max(0.0, 1.0 - ts / 0.22))
        bg_gr    = float(_sm(ts, 0.10, 0.85))

        ax.set_facecolor((
            float(np.clip(0.78 - 0.34*bg_gr, 0, 1)),
            float(np.clip(0.62 + 0.22*bg_gr, 0, 1)),
            float(np.clip(0.38 - 0.12*bg_gr, 0, 1)),
        ))

        if spread_f > 0.02:
            for vvx, vvy, vvr in zip(AERO_VEG_X, AERO_VEG_Y, AERO_VEG_R):
                ax.add_patch(mpatches.Circle(
                    (vvx, vvy), vvr * spread_f * 1.4,
                    color="#388E3C", alpha=float(spread_f * 0.36), zorder=1))

        for hpx, hpy in HM_POSITIONS:
            x_arc = hpx + HM_R_A * np.cos(ta)
            y_arc = hpy + HM_R_A * np.sin(ta)
            fx = np.append(x_arc, [hpx+HM_R_A, hpx-HM_R_A])
            fy = np.append(y_arc, [hpy, hpy])

            if water_f > 0.02:
                ax.fill(fx, fy, color=(0.16, 0.50, 0.86),
                        alpha=float(water_f * 0.38), zorder=3)
            if veg_in > 0.02:
                vc = (float(0.12 + 0.10*(1-veg_in)),
                      float(0.50 + 0.28*veg_in), 0.12)
                ax.fill(fx, fy, color=vc,
                        alpha=float(np.clip(veg_in * 0.82, 0, 0.82)), zorder=4)
            if spread_f > 0.02:
                sr2 = HM_R_A * (1.06 + spread_f * 1.25)
                xs = np.append(hpx + sr2*np.cos(ta), [hpx+sr2, hpx-sr2])
                ys = np.append(hpy + sr2*np.sin(ta), [hpy, hpy])
                ax.fill(xs, ys, color="#2E7D32",
                        alpha=float(spread_f * 0.30), zorder=2)

            ax.plot(x_arc, y_arc, color="#5D3A1A", lw=4.0,
                    solid_capstyle="round", alpha=0.82, zorder=5)
            ax.plot([hpx - HM_R_A, hpx + HM_R_A], [hpy, hpy],
                    color="#5D3A1A", lw=2.5, alpha=0.72, zorder=5)

    # ─── Scene 5: Ecosystem Returns (22-27 s) ────────────────────────────────
    elif scene == 4:
        ts = _st(frame, 4)
        ax.set_xlim(-1.0, 61.0)
        ax.set_ylim(-1.0, 62.0)

        bird_f = float(_sm(ts, 0.00, 0.44))
        lstk_f = float(_sm(ts, 0.14, 0.64))
        psn_f  = float(_sm(ts, 0.28, 0.82))

        ax.set_facecolor((
            float(np.clip(0.44 - 0.06*ts, 0, 1)),
            float(np.clip(0.71 + 0.08*ts, 0, 1)),
            0.24,
        ))

        for vvx, vvy, vvr in zip(AERO_VEG_X, AERO_VEG_Y, AERO_VEG_R):
            ax.add_patch(mpatches.Circle(
                (vvx, vvy), vvr * 1.55, color="#388E3C", alpha=0.42, zorder=1))

        for hpx, hpy in HM_POSITIONS:
            x_arc = hpx + HM_R_A * np.cos(ta)
            y_arc = hpy + HM_R_A * np.sin(ta)
            fx = np.append(x_arc, [hpx+HM_R_A, hpx-HM_R_A])
            fy = np.append(y_arc, [hpy, hpy])
            ax.fill(fx, fy, color="#1B5E20", alpha=0.74, zorder=3)
            sr2 = HM_R_A * 2.1
            xs = np.append(hpx + sr2*np.cos(ta), [hpx+sr2, hpx-sr2])
            ys = np.append(hpy + sr2*np.sin(ta), [hpy, hpy])
            ax.fill(xs, ys, color="#2E7D32", alpha=0.30, zorder=2)
            ax.plot(x_arc, y_arc, color="#5D3A1A", lw=3.6,
                    solid_capstyle="round", alpha=0.76, zorder=5)
            ax.plot([hpx - HM_R_A, hpx + HM_R_A], [hpy, hpy],
                    color="#5D3A1A", lw=2.2, alpha=0.66, zorder=5)

        # birds flying in from the right edge
        if bird_f > 0.02:
            for bi in range(12):
                bx = float((AERO_BIRD_X0[bi] + AERO_BIRD_VX[bi] * bird_f * 58) % 63)
                by = float(AERO_BIRD_Y0[bi] % 60)
                wng = float(1.2 * (0.6 + 0.4 * np.sin(frame * 0.5 + bi * 1.1)))
                ax.plot([bx - wng, bx, bx + wng],
                        [by + wng*0.36, by, by + wng*0.36],
                        color="#2A2A2A", lw=1.0, alpha=float(bird_f * 0.82), zorder=8)

        if lstk_f > 0.02:
            ax.scatter(AERO_LSTK_X, AERO_LSTK_Y, s=30, color="#8D6E63",
                       alpha=float(lstk_f * 0.90),
                       edgecolors="#5D4037", linewidths=0.8, zorder=7)

        if psn_f > 0.02:
            for pi, py_v in enumerate(AERO_PERSON_Y[:7]):
                px_v = float((6.0 + pi*8.0 + psn_f*5.0) % 57.0)
                ax.add_patch(mpatches.Circle(
                    (px_v, py_v), 0.75, color="#C07050",
                    alpha=float(psn_f * 0.82), zorder=9))
                ax.plot([px_v, px_v], [py_v - 0.75, py_v - 2.1],
                        color="#8B4513", lw=1.2, alpha=float(psn_f * 0.76), zorder=9)

    # ─── Scene 6: Drone Pullback over Restored Landscape (27-30 s) ───────────
    elif scene == 5:
        ts = _st(frame, 5)
        margin = float(ts * 13.0)
        ax.set_xlim(-1.0 - margin, 61.0 + margin)
        ax.set_ylim(-1.0 - margin*0.85, 62.0 + margin*0.85)

        ax.set_facecolor((
            float(np.clip(0.40 - 0.04*ts, 0, 1)),
            float(np.clip(0.73 + 0.06*ts, 0, 1)),
            0.24,
        ))

        for vvx, vvy, vvr in zip(AERO_VEG_X, AERO_VEG_Y, AERO_VEG_R):
            ax.add_patch(mpatches.Circle(
                (vvx, vvy), vvr * 1.6, color="#388E3C", alpha=0.40, zorder=1))

        for hpx, hpy in HM_POSITIONS:
            x_arc = hpx + HM_R_A * np.cos(ta)
            y_arc = hpy + HM_R_A * np.sin(ta)
            fx = np.append(x_arc, [hpx+HM_R_A, hpx-HM_R_A])
            fy = np.append(y_arc, [hpy, hpy])
            ax.fill(fx, fy, color="#1B5E20", alpha=0.76, zorder=3)
            sr2 = HM_R_A * 2.2
            xs = np.append(hpx + sr2*np.cos(ta), [hpx+sr2, hpx-sr2])
            ys = np.append(hpy + sr2*np.sin(ta), [hpy, hpy])
            ax.fill(xs, ys, color="#2E7D32", alpha=0.30, zorder=2)
            ax.plot(x_arc, y_arc, color="#5D3A1A", lw=3.5,
                    solid_capstyle="round", alpha=0.75, zorder=5)
            ax.plot([hpx - HM_R_A, hpx + HM_R_A], [hpy, hpy],
                    color="#5D3A1A", lw=2.2, alpha=0.65, zorder=5)

        # birds crossing the frame during pullback
        for bi in range(14):
            bx = float((AERO_BIRD_X0[bi] + AERO_BIRD_VX[bi] * (1.2 + ts) * 62) % 72 - 6)
            by = float(AERO_BIRD_Y0[bi] % 60)
            wng = float(1.3 * (0.6 + 0.4 * np.sin(frame * 0.5 + bi * 1.1)))
            ax.plot([bx - wng, bx, bx + wng],
                    [by + wng*0.36, by, by + wng*0.36],
                    color="#2A2A2A", lw=1.0, alpha=0.76, zorder=8)

        ax.scatter(AERO_LSTK_X, AERO_LSTK_Y, s=30, color="#8D6E63", alpha=0.90,
                   edgecolors="#5D4037", linewidths=0.8, zorder=7)


N_FRAMES = 300

fig_anim, ax_anim = plt.subplots(figsize=(9.5, 9.5))
fig_anim.patch.set_facecolor("#111111")
fig_anim.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)


def _animate(frame):
    draw_aerial_scene(ax_anim, frame)


try:
    anim = manimate.FuncAnimation(
        fig_anim, _animate, frames=N_FRAMES, interval=100, repeat=True,
    )
    anim.save("figures/task4_halfmoon_animation.gif",
              writer=manimate.PillowWriter(fps=10), dpi=95)
    print("Saved  figures/task4_halfmoon_animation.gif")
except Exception as e:
    print(f"Animation not saved  -  {e}")
plt.close(fig_anim)

# SECTION 7: EXPORT
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

benefits_table.to_csv("outputs/task4_halfmoon_per_unit_benefits.csv", index=False)
print("Data exported -> outputs/task4_halfmoon_per_unit_benefits.csv")

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SECTION 7: IMPLEMENTATION ROADMAP
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

print(f"""
â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•-
â•‘     HALFMOON CAMPAIGN  -  KEY FINDINGS & RECOMMENDATIONS         â•‘
â• â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•£
â•‘  PER-HALFMOON UNIT (r=5m, catchment {A_c:.1f} m2):                    â•‘
â•‘  â€¢ Annual runoff captured:           {runoff_captured_m3:.2f} m3 / yr              â•‘
â•‘  â€¢ Extra water infiltrated:          {extra_infiltration_m3:.2f} m3 / yr              â•‘
â•‘  â€¢ Biomass productivity gain:        {biomass_gain_per_unit_kg:.2f} kg DM / yr           â•‘
â•‘  â€¢ CO2 sequestered:                  {kg_CO2_seq:.2f} kg / yr               â•‘
â•‘  â€¢ Livestock feed days generated:    {FEED_DAYS_FROM_HALFMOON:.2f} days / yr             â•‘
â•‘  â€¢ Annual direct economic value:     ${total_benefit_usd_yr:.2f} / yr              â•‘
â•‘    (forage ${benefit_forage_usd:.3f}  +  water ${benefit_water_usd:.3f}  +  carbon ${benefit_carbon_usd:.4f})  â•‘
â•‘  â€¢ At 30 units/ha:                   ${total_benefit_usd_yr*30:.1f} / ha / yr            â•‘
â•‘  â€¢ 20-yr direct economic BCR:        {BCR:.2f}x (direct benefits only)         â•‘
â•‘    Investment case rests on food security, resilience &           â•‘
â•‘    ecosystem co-benefits  -  not captured in direct monetisation.   â•‘
â•‘  â€¢ Construction cost: ${CONSTRUCTION_COST_USD}/unit   Maintenance: ${MAINTENANCE_COST_USD}/unit/yr        â•‘
â• â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•£
â•‘  CAMPAIGN SCALE TARGETS (30 halfmoons/ha; 22M ha degraded):      â•‘
â•‘  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â•‘
â•‘  â”‚ Scenario        â”‚ Units (M) â”‚ Ha rest.(M) â”‚ 20yr cost    â”‚  â•‘
â•‘  â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤  â•‘
â•‘  â”‚ Entry point     â”‚   0.5     â”‚   0.017     â”‚  $22.5M      â”‚  â•‘
â•‘  â”‚ Pilot  (10%)    â”‚  66       â”‚   2.2       â”‚  $2.97B      â”‚  â•‘
â•‘  â”‚ Medium (25%)    â”‚ 165       â”‚   5.5       â”‚  $7.43B      â”‚  â•‘
â•‘  â”‚ Full   (60%)    â”‚ 396       â”‚  13.2       â”‚  $17.82B     â”‚  â•‘
â•‘  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â•‘
â•‘                                                                  â•‘
â•‘  RECOMMENDED ENTRY POINT:                                        â•‘
â•‘  â€¢ 500,000 halfmoons in 5 priority districts                     â•‘
â•‘  â€¢ Integrate with WFP Food-for-Assets (FFA) labour programmes    â•‘
â•‘  â€¢ Combine with FMNR (Farmer-Managed Natural Regeneration)       â•‘
â•‘  â€¢ Pair with charcoal alternatives to break the feedback loop    â•‘
â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
""")
