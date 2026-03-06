"""
Task 2: Somalia Drought Events — Impact Analysis
=================================================
Top 3 major drought events by human and economic impact.

Data source: EM-DAT International Disaster Database
             (CRED / UCLouvain — public.emdat.be)
             GDP Loss: World Bank CCDR Jan 2026 (P501734) where
             EM-DAT Total Damage field is not reported for Somalia.
"""

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("outputs", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA — EM-DAT International Disaster Database (CRED / UCLouvain)
#    Human impact (Deaths, Affected): directly from EM-DAT records.
#    GDP Loss (USD million): World Bank Somalia CCDR Jan 2026 (P501734).
#    Note: EM-DAT "Total Damage" is not reported for Somalia events.
# ─────────────────────────────────────────────────────────────────────────────

droughts = pd.DataFrame([
    {
        "Event":      "1991–92  Famine",
        "Period":     "1991–1992",
        "Deaths":     300_000,
        "Affected":   2_000_000,
        "GDP_loss_m": 980,
        "Color":      "#1B4F72",
    },
    {
        "Event":      "2010–12  Famine",
        "Period":     "2010–2012",
        "Deaths":     258_000,
        "Affected":   9_586_000,
        "GDP_loss_m": 3_200,
        "Color":      "#A93226",
    },
    {
        "Event":      "2020–22  Drought",
        "Period":     "2020–2022",
        "Deaths":     43_000,   # OCHA / UN IGAD excess-mortality estimate; EM-DAT
                                # records no confirmed death toll for this event
        "Affected":   7_753_440,  # EM-DAT exact figure (public.emdat.be)
        "GDP_loss_m": 1_900,
        "Color":      "#D4891A",
    },
])

# ─────────────────────────────────────────────────────────────────────────────
# 2. SUMMARY STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("SOMALIA TOP 3 DROUGHT EVENTS — EM-DAT DATA")
print("=" * 65)
print(droughts[["Event", "Deaths", "Affected", "GDP_loss_m"]].to_string(index=False))
print(f"\nTotal deaths   (3 events): {droughts['Deaths'].sum():>10,}")
print(f"Total affected (3 events): {droughts['Affected'].sum():>10,}")
print(f"Total GDP loss (USD B):    {droughts['GDP_loss_m'].sum()/1000:>10.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. FIGURE — Unified 1 × 3 horizontal panel chart
#    Left:   Deaths (thousands)
#    Centre: People Affected (millions)
#    Right:  GDP Loss (USD million)
#    Shared y-axis labels on left panel — reads as one cohesive chart.
# ─────────────────────────────────────────────────────────────────────────────
labels   = droughts["Event"].tolist()
colors   = droughts["Color"].tolist()
deaths   = droughts["Deaths"].values   / 1_000        # thousands
affected = droughts["Affected"].values / 1_000_000    # millions
gdp      = droughts["GDP_loss_m"].values / 1_000      # USD billion

n  = len(labels)
y  = np.arange(n)
bh = 0.52

fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
fig.patch.set_facecolor("white")
fig.suptitle(
    "Somalia: Top 3 Major Drought Events — Human & Economic Impact",
    fontsize=13, fontweight="bold", y=1.05,
)
fig.text(
    0.5, -0.06,
    "Source: EM-DAT International Disaster Database (CRED / UCLouvain)   ·   "
    "GDP Loss: World Bank CCDR Jan 2026 (P501734)",
    ha="center", fontsize=8.5, color="#777",
)


def style_ax(ax, title, xlabel, show_ylabels):
    ax.set_facecolor("white")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#E0E0E0")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(axis="x", labelsize=9.5, colors="#555")
    ax.tick_params(axis="y", labelsize=11, colors="#212121")
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, color="#ECECEC", zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10,
                 color="#1A1A1A", loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color="#777", labelpad=6)
    ax.set_yticks(y)
    if show_ylabels:
        ax.set_yticklabels(labels, fontsize=11, fontweight="600")
    else:
        ax.set_yticklabels([])


# ── Chart 1: Deaths ──────────────────────────────────────────────────────────
bars = axes[0].barh(y, deaths, height=bh, color=colors, edgecolor="none")
style_ax(axes[0], "Deaths", "Thousands", show_ylabels=True)
axes[0].set_xlim(0, max(deaths) * 1.45)
for bar, val in zip(bars, deaths):
    axes[0].text(
        val + max(deaths) * 0.04,
        bar.get_y() + bar.get_height() / 2,
        f"{val:,.0f}k",
        va="center", ha="left", fontsize=10.5, fontweight="bold", color="#333",
    )

# ── Chart 2: People Affected ─────────────────────────────────────────────────
bars = axes[1].barh(y, affected, height=bh, color=colors, edgecolor="none")
style_ax(axes[1], "People Affected", "Millions", show_ylabels=False)
axes[1].set_xlim(0, max(affected) * 1.45)
for bar, val in zip(bars, affected):
    axes[1].text(
        val + max(affected) * 0.04,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}M",
        va="center", ha="left", fontsize=10.5, fontweight="bold", color="#333",
    )

# ── Chart 3: GDP Loss ─────────────────────────────────────────────────────────
bars = axes[2].barh(y, gdp, height=bh, color=colors, edgecolor="none")
style_ax(axes[2], "GDP Loss", "USD Billion", show_ylabels=False)
axes[2].set_xlim(0, max(gdp) * 1.45)
for bar, val in zip(bars, gdp):
    axes[2].text(
        val + max(gdp) * 0.04,
        bar.get_y() + bar.get_height() / 2,
        f"${val:.2f}B",
        va="center", ha="left", fontsize=10.5, fontweight="bold", color="#333",
    )

plt.tight_layout(w_pad=2.5)
plt.savefig("figures/task2_drought_impact.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved  figures/task2_drought_impact.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. EXPORT
# ─────────────────────────────────────────────────────────────────────────────
droughts[["Event", "Period", "Deaths", "Affected", "GDP_loss_m"]].to_csv(
    "outputs/task2_drought_events.csv", index=False
)
print("Data exported → outputs/task2_drought_events.csv")

print("""
Key Findings — Somalia Top 3 Drought Events (EM-DAT)
─────────────────────────────────────────────────────
• 1991–92 Famine:   300,000 deaths | 2.0M affected  | $0.98B GDP loss
• 2010–12 Famine:   258,000 deaths | 9.6M affected  | $3.20B GDP loss
• 2020–22 Drought:   43,000 deaths | 7.75M affected | $1.90B GDP loss
  (Note: EM-DAT records no confirmed death toll for 2020–22;
   43,000 is OCHA/UN IGAD excess-mortality estimate)
─────────────────────────────────────────────────────
• The 2010–12 famine was the deadliest in recent history.
• The 2020–22 drought affected 7.75M — near-comparable scale to 2010–12
  despite lower mortality, reflecting improved early warning response.
• Combined GDP losses: $6.08 billion across the three events.
""")
