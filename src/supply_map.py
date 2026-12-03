"""Supply and demand figures (context for the network description).

Figure 1  supply_demand_map.png
    Left : grid map, circle area = installed generation at the substation,
           colour = source (supply > demand) or sink (demand > supply).
    Right: installed generation vs. peak-hour demand per country.
Figure 2  supply_by_fuel.png
    One small map per fuel group (wind, solar, hydro, fossil, nuclear, other).

Run build_graph.py first. Both figures are saved to results/figures/.
Note: generation = INSTALLED capacity (powerplantmatching), not output at the peak hour.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
from build_graph import OUT_DIR, DATA_DIR, YEAR, COUNTRY_NAMES, is_true

SUPPLY, DEMAND, OTHER, GRID = "#eb6834", "#2a78d6", "#b4b2a9", "#d3d1c7"
FIG_DIR = OUT_DIR.parent.parent / "results" / "figures"

FUEL_GROUPS = {
    "Wind": ["Wind"],
    "Solar": ["Solar"],
    "Hydro": ["Hydro"],
    "Fossil (gas, coal, lignite, oil)": ["Natural Gas", "Hard Coal", "Lignite", "Oil"],
    "Nuclear": ["Nuclear"],
    "Other (biomass, waste, batteries, ...)": ["Solid Biomass", "Biogas", "Waste", "Battery",
                                               "Other", "Geothermal", "Hydrogen Storage"],
}


# =====================================================================
# Shared helpers
# =====================================================================
def load_grid():
    """Nodes, plus the edges as line segments for drawing."""
    nodes = pd.read_csv(OUT_DIR / "nordic_nodes.csv", index_col=0)
    edges = pd.read_csv(OUT_DIR / "nordic_edges.csv")
    pos = nodes[["x", "y"]]
    edges = edges.join(pos, on="u").join(pos, on="v", rsuffix="_v")
    segs = [[(a, b), (c, d)] for a, b, c, d in edges[["x", "y", "x_v", "y_v"]].to_numpy()]
    return nodes, segs


def size(mw, scale=25):
    """Circle area grows with installed MW."""
    return 4 + np.asarray(mw) / scale


def draw_grid(ax, segs, lw=0.5):
    ax.add_collection(LineCollection(segs, color=GRID, lw=lw, zorder=1))


def tidy_map(ax, ticks=True):
    ax.autoscale()
    ax.set_aspect(1.6)                       # degrees of longitude are shorter up north
    if ticks:
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    else:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)


def assigned_plants(nodes):
    """Power plants with the substation they are assigned to
    (same filters and nearest-substation rule as build_graph.add_supply_demand)."""
    plants = pd.read_csv(DATA_DIR / "powerplants.csv").dropna(subset=["lat", "lon", "Capacity"])
    operating = ((plants["DateIn"].isna() | (plants["DateIn"] <= YEAR)) &
                 (plants["DateOut"].isna() | (plants["DateOut"] > YEAR)))
    plants = plants[operating & (plants["Fueltype"] != "Heat Storage")].copy()

    ac = nodes[~is_true(nodes["dc"])]
    plants["bus"] = None
    for code, name in COUNTRY_NAMES.items():
        buses = ac[ac["country"] == code]
        here = plants["Country"] == name
        if len(buses) == 0 or not here.any():
            continue
        tree = cKDTree(buses[["x", "y"]].to_numpy())
        _, idx = tree.query(plants.loc[here, ["lon", "lat"]].to_numpy())
        plants.loc[here, "bus"] = buses.index[idx]
    plants = plants.dropna(subset=["bus"])

    fuel_to_group = {f: g for g, fuels in FUEL_GROUPS.items() for f in fuels}
    plants["group"] = plants["Fueltype"].map(fuel_to_group)
    return plants


# =====================================================================
# Figure 1: sources vs sinks + country balance
# =====================================================================
def supply_demand_figure(nodes, segs):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 10),
                                 gridspec_kw={"width_ratios": [1.15, 1]})
    draw_grid(ax, segs)

    sinks = nodes[nodes["role"] == "sink"]
    transit = nodes[nodes["role"] == "transit"]
    sources = nodes[nodes["role"] == "source"].sort_values("supply_mw", ascending=False)

    ax.scatter(transit["x"], transit["y"], s=3, c=OTHER, zorder=2,
               label=f"HVDC converter, no load (n={len(transit)})")
    ax.scatter(sinks["x"], sinks["y"], s=5, c=DEMAND, zorder=2,
               label=f"Sink: demand > supply (n={len(sinks)})")
    ax.scatter(sources["x"], sources["y"], s=size(sources["supply_mw"]), c=SUPPLY,
               alpha=0.75, edgecolors="white", linewidths=0.4, zorder=3,
               label=f"Source: supply > demand (n={len(sources)})")
    for mw in (500, 2000, 5000):              # size key
        ax.scatter([], [], s=size(mw), c=SUPPLY, alpha=0.75, edgecolors="white",
                   label=f"{mw:,} MW installed")
    tidy_map(ax)
    ax.set_title("Installed generation per substation")
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelspacing=1.1)

    bal = nodes.groupby("country")[["supply_mw", "demand_mw"]].sum() / 1000   # GW
    bal = bal.sort_values("demand_mw")
    y, h = np.arange(len(bal)), 0.38
    bx.barh(y + h / 2, bal["supply_mw"], h, color=SUPPLY, label="Installed generation")
    bx.barh(y - h / 2, bal["demand_mw"], h, color=DEMAND, label="Demand at peak hour")
    for yi, (s, d) in enumerate(bal.to_numpy()):
        bx.text(s + 3, yi + h / 2, f"{s:.0f}", va="center", fontsize=8, color="#52514e")
        bx.text(d + 3, yi - h / 2, f"{d:.0f}", va="center", fontsize=8, color="#52514e")
    bx.set_yticks(y, bal.index)
    bx.set_xlabel("GW")
    bx.set_title("Per country: installed generation vs. peak demand")
    bx.legend(loc="lower right", frameon=False)
    bx.grid(axis="x", alpha=0.3)
    for s in ["top", "right"]:
        bx.spines[s].set_visible(False)
    bx.text(0, -1.4, "Demand: ENTSO-E load at the joint peak hour of the 9 countries.\n"
                     "Generation: installed capacity (powerplantmatching), not actual output.",
            fontsize=8, color="#52514e", va="top")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "supply_demand_map.png", dpi=200)
    return fig


# =====================================================================
# Figure 2: one small map per fuel group
# =====================================================================
def fuel_figure(nodes, segs, plants):
    mw = plants.groupby(["group", "bus"])["Capacity"].sum()
    fig, axes = plt.subplots(2, 3, figsize=(15, 13))
    for ax, group in zip(axes.flat, FUEL_GROUPS):
        draw_grid(ax, segs, lw=0.4)
        g = mw.loc[group].sort_values(ascending=False) if group in mw.index.get_level_values(0) \
            else pd.Series(dtype=float)
        xy = nodes.loc[g.index, ["x", "y"]]
        ax.scatter(xy["x"], xy["y"], s=size(g.to_numpy(), scale=20), c=SUPPLY, alpha=0.7,
                   edgecolors="white", linewidths=0.3, zorder=2)
        tidy_map(ax, ticks=False)
        ax.set_title(f"{group}\n{g.sum() / 1000:.0f} GW at {len(g)} substations", fontsize=11)

    for mw_ref in (500, 2000, 5000):          # size key in the first panel
        axes.flat[0].scatter([], [], s=size(mw_ref, scale=20), c=SUPPLY, alpha=0.7,
                             edgecolors="white", label=f"{mw_ref:,} MW")
    axes.flat[0].legend(loc="upper left", fontsize=8, frameon=False, labelspacing=1.2,
                        title="Installed per substation", title_fontsize=8)
    fig.suptitle(f"Installed generation by fuel group, assigned to the nearest substation ({YEAR})",
                 fontsize=13)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "supply_by_fuel.png", dpi=200)
    return fig


# =====================================================================
if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    nodes, segs = load_grid()
    plants = assigned_plants(nodes)

    supply_demand_figure(nodes, segs)
    fuel_figure(nodes, segs, plants)

    table = (plants.groupby(["Country", "group"])["Capacity"].sum()
             .unstack(fill_value=0) / 1000).round(1)
    print("Installed GW per country and fuel group:")
    print(table[list(FUEL_GROUPS)].to_string())
    print(f"\nSaved to {FIG_DIR}: supply_demand_map.png, supply_by_fuel.png")
    plt.show()
