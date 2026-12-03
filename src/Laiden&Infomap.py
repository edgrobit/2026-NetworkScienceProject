import random, pickle
from pathlib import Path
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import igraph as ig
from matplotlib.collections import LineCollection

REPO_ROOT = Path(__file__).resolve().parent.parent

PROCESSED = REPO_ROOT / "data" / "processed"
FIGURES = REPO_ROOT / "results" / "figures"
RESULTS = REPO_ROOT / "results"

REAL_GRAPH = PROCESSED / "nordic_graph.pkl"
SEED = 42

with open(REAL_GRAPH, "rb") as f:
    G = pickle.load(f)
print("Loaded real graph")
#print("countries:", sorted({G.nodes[n]["country"] for n in G}))

with open(PROCESSED / "community_labels.pkl", "rb") as f:
    Louvain_labels = pickle.load(f)
print("Loading Louvain labels")

g = ig.Graph.from_networkx(G)
names = g.vs["_nx_name"]

infomap = g.community_infomap(edge_weights="capacity", trials=10)
infomap_sorted = sorted(infomap.sizes(), reverse=True)
#print(len(infomap))
#print(g.modularity(infomap, weights="capacity"))
#print(infomap_sorted[:10])

leiden = g.community_leiden(objective_function="modularity", weights="capacity", n_iterations=-1)
leiden_sorted = sorted(leiden.sizes(), reverse=True)
#print(len(leiden))
#print(g.modularity(leiden, weights="capacity"))
#print(leiden_sorted[:10])

louvain_list = [Louvain_labels[name] for name in names]

print(ig.compare_communities(louvain_list, leiden.membership, method="nmi"))
print(ig.compare_communities(louvain_list, infomap.membership, method="nmi"))

nested = pd.crosstab(pd.Series(infomap.membership, name="infomap"),
                     pd.Series(louvain_list, name="louvain"))

nested_test = (nested.max(axis=1)/nested.sum(axis=1)).mean()
print(nested_test)

# ---------------------------------------------------------------- maps

x = np.array([G.nodes[n]["x"] for n in names])
y = np.array([G.nodes[n]["y"] for n in names])
edge_list = g.get_edgelist()                       # pairs of vertex indices
segs = [[(x[u], y[u]), (x[v], y[v])] for u, v in edge_list]

def boundary_mask(labels):
    """True for edges whose two ends are in different communities."""
    return np.array([labels[u] != labels[v] for u, v in edge_list])

def match_to_louvain(labels):
    """Translate each community to the Louvain community most of its members are in."""
    table = pd.crosstab(pd.Series(labels), pd.Series(louvain_list))
    best = table.idxmax(axis=1)                    # community -> Louvain label
    return [best[l] for l in labels]

lv_border = boundary_mask(louvain_list)

fig, axes = plt.subplots(1, 2, figsize=(14, 9))
for ax, part, title in [(axes[0], leiden.membership, "Leiden vs. Louvain"),
                        (axes[1], infomap.membership, "Infomap vs. Louvain")]:
    other_border = boundary_mask(part)
    disagree = np.array(match_to_louvain(part)) != np.array(louvain_list)

    # all lines, faint
    ax.add_collection(LineCollection(segs, color="#d9d8d4", lw=0.5))
    # borders only the other method draws (inside a Louvain community)
    only_other = [s for s, b in zip(segs, other_border & ~lv_border) if b]
    ax.add_collection(LineCollection(only_other, color="#eb6834", lw=1.2,
                      label=f"Border only in {title.split()[0]} (n={len(only_other)})"))
    # Louvain borders
    lv = [s for s, b in zip(segs, lv_border) if b]
    ax.add_collection(LineCollection(lv, color="#104281", lw=1.6,
                      label=f"Louvain border (n={len(lv)})"))
    # substations, highlighted where the matched community differs
    ax.scatter(x[~disagree], y[~disagree], s=3, c="#8a8984", zorder=3,
               label="Substation, same community")
    ax.scatter(x[disagree], y[disagree], s=14, c="#e34948", zorder=4,
               label=f"Substation, different community (n={disagree.sum()})")

    ax.autoscale()
    ax.set_aspect(1.6)
    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Latitude")

plt.tight_layout()
plt.savefig(FIGURES / "community_comparison_map.png", dpi=200)
plt.show()
