""" 
Plot BLEU, chrF and COMET scores of different chain lengths
"""

import pandas as pd
import matplotlib.pyplot as plt

final = pd.read_csv("outputs/rq1_opus/final_scores.csv").set_index("chain")

rows = []
for chain in final[final["pivots"] == 2].index:
    langs = chain.split(" > ")
    route = [f"{langs[0]} > en",  # 0 pivots: direct
             f"{langs[0]} > {langs[1]} > en",
             chain]                                
    for p, name in enumerate(route):
        rows.append({"route": chain, "pivots": p, "chain_used": name,
                     "bleu": final.loc[name, "rel_bleu"],
                     "chrf": final.loc[name, "rel_chrf"],
                     "comet": final.loc[name, "rel_comet"]})

routes = pd.DataFrame(rows)
print(routes.head(15))

METRICS = {"bleu":  ("BLEU",  "#6a4ce2", "o", "-"),
           "chrf":  ("chrF",  "#f2a600", "s", "--"),
           "comet": ("COMET", "#ee7fac", "^", ":")}
route_names = list(routes["route"].unique())

fig, axs = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
for i in range(6):
    route = route_names[i]
    ax = axs[i % 2, i // 2]
    data = routes[routes["route"] == route]
    for metric in ("bleu", "chrf", "comet"):
        if data[metric].isna().all():
            continue
        label, color, marker, style = METRICS[metric]
        ax.plot(data["pivots"], data[metric], color=color, marker=marker, ls=style,
                lw=2, ms=7, label=label)
        last = data[metric].iloc[-1]
        ax.annotate(f"{last:.2f}", (2, last), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color="#444444")
    ax.axhline(1.0, color="grey", lw=0.8, ls=":")
    ax.set_title(route, fontsize=10)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["direct", "1 pivot", "2 pivots"])
    ax.set_xlim(-0.2, 2.35)
    ax.grid(axis="y", color="#e4e3de", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

for ax in axs[:, 0]:
    ax.set_ylabel("Score relative to direct translation")

handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
fig.suptitle("Translation quality vs. number of pivot languages")
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
fig.savefig("outputs/rq1_opus/routes.png")
print("saved outputs/rq1_opus/routes.png")