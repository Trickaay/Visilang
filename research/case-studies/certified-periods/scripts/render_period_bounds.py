"""Render the saved report's table. This does not rerun a certificate verifier."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "data/certified_period_radii.json").read_text())
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "svg.fonttype": "none", "svg.hashsalt": "dra-preview-v01"})
fig, ax = plt.subplots(figsize=(10.8, 5.6), constrained_layout=True)
colors = ["#176b64", "#ac542d"]
markers = ["o", "s"]
for curve, color, marker in zip(data["curves"], colors, markers):
    xs = [p["vertices"] for p in curve["points"]]
    ys = [p["radius"] for p in curve["points"]]
    ax.plot(xs, ys, marker=marker, markersize=6, linewidth=1.3,
            color=color, label=curve["id"])
    ax.annotate(f'{curve["id"]}: {ys[-1]:.6f}', (xs[-1], ys[-1]),
                xytext=(-6, 13 if curve["id"] == "E2" else -20),
                textcoords="offset points", ha="right", color=color, fontsize=11)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(600, 240000)
ax.set_ylim(0.004, 0.14)
ax.set_xlabel("Mesh vertices (log scale)", labelpad=10)
ax.set_ylabel("Certificate radius (dimensionless; log scale)", labelpad=10)
ax.set_xticks([1000, 10000, 100000])
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
ax.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[]))
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=[]))
ax.grid(True, which="major", color="#d9dedb", linewidth=0.7)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#a3aaa6")
ax.tick_params(colors="#343c39")
ax.legend(title="Auxiliary elliptic curve", frameon=False, loc="upper right")
ax.set_title("Reported finite certificate bounds", loc="left", fontsize=16, pad=16)
out = root / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "certified-period-radii.svg", metadata={"Date": None}, facecolor="white")
fig.savefig(out / "certified-period-radii.png", dpi=160, facecolor="white")
print("Rendered 8 source-table observations; no numerical experiment rerun.")
