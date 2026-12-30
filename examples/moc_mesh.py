"""Plots a characteristic mesh over a parabolic expansion surface."""
import matplotlib.pyplot as plt
import numpy as np

from hypyrider.moc_mesh import build_moc_mesh

GAMMA = 1.2
WALL = {"x1": 3.5010548, "x2": 9.39262, "r1": 3.5507, "r2": 2.5}

mesh = build_moc_mesh(7, np.sqrt(GAMMA * 287 * 231.64), GAMMA, WALL)
for line in mesh + [[row[j] for row in mesh if j < len(row)] for j in range(len(mesh))]:
    plt.plot([p.x for p in line], [p.r for p in line], "k.-", linewidth=0.5, markersize=3)

x = np.linspace(WALL["x1"], WALL["x2"], 300)
fraction = (x - WALL["x1"]) / (WALL["x2"] - WALL["x1"])
plt.plot(x, WALL["r1"] + (WALL["r2"] - WALL["r1"]) * fraction**2, "r", label="Wall")
plt.xlabel("x")
plt.ylabel("r")
plt.axis("equal")
plt.legend()
plt.show()
