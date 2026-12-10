"""Reproduce Fig. 1 with NumPy and Matplotlib. From the repository root, run python checks/plot_transient_growth.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def orbit(steps=50):
    """Return the determinant and nonsinglet coefficients, starting at (0.1, 0.01)."""
    values = np.empty((steps + 1, 2))
    values[0] = [0.1, 0.01]
    # R = (2I + L)^-1 on the two internal levels 0 and 2/9.
    inverse = np.array([0.5, 0.45])
    for n in range(steps):
        x = values[n]
        u = x / np.linalg.norm(x)
        # On this family the frozen ray is [x]+; its overlap is positive.
        w = (inverse * x) / (1 - u @ (inverse * u))
        raw_norm = np.linalg.norm(w)
        values[n + 1] = min(1.0, 1.2 * np.arcsinh(raw_norm)) * (w / raw_norm)
    return values


def draw():
    x = orbit()
    n = np.arange(len(x))
    amplitude = x[:, 1] / x[0, 1]
    ratio = x[:, 1] / x[:, 0]
    ratio /= ratio[0]
    np.testing.assert_allclose(ratio, 0.9**n, rtol=2e-14)
    peak = int(np.argmax(amplitude))

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7,
    })
    fig, ax = plt.subplots(figsize=(119 / 25.4, 59 / 25.4))
    fig.subplots_adjust(left=0.135, bottom=0.20, right=0.975, top=0.965)
    ax.plot(n, amplitude, color="#141414", lw=1.6, label="Nonsinglet amplitude")
    ax.plot(n, ratio, color="#414141", lw=1.35, linestyle=(0, (4, 2.4)),
            label="Nonsinglet/determinant ratio")
    ax.plot(peak, amplitude[peak], marker="o", ms=4.8, mfc="white", mec="black", mew=1)
    ax.set(xlabel="Iteration n", ylabel="Multiple of initial value",
           xticks=np.arange(0, 51, 10), yticks=[0, 0.5, 1, 1.5, 2],
           xlim=(-0.4, 50.5), ylim=(-0.03, 2.22))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3)
    ax.legend(loc="upper right", frameon=False, handlelength=2, borderpad=0.15)
    folder = Path(__file__).resolve().parent
    for extension in ("pdf", "eps"):
        fig.savefig(folder / f"Fig1.{extension}")
    plt.close(fig)
    print(f"First-step factor {amplitude[1]:.9f}; maximum at n={peak}, "
          f"amplitude {x[peak, 1]:.9f}; ratio at n={peak}: {ratio[peak]:.9f} of its initial value.")


if __name__ == "__main__":
    draw()
