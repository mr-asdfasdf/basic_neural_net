import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    pos = x >= 0
    out = np.empty_like(x)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


x = np.linspace(-4, 4, 400)
y = sigmoid(x)
dy = y * (1.0 - y)

# Span x = 8 (-4 to 4), span y = 2 (-0.5 to 1.5) -> 4:1 aspect ratio
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.plot(x, y, label=r"$\sigma(x) = \frac{1}{1+e^{-x}}$", linewidth=2)
ax.plot(x, dy, label=r"$\sigma'(x) = \sigma(x)(1-\sigma(x))$", linewidth=2, linestyle="--")

ax.set_xlim(-1, 1)
ax.set_ylim(0, 2)
ax.set_aspect("equal", adjustable="box")

ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax.grid(True, which="major", alpha=0.4)
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)

ax.set_title("Sigmoid & Derivative — True 1:1 Data Units")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(loc="upper left")

plt.tight_layout()
plt.show()
