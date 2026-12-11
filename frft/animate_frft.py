
import numpy as np
import torch
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter

from frft import frft


# --------------------------------------------------
# Parameters
# --------------------------------------------------

N = 256
n_frames = 121

method = "chirp"

n = torch.arange(N, dtype=torch.float64)
x = (n - N // 2) / np.sqrt(N)

# Gaussian wave packet with a phase modulation
x0 = torch.exp(-(x / 0.7) ** 2) * torch.exp(1j * 8 * x)
x0 = x0.to(torch.complex128)

# FrFT orders: from 0 to 4
orders = np.linspace(0, 4, n_frames)


# --------------------------------------------------
# Precompute FrFT results
# --------------------------------------------------

print("Calculating FrFT for all animation frames...")

results = []

for i, a in enumerate(orders):
    y = frft(x0, float(a), method=method)
    results.append(y.detach().cpu().numpy())

    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{n_frames} frames calculated")

print("Done!")


# --------------------------------------------------
# Calculate fixed vertical limits
# --------------------------------------------------

real_max = 1.1 * max(
    np.max(np.abs(y.real)) for y in results
)

imag_max = 1.1 * max(
    np.max(np.abs(y.imag)) for y in results
)

intensity_max = 1.1 * max(
    np.max(np.abs(y) ** 2) for y in results
)


# --------------------------------------------------
# Figure
# --------------------------------------------------

fig, axes = plt.subplots(
    3, 1,
    figsize=(9, 7),
    sharex=True,
    constrained_layout=True
)

lines = []

labels = ["Real", "Imaginary", "Intensity"]

for i, label in enumerate(labels):
    line, = axes[i].plot(x, np.zeros(N), lw=1.5)
    axes[i].set_ylabel(label)
    axes[i].grid(alpha=0.3)
    lines.append(line)

# Fixed vertical limits
axes[0].set_ylim(-real_max, real_max)
axes[1].set_ylim(-imag_max, imag_max)
axes[2].set_ylim(0, intensity_max)

# Horizontal limits
axes[-1].set_xlim(x.min(), x.max())

# Title
axes[0].set_title("Fractional Fourier Transform", pad=12)

# FrFT order annotation, separate from the title
order_text = fig.text(
    0.5, 0.96, "",
    ha="center",
    va="top",
    bbox=dict(
        facecolor="white",
        alpha=0.8,
        edgecolor="none"
    )
)

axes[-1].set_xlabel(r"$x$")


# --------------------------------------------------
# Animation update
# --------------------------------------------------

def update(frame):

    a = orders[frame]
    y = results[frame]

    real = y.real
    imag = y.imag
    intensity = np.abs(y) ** 2

    lines[0].set_ydata(real)
    lines[1].set_ydata(imag)
    lines[2].set_ydata(intensity)

    order_text.set_text(rf"FrFT order: $a = {a:.2f}$")

    return lines + [order_text]


# --------------------------------------------------
# Create animation
# --------------------------------------------------

ani = FuncAnimation(
    fig,
    update,
    frames=n_frames,
    interval=50,
    blit=False
)


# --------------------------------------------------
# Save animation
# --------------------------------------------------

output_file = "frft_1d.gif"

print(f"Saving animation to {output_file}...")

ani.save(
    output_file,
    writer=PillowWriter(fps=20)
)

print("Animation saved successfully!")

plt.show()
