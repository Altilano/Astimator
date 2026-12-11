
import numpy as np
import torch
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter

from frft import frft, frft_matrix


# --------------------------------------------------
# Parameters
# --------------------------------------------------

N = 96
n_frames = 81

method = "eig"
device = torch.device("cpu")

orders = np.linspace(0, 4, n_frames)

# Coordinate grid, with the origin at the center
n = torch.arange(N, dtype=torch.float64, device=device)
x = (n - N // 2) / np.sqrt(N)

X, Y = torch.meshgrid(x, x, indexing="xy")


# --------------------------------------------------
# Initial Gaussian field
# --------------------------------------------------

# Gaussian beam parameters
w0 = 0.55          # Initial beam width
curvature = 0.8    # Quadratic phase coefficient

# Amplitude envelope
amplitude = torch.exp(
    -(X**2 + Y**2) / (2 * w0**2)
)

# Quadratic phase (curved wavefront)
phase = torch.exp(
    1j * curvature * (X**2 + Y**2)
)

# Complex field
U0 = (amplitude * phase).to(torch.complex128)

# Normalize total power
U0 = U0 / torch.linalg.vector_norm(U0)


# --------------------------------------------------
# Construct 1D FrFT matrix
# --------------------------------------------------

def get_frft_matrix(N, a, method, device):

    if method == "eig":

        F = frft_matrix(
            N,
            float(a),
            device=device
        )

    elif method == "chirp":

        # Construct the matrix column by column
        basis = torch.eye(
            N,
            dtype=torch.complex128,
            device=device
        )

        columns = []

        for j in range(N):

            column = frft(
                basis[:, j],
                float(a),
                method="chirp"
            )

            columns.append(column)

        F = torch.stack(columns, dim=1)

    else:
        raise ValueError(f"Unknown FrFT method: {method}")

    return F.to(
        device=device,
        dtype=torch.complex128
    )


# --------------------------------------------------
# Two-dimensional FrFT
# --------------------------------------------------

def frft2(field, a, method="eig"):

    if field.ndim != 2:
        raise ValueError("Input field must be two-dimensional.")

    Ny, Nx = field.shape

    if Nx != Ny:
        raise ValueError("The field must be square.")

    # Construct the 1D FrFT matrix
    F = get_frft_matrix(
        Nx,
        a,
        method,
        field.device
    )

    # The FrFT matrix uses index zero as its origin.
    # Move the centered spatial origin to index zero.
    field_unshifted = torch.fft.ifftshift(
        field,
        dim=(0, 1)
    )

    # Apply the FrFT independently along x and y
    output_unshifted = F @ field_unshifted @ F.T

    # Restore the origin to the center
    output = torch.fft.fftshift(
        output_unshifted,
        dim=(0, 1)
    )

    return output


# --------------------------------------------------
# Precompute all transforms
# --------------------------------------------------

print("Calculating 2D FrFT...")

results = []

with torch.no_grad():

    for i, a in enumerate(orders):

        U = frft2(
            U0,
            float(a),
            method=method
        )

        U = U.detach().cpu().numpy()

        if not np.isfinite(U).all():
            raise FloatingPointError(
                f"Non-finite values at order a = {a:.3f}"
            )

        results.append(U)

        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{n_frames} frames calculated")

results = np.stack(results, axis=0)

print("Calculations complete.")

# Check the identity transformation at a = 0
identity_error = np.max(np.abs(results[0] - U0.cpu().numpy()))

print(f"Identity transformation error: {identity_error:.3e}")


# --------------------------------------------------
# Calculate visualization ranges
# --------------------------------------------------

real_data = results.real
imag_data = results.imag
intensity_data = np.abs(results)**2

# Fixed color ranges across all frames
real_max = max(np.max(np.abs(real_data)), 1e-12)
imag_max = max(np.max(np.abs(imag_data)), 1e-12)
intensity_max = max(np.max(intensity_data), 1e-12)


# --------------------------------------------------
# Figure
# --------------------------------------------------

x_np = x.cpu().numpy()

extent = [
    x_np.min(),
    x_np.max(),
    x_np.min(),
    x_np.max()
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 5)
)

fig.subplots_adjust(
    left=0.06,
    right=0.96,
    bottom=0.13,
    top=0.78,
    wspace=0.38
)

fig.suptitle(
    "Two-Dimensional Fractional Fourier Transform",
    fontsize=14
)

# FrFT order annotation
order_text = fig.text(
    0.5, 0.88, "",
    ha="center",
    va="center",
    fontsize=12
)


# Initial field: a = 0
initial = results[0]

initial_real = initial.real
initial_imag = initial.imag
initial_intensity = np.abs(initial)**2


# --------------------------------------------------
# Real part
# --------------------------------------------------

im_real = axes[0].imshow(
    initial_real,
    origin="lower",
    extent=extent,
    aspect="equal",
    cmap="RdBu_r",
    vmin=-real_max,
    vmax=real_max,
    interpolation="bilinear"
)

axes[0].set_title("Real part")
axes[0].set_xlabel(r"$x$")
axes[0].set_ylabel(r"$y$")

fig.colorbar(
    im_real,
    ax=axes[0],
    fraction=0.046,
    pad=0.04
)


# --------------------------------------------------
# Imaginary part
# --------------------------------------------------

im_imag = axes[1].imshow(
    initial_imag,
    origin="lower",
    extent=extent,
    aspect="equal",
    cmap="RdBu_r",
    vmin=-imag_max,
    vmax=imag_max,
    interpolation="bilinear"
)

axes[1].set_title("Imaginary part")
axes[1].set_xlabel(r"$x$")
axes[1].set_ylabel(r"$y$")

fig.colorbar(
    im_imag,
    ax=axes[1],
    fraction=0.046,
    pad=0.04
)


# --------------------------------------------------
# Intensity
# --------------------------------------------------

im_intensity = axes[2].imshow(
    initial_intensity,
    origin="lower",
    extent=extent,
    aspect="equal",
    cmap="inferno",
    vmin=0,
    vmax=intensity_max,
    interpolation="bilinear"
)

axes[2].set_title(r"Intensity $|U(x,y)|^2$")
axes[2].set_xlabel(r"$x$")
axes[2].set_ylabel(r"$y$")

fig.colorbar(
    im_intensity,
    ax=axes[2],
    fraction=0.046,
    pad=0.04
)


# --------------------------------------------------
# Animation update
# --------------------------------------------------

def update(frame):

    a = orders[frame]
    U = results[frame]

    real = U.real
    imag = U.imag
    intensity = np.abs(U)**2

    im_real.set_data(real)
    im_imag.set_data(imag)
    im_intensity.set_data(intensity)

    order_text.set_text(
        rf"FrFT order: $a = {a:.2f}$"
    )

    return [
        im_real,
        im_imag,
        im_intensity,
        order_text
    ]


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

output_file = "frft_2d.gif"

print(f"Saving animation to {output_file}...")

ani.save(
    output_file,
    writer=PillowWriter(fps=20),
    dpi=100
)

print("Animation saved successfully!")

plt.show()
