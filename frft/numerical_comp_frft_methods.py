
import torch
import matplotlib.pyplot as plt

from . import frft


def relative_error(x, y):
    return torch.linalg.vector_norm(x-y) / torch.linalg.vector_norm(x)


N = 128

n = torch.arange(N, dtype=torch.float64)
x = torch.exp(-((n - N//2)/12)**2).to(torch.complex128)

orders = torch.linspace(0, 4, 101)

errors = []
energy_errors = []
additivity_errors = []

for a in orders:
    a = a.item()

    eig = frft(x, a, method="eig")
    chirp = frft(x, a, method="chirp")

    errors.append(relative_error(eig, chirp).item())

    energy_errors.append(
        abs(torch.linalg.vector_norm(chirp).item()
            / torch.linalg.vector_norm(x).item() - 1)
    )

    b = 0.37

    lhs = frft(
        frft(x, a, method="chirp"),
        b,
        method="chirp"
    )

    rhs = frft(x, a+b, method="chirp")

    additivity_errors.append(relative_error(lhs, rhs).item())


fig, ax = plt.subplots(3, 1, figsize=(9, 10))

ax[0].plot(orders, errors)
ax[0].set_ylabel("Relative error")
ax[0].set_title("Chirp vs eig")
ax[0].grid()

ax[1].plot(orders, energy_errors)
ax[1].set_ylabel("Relative energy error")
ax[1].set_title("Chirp norm conservation")
ax[1].grid()

ax[2].plot(orders, additivity_errors)
ax[2].set_ylabel("Relative error")
ax[2].set_xlabel("Fractional order a")
ax[2].set_title("Chirp additivity error")
ax[2].grid()

plt.tight_layout()
plt.show()
