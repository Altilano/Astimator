
import math

import pytest
import torch

from frft.frft import frft


# Numerical precision
RTOL = 1e-9
ATOL = 1e-10


def centered_fft(x, dim=-1):
    """Reference centered, orthonormal DFT."""
    x = torch.fft.ifftshift(x, dim=dim)
    x = torch.fft.fft(x, dim=dim, norm="ortho")
    return torch.fft.fftshift(x, dim=dim)


def parity(x, dim=-1):
    """Reflection around the center of the array."""
    N = x.shape[dim]
    idx = (-torch.arange(N)) % N
    x = torch.fft.ifftshift(x, dim=dim)
    x = x.index_select(dim, idx)
    return torch.fft.fftshift(x, dim=dim)


def random_complex(N, seed=42):
    """Generate a reproducible complex-valued test signal."""
    gen = torch.Generator().manual_seed(seed)

    real = torch.randn(N, generator=gen, dtype=torch.float64)
    imag = torch.randn(N, generator=gen, dtype=torch.float64)

    return torch.complex(real, imag)


# --------------------------------------------------
# Exact integer-order tests
# --------------------------------------------------

@pytest.mark.parametrize("N", [8, 9, 16, 17, 32])
@pytest.mark.parametrize("method", ["eig", "chirp"])
def test_identity(N, method):
    x = random_complex(N)

    y = frft(x, 0, method=method)

    torch.testing.assert_close(y, x, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("N", [8, 9, 16, 17, 32])
@pytest.mark.parametrize("method", ["eig", "chirp"])
def test_fourier_transform(N, method):
    x = random_complex(N)

    y = frft(x, 1, method=method)
    expected = centered_fft(x)

    torch.testing.assert_close(
        y, expected, rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("N", [8, 9, 16, 17, 32])
@pytest.mark.parametrize("method", ["eig", "chirp"])
def test_inverse_transform(N, method):
    x = random_complex(N)

    y = frft(x, 1, method=method)
    z = frft(y, -1, method=method)

    torch.testing.assert_close(
        z, x, rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("N", [8, 9, 16, 17, 32])
@pytest.mark.parametrize("method", ["eig", "chirp"])
def test_parity(N, method):
    x = random_complex(N)

    y = frft(x, 2, method=method)
    expected = parity(x)

    torch.testing.assert_close(
        y, expected, rtol=RTOL, atol=ATOL
    )


# --------------------------------------------------
# Eig method: exact fractional properties
# --------------------------------------------------

@pytest.mark.parametrize("N", [8, 9, 16, 17, 32])
def test_unitarity_eig(N):
    x = random_complex(N)

    for a in [0.25, 0.5, 0.75, 1.25, 1.5, 2.5]:
        y = frft(x, a, method="eig")

        torch.testing.assert_close(
            torch.linalg.vector_norm(y),
            torch.linalg.vector_norm(x),
            rtol=RTOL,
            atol=ATOL,
        )


@pytest.mark.parametrize("N", [8, 9, 16, 17, 32])
def test_additivity_eig(N):
    x = random_complex(N)

    a, b = 0.37, 0.82

    y1 = frft(frft(x, a, method="eig"), b, method="eig")
    y2 = frft(x, a + b, method="eig")

    torch.testing.assert_close(
        y1, y2, rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("N", [8, 9, 16, 17, 32])
def test_periodicity_eig(N):
    x = random_complex(N)

    for a in [0.2, 0.7, 1.3, 2.4]:
        y1 = frft(x, a, method="eig")
        y2 = frft(x, a + 4, method="eig")

        torch.testing.assert_close(
            y1, y2, rtol=RTOL, atol=ATOL
        )


# --------------------------------------------------
# Linearity
# --------------------------------------------------

@pytest.mark.parametrize("method", ["eig", "chirp"])
def test_linearity(method):
    x = random_complex(32, seed=1)
    y = random_complex(32, seed=2)

    c = 2.3 + 0.7j
    d = -0.4 + 1.2j

    a = 0.7

    lhs = frft(c*x + d*y, a, method=method)
    rhs = c*frft(x, a, method=method) + d*frft(y, a, method=method)

    torch.testing.assert_close(
        lhs, rhs, rtol=1e-8, atol=1e-9
    )


# --------------------------------------------------
# Differentiability of the eig method
# --------------------------------------------------

def test_gradient_order_eig():
    x = random_complex(16).requires_grad_(True)

    a = torch.tensor(
        0.7, dtype=torch.float64, requires_grad=True
    )

    y = frft(x, a, method="eig")

    loss = torch.sum(torch.abs(y)**2)
    loss.backward()

    assert a.grad is not None
    assert x.grad is not None
    assert torch.isfinite(a.grad)
    assert torch.isfinite(x.grad).all()



@pytest.mark.parametrize("method", ["eig", "chirp"])
def test_uncentered_fourier(method):
    N = 32
    x = random_complex(N)

    y = frft(x, 1, centered=False, method=method)

    expected = torch.fft.fft(x, norm="ortho")

    torch.testing.assert_close(
        y, expected, rtol=RTOL, atol=ATOL
    )
