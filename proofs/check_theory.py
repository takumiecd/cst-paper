"""CPU consistency checks for the theory manuscript. Optional torchcst cross-check."""

import argparse
import math

import torch
from check_optimizer import check_optimizer
from torch.nn.functional import gelu


def speed(n):
    return math.pi * math.sqrt((1 - n**-2) / 3)


def _wave(points, n):
    # Direct real sum over positive half-integers, independent of the FFT path.
    t = points[:, :1] / speed(n)
    angle = points[:, 1:]
    w = torch.arange(n // 2) + 0.5
    sign = torch.where(w < n / 4, 1.0, -1.0)
    gain = angle.cos() + sign * angle.sin()
    phase = (2 * math.pi / n) * (t - torch.arange(n))[:, :, None] * w
    return (phase.cos() * gain[:, None, :]).mean(-1)


def metric(p, widths):
    def q(n, theta):
        return 1 - 3 * n**2 / (4 * (n**2 - 1)) * (2 * theta).sin()

    a2 = p[0].square()
    return torch.stack(
        (torch.ones_like(a2), a2 * q(widths[0], p[2]), a2, a2 * q(widths[1], p[4]), a2)
    )


def check(actual, expected, atol=1e-10):
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)


def basis(n, shift=0.0):
    t = torch.arange(n) + shift
    return _wave(torch.stack((t * speed(n), torch.zeros_like(t)), dim=1), n).T


def check_geometry(compare):
    widths = (16, 12)

    def atom(p):
        u = _wave(p[None, 1:3], widths[0])[0]
        v = _wave(p[None, 3:5], widths[1])[0]
        return (p[0] * torch.outer(u, v)).flatten()

    def jacobian(p):
        return torch.autograd.functional.jacobian(atom, p, vectorize=True)

    old = torch.tensor([-0.8, 1.4, 0.6, -2.3, -0.7])
    new = torch.tensor([-1.1, 0.2, -0.9, 0.5, 0.2])
    for a in (0.0, 0.6, -0.8):
        p = old.clone()
        p[0] = a
        j = jacobian(p)
        check(j.T @ j, torch.diag(metric(p, widths)))
    if not compare:
        return
    from torchcst._backends.torch.kernels.split_fourier import _wave as reference
    from torchcst._backends.torch.updates.fourier_moments import _transfer
    from torchcst._backends.torch.updates.fourier_power import diagonal

    points = torch.randn(32, 5)
    check(diagonal(points, *widths), torch.stack([metric(p, widths) for p in points]))
    for n in (8, 12, 16, 32, 64):
        check(reference(points[:, 1:3], n), _wave(points[:, 1:3], n))
    # Stay outside both small-amplitude guards and the clipping region.
    lift = jacobian(new).T @ torch.linalg.pinv(jacobian(old)).T
    check(_transfer(new[None], old[None], widths, 1.0)[0], lift)


def check_approximation():
    d, m = 16, 3
    qo, qi = basis(4 * d, 0.5), basis(d, 0.3)
    j = torch.arange(1, 4 * d * d + 1, dtype=torch.float64)
    b = (d / j).reshape(4 * d, d)
    w = qo @ b @ qi.T
    flat = (qo.T @ w @ qi).flatten()
    keep = flat.abs().topk(m * d).indices
    wh = (qo[:, keep // d] * flat[keep]) @ qi[:, keep % d].T
    error = (w - wh).square().sum() / d
    check(error, b.flatten()[m * d :].square().sum() / d)
    assert error <= 1 / m
    check(torch.linalg.svdvals(basis(d, 0.5)), torch.ones(d))


def check_coordinates(n):
    # Proposition 2. Check all budgets for a grid of shifts. Dropping entire
    # columns gives a lower bound even if the output basis can vary freely.
    w = torch.stack([basis(n, t)[:, 0] for t in (0.0, 0.5)])
    for delta in (0.0, 0.125, 0.25, 0.4, 0.5, 0.75, 0.95):
        energy = (w @ basis(n, delta)).square().sum(0).sort().values
        assert energy.min() > 0
        for a in range(1, n // 2 + 1):
            assert energy[:-a].sum() >= 1 / (2 * math.pi**2 * a)

    # Proposition 3. Recover the half-bin coefficients from spatial samples.
    k = torch.arange(-n // 2, n // 2)
    analysis = torch.exp((2j * math.pi / n) * torch.outer(k + 0.5, torch.arange(n)))
    q = n // 4
    idx = torch.arange(q + 1)
    indices = n // 2 + q - 1 + idx[:, None] - idx[None, :]
    v = _wave(torch.tensor([[0.0, math.pi / 4]]), n)[0]
    target = (analysis @ v.to(analysis.dtype))[indices]
    check(target, math.sqrt(2) * torch.ones_like(target).triu())
    assert torch.linalg.svdvals(target).min() >= 1 / math.sqrt(2)
    t = torch.arange(q) + 0.125
    zero = _wave(torch.stack((t * speed(n), t * 0), 1), n).T
    for r in (1, q // 2, q):
        cols = zero[:, :r]
        approx = cols @ torch.linalg.lstsq(cols, v).solution
        lifted = (analysis @ approx.to(analysis.dtype))[indices]
        assert torch.linalg.matrix_rank(lifted, atol=1e-9) <= r
        assert (target - lifted).abs().square().sum() >= (q + 1 - r) / 2
        assert (v - approx).square().sum() >= (q + 1 - r) / (2 * n * (q + 1))


def check_width(d):
    n = 4 * d
    t = torch.arange(n) / 4 + 1 / 8
    u = _wave(torch.stack((t * speed(d), t * 0), dim=1), d)
    diff = t[:, None] - torch.arange(d)
    check(u, torch.sin(math.pi * diff) / (d * torch.sin(math.pi * diff / d)))
    check(basis(d), torch.eye(d))
    check(u.T @ u, 4 * torch.eye(d))
    x = torch.randn(d)
    check(u.T @ (gelu(u @ x) - gelu(-u @ x)) / 4, x)
    # Direct Gram spectra versus independent counting of ordered frequency sums.
    gram = u @ u.T
    counts = torch.ones(1)
    for p in range(1, 7):
        counts = torch.nn.functional.conv1d(
            counts[None, None], torch.ones(1, 1, d), padding=d - 1
        ).flatten()
        eigen = torch.linalg.eigvalsh(gram.pow(p))
        mass = torch.zeros(n).scatter_add_(0, torch.arange(len(counts)) % n, counts)
        check(eigen, (n * mass / d**p).sort().values)
        if p >= 5:
            assert eigen.min() >= 1 / 96
        else:
            assert eigen.abs().min() < 1e-10
    print(f"D={d:3d}   min eigenvalue of sixth Gram = {eigen.min():.9f}")


def real_ortho(n):
    w = torch.arange(n // 2) + 0.5
    j = torch.arange(n)
    angle = (2 * math.pi / n) * torch.outer(w, j)
    scale = math.sqrt(2.0 / n)
    out = torch.empty((n, n), dtype=torch.float64)
    out[0::2] = scale * angle.cos()
    out[1::2] = scale * angle.sin()
    return out


def check_density_law():
    # Proposition 7: exact zero-free-parameter directional match at zero angles.
    for no, ni, atoms in ((16, 12, 24), (32, 8, 32), (24, 16, 48)):
        p = torch.zeros((atoms, 5), dtype=torch.float64)
        a0 = math.sqrt(no / (3.0 * atoms))
        p[:, 0] = torch.where(torch.arange(atoms) % 2 == 0, a0, -a0)
        p[:, 1] = torch.linspace(0.2, no - 0.3, atoms) * speed(no)
        p[:, 3] = torch.linspace(0.4, ni - 0.5, atoms) * speed(ni)

        def atom_vec(row):
            u = _wave(row[None, 1:3], no)[0]
            v = _wave(row[None, 3:5], ni)[0]
            return (row[0] * torch.outer(u, v)).flatten()

        col_norms = torch.stack(
            [
                torch.autograd.functional.jacobian(atom_vec, p[r], vectorize=True).norm(dim=0)
                for r in range(atoms)
            ]
        )
        rho = atoms / (no * ni)
        mean_a = p[:, 0].abs().mean().item()
        expected = torch.tensor(1.0 / (rho * (1.0 + 4.0 * mean_a)))
        actual = torch.tensor((no * ni) / col_norms.sum().item())
        check(actual, expected)
    # Check width invariance under muP (eta_dense = lr0 / D, A = m*D) and dense limit.
    lr0 = 0.3072
    vals = []
    for d in (512, 1024, 2048, 4096):
        no, ni, atoms = 4 * d, d, 112 * d
        rho = atoms / (no * ni)
        a0 = math.sqrt(no / (3.0 * atoms))
        vals.append((lr0 / d) / (rho * (1.0 + 4.0 * a0)))
    for v in vals[1:]:
        check(torch.tensor(v), torch.tensor(vals[0]))
    print("Role-free layer-local density law (Proposition 7) passed.")


def check_spectral_equivalence():
    for no, ni in ((16, 12), (32, 16), (64, 32)):
        oo, oi = real_ortho(no), real_ortho(ni)
        check(oo.T @ oo, torch.eye(no))
        check(oi.T @ oi, torch.eye(ni))
        points = torch.randn(19, 5)
        uo = _wave(points[:, 1:3], no)
        ui = _wave(points[:, 3:5], ni)
        w = (points[:, :1] * uo).T @ ui
        # Closed-form spectral factors under O_n.
        wo = torch.arange(no // 2) + 0.5
        so = torch.where(wo < no / 4, 1.0, -1.0)
        go = points[:, 2:3].cos() + so * points[:, 2:3].sin()
        po = (2 * math.pi / no) * (points[:, 1:2] / speed(no)) * wo
        spec_o = torch.empty((len(points), no), dtype=torch.float64)
        spec_o[:, 0::2] = math.sqrt(2.0 / no) * go * po.cos()
        spec_o[:, 1::2] = math.sqrt(2.0 / no) * go * po.sin()
        check(uo @ oo.T, spec_o)
        # Orthonormal spectral GEMM identity W X = O_o^T (W_hat (O_i X)).
        x = torch.randn(ni, 7)
        w_hat = oo @ w @ oi.T
        check(w @ x, oo.T @ (w_hat @ (oi @ x)))
        check(w_hat.square().sum(), w.square().sum())
        check((oi @ x).square().sum(), x.square().sum())
    print("Orthonormal spectral equivalence (Proposition 8) passed.")


def check_hermite():
    # Integrate against the standard normal without using the closed-form shift.
    x = torch.linspace(-13, 13, 50001)
    prev, curr = torch.ones_like(x), x
    for k in range(1, 10):
        prev, curr = curr, (x * curr - math.sqrt(k) * prev) / math.sqrt(k + 1)
    density = torch.exp(-0.5 * x.square()) / math.sqrt(2 * math.pi)
    integral = torch.trapezoid(gelu(x) * curr * density, x)
    b10 = (
        math.sqrt(math.factorial(10) / math.pi)
        / 2
        * (1 / (9 * 4**4 * math.factorial(4)) - 1 / (4**5 * math.factorial(5)))
    )
    check(integral, torch.tensor(b10), atol=1e-13)
    print(f"b10 = {b10:.12g}   c = {(b10 / 192) ** 2:.12g}")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(17)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--torchcst",
        action="store_true",
        help="compare against the pinned torchcst checkout",
    )
    args = parser.parse_args()
    check_geometry(args.torchcst)
    check_approximation()
    for size in (8, 12, 16, 32, 64, 128):
        check_coordinates(size)
        check_width(size)
    check_hermite()
    check_density_law()
    check_spectral_equivalence()
    check_optimizer(_wave, metric, check, args.torchcst)
    print("All manuscript checks passed.")
