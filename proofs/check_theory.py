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


def check_v04_unified_theory(compare):
    """Verify v0.4 unified theory: Lemma 1, Prop 5-6, Lemma 2 + Thm 3-6."""
    no, ni = 16, 12

    def q_val(n, theta):
        return 1.0 - (3.0 * n * n) / (4.0 * (n * n - 1.0)) * torch.sin(2.0 * theta)

    def frame(xi):
        zo, to, zi, ti = xi[0], xi[1], xi[2], xi[3]
        uo_fn = lambda z, th: _wave(torch.stack((z, th))[None], no)[0]
        ui_fn = lambda z, th: _wave(torch.stack((z, th))[None], ni)[0]
        uo, ui = uo_fn(zo, to), ui_fn(zi, ti)
        duo_dz, duo_dt = torch.autograd.functional.jacobian(uo_fn, (zo, to))
        dui_dz, dui_dt = torch.autograd.functional.jacobian(ui_fn, (zi, ti))
        sq_qo, sq_qi = q_val(no, to).sqrt(), q_val(ni, ti).sqrt()
        u_mat = torch.stack(
            (
                torch.outer(uo, ui).flatten(),
                torch.outer(duo_dz / sq_qo, ui).flatten(),
                torch.outer(duo_dt, ui).flatten(),
                torch.outer(uo, dui_dz / sq_qi).flatten(),
                torch.outer(uo, dui_dt).flatten(),
            ),
            dim=1,
        )
        qs = torch.stack(
            (torch.tensor(1.0), sq_qo, torch.tensor(1.0), sq_qi, torch.tensor(1.0))
        )
        return u_mat, qs

    # Lemma 1: q_n bounds and global C^inf orthonormal frame including a=0
    thetas = torch.linspace(-math.pi, math.pi, 2048)
    assert q_val(4, thetas).min().item() >= 1.0 / 5.0 - 1e-14
    assert q_val(4, thetas).max().item() <= 9.0 / 5.0 + 1e-14
    for n in (8, 12, 16, 64, 512):
        qv = q_val(n, thetas)
        assert qv.min().item() >= 5.0 / 21.0 - 1e-14
        assert qv.max().item() <= 37.0 / 21.0 + 1e-14

    xi = torch.tensor([1.7, 0.63, -2.1, -0.49])
    u_mat, qs = frame(xi)
    check(u_mat.T @ u_mat, torch.eye(5), atol=1e-12)
    for col in range(5):
        sv = torch.linalg.svdvals(u_mat[:, col].reshape(no, ni))
        check(sv[0], torch.tensor(1.0), atol=1e-12)
        assert sv[1].item() < 1e-12
    for a_val in (0.0, 0.37, -1.25):
        p = torch.cat((torch.tensor([a_val]), xi))
        atom_fn = lambda pv: (
            pv[0] * torch.outer(_wave(pv[None, 1:3], no)[0], _wave(pv[None, 3:5], ni)[0])
        ).flatten()
        j_mat = torch.autograd.functional.jacobian(atom_fn, p)
        s_mat = torch.diag(torch.tensor([1.0, a_val, a_val, a_val, a_val]) * qs)
        check(j_mat, u_mat @ s_mat, atol=1e-12)

    # Proposition 5: VarPro == Gr(1, N) tangent projection & ||w|| = 0.5 sin(2 phi) <= 0.5
    b = torch.tensor(-0.31)
    v = torch.tensor([0.14, -0.09, 0.22, -0.05])
    y = b * u_mat[:, 0] + u_mat[:, 1:] @ v

    def varpro_energy(zeta):
        m_vec = torch.outer(_wave(zeta[None, :2], no)[0], _wave(zeta[None, 2:], ni)[0]).flatten()
        c_star = torch.dot(y, m_vec)
        return 0.5 * (y - c_star * m_vec).square().sum() / y.square().sum()

    u_hat = y / y.norm()
    m0 = u_mat[:, 0]
    e_gr = 0.25 * (torch.outer(u_hat, u_hat) - torch.outer(m0, m0)).square().sum()
    check(varpro_energy(xi), e_gr, atol=1e-13)
    grad_frame = torch.autograd.functional.jacobian(varpro_energy, xi) / qs[1:]
    w_exact = (b / (b.square() + v.square().sum())) * v
    check(-grad_frame, w_exact, atol=1e-12)
    phi = torch.atan2(v.norm(), b.abs())
    check(w_exact.norm(), 0.5 * torch.sin(2.0 * phi), atol=1e-13)

    # Proposition 6(i): Guard-free contractive transport ||U_+^T U_-||_op <= 1
    for _ in range(20):
        um, _ = frame(torch.randn(4) * 2.5)
        up, _ = frame(torch.randn(4) * 2.5)
        assert torch.linalg.svdvals(up.T @ um)[0].item() <= 1.0 + 1e-12

    # Theorem 4: Anisotropy Jensen bonus > 1 for non-isotropic diagonal covariance
    n_a = 32
    sig = torch.ones(n_a)
    sig[:4] = 8.0
    z_grid = torch.arange(n_a, dtype=torch.float64) * speed(n_a) + 0.5 * speed(n_a)
    u_deloc = _wave(torch.stack((z_grid, torch.full_like(z_grid, 0.3)), dim=1), n_a)
    lhs = (u_deloc.square() * sig.square()[None, :]).sum(dim=1).sqrt()
    rhs = (u_deloc.square() * sig[None, :]).sum(dim=1)
    assert (lhs > rhs + 1e-6).all()

    # Theorem 5: Full-rank D-atom orthogonal realization + balanced-grid frame bound
    for d_w in (16, 32):
        q_d = basis(d_w, 0.0)
        check(torch.linalg.svdvals(q_d @ q_d.T), torch.ones(d_w), atol=1e-12)
    a_grid = 32
    u_cat = torch.cat(
        [
            frame(
                torch.tensor([(r % no) * speed(no), 0.0, ((r * 7) % ni) * speed(ni), 0.0])
            )[0]
            for r in range(a_grid)
        ],
        dim=1,
    )
    assert torch.linalg.svdvals(u_cat)[0].square().item() < 7.0 * math.ceil(a_grid / no)

    # Proposition 6(iii) + live torchcst cross-check (if --torchcst)
    if compare:
        import copy
        from torchcst import CSTAdamW, CSTLinear, chart_presets, kernels
        from torchcst._backends.torch.updates.fourier_moments import _frame_transfer

        old_p = torch.randn(4, 5) * 2.0
        new_p = torch.randn(4, 5) * 2.0
        old_p[0, 0] = 0.0
        q_closed = _frame_transfer(new_p, old_p, (no, ni))
        for r in range(4):
            um, _ = frame(old_p[r, 1:])
            up, _ = frame(new_p[r, 1:])
            check(q_closed[r], up.T @ um, atol=1e-12)

        s = 0.125
        ext = CSTLinear(
            chart_presets.regular_grid(no),
            chart_presets.regular_grid(ni),
            atoms=6,
            kernel=kernels.split_fourier(),
            dtype=torch.float64,
        )
        fold = copy.deepcopy(ext)
        with torch.no_grad():
            fold.atoms.p[:, 0].mul_(s)
        opt_ext = CSTAdamW(
            ext.parameters(),
            model=ext,
            lr=0.01,
            betas=(0.9, 0.95),
            eps=1e-6,
            amplitude_weight_decay=0.04,
            orthonormal_frame=True,
        )
        opt_fold = CSTAdamW(
            fold.parameters(),
            model=fold,
            lr=s * 0.01,
            betas=(0.9, 0.95),
            eps=1e-6 / s,
            amplitude_weight_decay=0.04 / s,
            orthonormal_frame=True,
        )
        for _ in range(10):
            x = torch.randn(4, ni)
            tgt = torch.randn(4, no)
            opt_ext.zero_grad()
            opt_fold.zero_grad()
            ye, yf = s * ext(x), fold(x)
            check(ye, yf, atol=1e-12)
            (0.5 * (ye - tgt).square().mean()).backward()
            (0.5 * (yf - tgt).square().mean()).backward()
            opt_ext.step()
            opt_fold.step()
    print("v0.4 unified theory (Lemma 1, Prop 5-6, Thm 3-6) checks passed.")


def check_v05_bdglr_theory(compare):
    """FP64 verification of Theorem 7 (Coupled Full-JTJ spectrum) and Prop. 9 (Weighted ALS)."""
    G, p, q, k = 4, 4, 6, 3
    m, n = G * p, G * q
    eps = 1e-3

    # Build orthonormal U in St(m, k) and full-rank B in R^{n x k}.
    U, _ = torch.linalg.qr(torch.randn(m, k), mode="reduced")
    B = torch.randn(n, k)
    D = torch.randn(G, p, q)

    def horiz(Z):
        return Z - U @ (U.T @ Z)

    # Theorem 7(i): exact horizontal (U, B) decoupling <dU B^T, U dB^T>_F == 0.
    dU = horiz(torch.randn(m, k))
    dB = torch.randn(n, k)
    cross_ub = ((dU @ B.T) * (U @ dB.T)).sum()
    check(cross_ub, torch.tensor(0.0), atol=1e-13)

    # Build explicit orthonormal basis for the horizontal tangent space H_U.
    # D basis: G*p*q; U horizontal basis: (m-k)*k using Q_perp; B basis: n*k.
    Q_full, _ = torch.linalg.qr(
        torch.cat([U, torch.randn(m, m - k)], dim=1), mode="complete"
    )
    U_perp = Q_full[:, k:]  # (m, m - k), U^T U_perp = 0
    check(U.T @ U_perp, torch.zeros(k, m - k), atol=1e-13)

    # Preconditioner P = blkdiag((1+eps)^{-1/2} I_D, (B^T B + eps I)^{-1/2}, (1+eps)^{-1/2} I_B).
    evals_b, evecs_b = torch.linalg.eigh(B.T @ B)
    P_U = (evecs_b * (evals_b + eps).rsqrt().unsqueeze(0)) @ evecs_b.T
    inv_sqrt_1 = 1.0 / math.sqrt(1.0 + eps)

    # Construct explicit ambient Jacobian columns after applying P:
    # J_P = [J_D P_D, J_U P_U, J_B P_B] in R^{(m*n) x d_tot}
    cols_D = []
    for g in range(G):
        for i in range(p):
            for j in range(q):
                E = torch.zeros(m, n)
                E[g * p + i, g * q + j] = inv_sqrt_1
                cols_D.append(E.reshape(-1))
    JP_D = torch.stack(cols_D, dim=1)

    cols_U = []
    B_tilde = B @ P_U  # (n, k)
    for a in range(m - k):
        for r in range(k):
            E = torch.outer(U_perp[:, a], B_tilde[:, r])
            cols_U.append(E.reshape(-1))
    JP_U = torch.stack(cols_U, dim=1)

    cols_B = []
    for j in range(n):
        for r in range(k):
            E = torch.zeros(m, n)
            E[:, j] = U[:, r] * inv_sqrt_1
            cols_B.append(E.reshape(-1))
    JP_B = torch.stack(cols_B, dim=1)

    # Add damping term eps * P^2 to form exact B_op = P (J^T J + eps I) P on H_U.
    dD, dU_dim, dB_dim = JP_D.shape[1], JP_U.shape[1], JP_B.shape[1]
    JP_UB = torch.cat([JP_U, JP_B], dim=1)

    B_DD = JP_D.T @ JP_D + eps * (inv_sqrt_1**2) * torch.eye(dD)
    B_UU = JP_U.T @ JP_U + eps * torch.kron(torch.eye(m - k), P_U @ P_U)
    B_BB = JP_B.T @ JP_B + eps * (inv_sqrt_1**2) * torch.eye(dB_dim)
    B_UB_cross = JP_U.T @ JP_B
    C = JP_D.T @ JP_UB

    # Theorem 7(ii): exact identity diagonal blocks and zero (U, B) off-diagonal block.
    check(B_DD, torch.eye(dD), atol=1e-12)
    check(B_UU, torch.eye(dU_dim), atol=1e-12)
    check(B_BB, torch.eye(dB_dim), atol=1e-12)
    check(B_UB_cross, torch.zeros(dU_dim, dB_dim), atol=1e-12)

    B_op = torch.block_diag(B_DD, torch.eye(dU_dim + dB_dim))
    B_op[:dD, dD:] = C
    B_op[dD:, :dD] = C.T

    # Theorem 7(ii)-(iii): exact spectrum {1} U {1 +- sigma_i(C)}, ||C||_op <= (1+eps)^{-1/2} < 1.
    evals_B = torch.linalg.eigvalsh(B_op)
    svals_C = torch.linalg.svdvals(C)
    c_norm = float(svals_C[0].item())
    assert c_norm <= inv_sqrt_1 + 1e-12
    assert c_norm < 1.0
    check(evals_B[0], torch.tensor(1.0 - c_norm), atol=1e-12)
    check(evals_B[-1], torch.tensor(1.0 + c_norm), atol=1e-12)
    cond_exact = float((evals_B[-1] / evals_B[0]).item())
    check(torch.tensor(cond_exact), torch.tensor((1.0 + c_norm) / (1.0 - c_norm)), atol=1e-11)

    # Proposition 9: monotonic Weighted ALS in both wide and tall orientations.
    for wide in (True, False):
        W_t = torch.randn(m, n)
        dim_h = n if wide else m
        A_h = torch.randn(dim_h, dim_h)
        H = A_h @ A_h.T / dim_h + 0.05 * torch.eye(dim_h)
        eh, vh = torch.linalg.eigh(H)
        sqrt_H = (vh * eh.sqrt().unsqueeze(0)) @ vh.T
        inv_sqrt_H = (vh * eh.rsqrt().unsqueeze(0)) @ vh.T
        blk = q if wide else p
        H_gg_inv = [
            torch.linalg.inv(H[g * blk : (g + 1) * blk, g * blk : (g + 1) * blk])
            for g in range(G)
        ]

        def w_loss(D_cur, U_cur, B_cur):
            Wh = U_cur @ B_cur.T
            Wh.view(G, p, G, q).diagonal(dim1=0, dim2=2).add_(D_cur.permute(1, 2, 0))
            diff = W_t - Wh
            weighted = diff @ sqrt_H if wide else sqrt_H @ diff
            return float(weighted.pow(2).sum().item())

        D_c = torch.zeros(G, p, q)
        U_c = torch.zeros(m, k)
        B_c = torch.zeros(n, k)
        prev = w_loss(D_c, U_c, B_c)
        for _ in range(8):
            R = W_t.clone()
            R.view(G, p, G, q).diagonal(dim1=0, dim2=2).sub_(D_c.permute(1, 2, 0))
            if wide:
                Uk, Sk, Vhk = torch.linalg.svd(R @ sqrt_H, full_matrices=False)
                U_c = Uk[:, :k].contiguous()
                B_c = (inv_sqrt_H @ (Vhk[:k, :].T * Sk[:k].unsqueeze(0))).contiguous()
            else:
                Uk, Sk, Vhk = torch.linalg.svd(sqrt_H @ R, full_matrices=False)
                Qu, Ru = torch.linalg.qr(inv_sqrt_H @ Uk[:, :k], mode="reduced")
                U_c = Qu.contiguous()
                B_c = ((Vhk[:k, :].T * Sk[:k].unsqueeze(0)) @ Ru.T).contiguous()
            check(U_c.T @ U_c, torch.eye(k), atol=1e-13)
            cur = w_loss(D_c, U_c, B_c)
            assert cur <= prev + 1e-10
            prev = cur

            E = W_t - U_c @ B_c.T
            if wide:
                M = E @ H
                for g in range(G):
                    D_c[g] = M[g * p : (g + 1) * p, g * q : (g + 1) * q] @ H_gg_inv[g]
            else:
                M = H @ E
                for g in range(G):
                    D_c[g] = H_gg_inv[g] @ M[g * p : (g + 1) * p, g * q : (g + 1) * q]
            cur = w_loss(D_c, U_c, B_c)
            assert cur <= prev + 1e-10
            prev = cur

    if compare:
        from torchcst import CoupledBDGLRGramOp, fit_bdglr_weighted_als

        op = CoupledBDGLRGramOp(D, U, B, G, p, q, k, eps)
        v_raw = torch.randn(D.numel() + U.numel() + B.numel())
        v = op.project_tangent(v_raw)
        w1 = torch.randn_like(v)
        w1 = op.project_tangent(w1)
        check(torch.dot(v, op.gram(w1)), torch.dot(op.gram(v), w1), atol=1e-12)
        pm_id = torch.arange(m, dtype=torch.long)
        pn_id = torch.arange(n, dtype=torch.long)
        W_test = torch.randn(m, n)
        A_n = torch.randn(n, n)
        H_n = A_n @ A_n.T / n + 0.05 * torch.eye(n)
        _, U_f, _, w_err, _ = fit_bdglr_weighted_als(
            W_test, H_n, G=G, p=p, q=q, k=k, transposed=False, pm=pm_id, pn=pn_id
        )
        check(U_f.T @ U_f, torch.eye(k), atol=1e-13)
        assert w_err < 1.0
    print("v0.5 BD-GLR theory (Thm 7 exact Gram spectrum, Prop 9 monotonic Weighted ALS) checks passed.")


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
    check_v04_unified_theory(args.torchcst)
    check_v05_bdglr_theory(args.torchcst)
    check_optimizer(_wave, metric, check, args.torchcst)
    print("All manuscript checks passed.")
