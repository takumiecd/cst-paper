"""Independent checks for CSTAdam. Use double precision, as in check_theory.py."""

import math

import torch


def check_optimizer(wave, metric, check, compare):
    widths = (8, 12)

    def jacobian(p):
        def atom(x):
            u = wave(x[None, 1:3], widths[0])[0]
            v = wave(x[None, 3:5], widths[1])[0]
            return (x[0] * torch.outer(u, v)).flatten()

        return torch.autograd.functional.jacobian(atom, p, vectorize=True)

    points = torch.randn(3, 5)
    points[:, 0] = torch.tensor([-0.8, 0.3, 0.9])
    j = torch.cat([jacobian(p) for p in points], 1)
    gram = j.T @ j
    pdiag = torch.cat([metric(p, widths) for p in points])
    check(gram.diag(), pdiag)
    b = torch.randn_like(pdiag)
    r = b.abs() + 0.1
    eta, lam = 0.01, 2.0
    k = eta * lam
    h = r + k * pdiag
    dp = -eta * b / h
    dg = torch.linalg.solve(r.diag() + k * gram, -eta * b)
    e = k * (gram - pdiag.diag()) / (h.sqrt().outer(h.sqrt()))
    check(h.sqrt() * (dp - dg), e @ (h.sqrt() * dg))
    check(b + dp * r / eta + lam * dp * pdiag, torch.zeros_like(dp))
    check(-3 * eta * b / (r + (3 * eta) * (lam / 3) * pdiag), 3 * dp)
    # Compare ideal lifts at regular points and both types of rank loss.
    for a, ap in [(0.8, -0.4), (0.0, 0.5), (0.9, 0.0), (0.0, 0.0)]:
        old, new = points[0].clone(), points[1].clone()
        old[0], new[0] = a, ap
        jm, jp = jacobian(old), jacobian(new)
        covector = torch.randn(5)
        lift = torch.linalg.pinv(jm).T @ covector
        transported = jp.T @ lift
        loss = lift - jp @ (torch.linalg.pinv(jp) @ lift)
        dual_old = covector @ torch.linalg.pinv(jm.T @ jm) @ covector
        dual_new = transported @ torch.linalg.pinv(jp.T @ jp) @ transported
        check(dual_old - dual_new, loss.square().sum())

    # The inverse of the retention equation is exact, including near eps.
    amplitude = torch.tensor([1e-4, 0.15, 0.4])
    u = torch.tensor([1e-9, 0.01, 0.2])
    eps = 1e-8
    base = amplitude * u + eps
    retained = base / (base + k * amplitude**2)
    check((retained.reciprocal() - 1) * base / amplitude**2, k * torch.ones_like(u))

    # Check the block derivative and grouped-response decomposition.
    x = torch.randn(4)
    up, down = torch.randn(8, 4), torch.randn(4, 8)

    def block(upper, lower):
        return lower @ torch.nn.functional.gelu(upper @ x)

    du, dv = torch.randn(3, 8, 4), torch.randn(3, 4, 8)

    def direction(u, v):
        return torch.autograd.functional.jvp(block, (up, down), (u, v))[1]

    groups = torch.stack([direction(a, b) for a, b in zip(du, dv)]) / math.sqrt(
        x.numel()
    )
    total = direction(du.sum(0), dv.sum(0)) / math.sqrt(x.numel())
    check(total, groups.sum(0))
    mat = groups @ groups.T
    m = len(groups)
    s, c = mat.diag().mean(), (mat.sum() - mat.trace()) / (m * (m - 1))
    check(total.square().sum(), m * s + m * (m - 1) * c)
    counts = torch.tensor([4.0, 16.0])
    h2 = torch.tensor([5.0, 32.0])
    c_fit = (h2 / counts).diff()[0] / counts.diff()[0]
    check(c_fit, torch.tensor(1 / 16))
    b_fit = h2[0] / counts[0] - c_fit * counts[0]
    check(b_fit, torch.tensor(1.0))
    check(8 * b_fit + 64 * c_fit, torch.tensor(12.0))

    if compare:
        check_reference(points, widths, jacobian, check)
    print("Local step, ideal transport, retention and calibration checks passed.")


def check_reference(points, widths, jacobian, check):
    from torchcst import CSTAdam, CSTLinear, chart_presets, kernels
    from torchcst._backends.torch.updates.fourier_moments import _transfer

    rho = math.sqrt(widths[0] / (3 * len(points)))

    def guarded(old, new):
        # Pull the amplitude out of the geometric columns before division.
        x, y = old.clone(), new.clone()
        x[0], y[0] = 1.0, 1.0
        t = jacobian(y).T @ torch.linalg.pinv(jacobian(x)).T
        a, ap = old[0].item(), new[0].item()
        t[1:, 0] *= ap
        t[0, 1:] *= 1 / a if abs(a) > 1e-2 * rho else 0.0
        t[1:, 1:] *= min(2.0, max(-2.0, ap / a)) if abs(a) > 1e-4 * rho else 0.0
        return t

    for ratio in (0.0, 1e-4, 5e-4, 1e-2, 2e-2, -0.1, 0.5):
        x, y = points[0].clone(), points[1].clone()
        x[0] = ratio * rho
        check(_transfer(y[None], x[None], widths, rho)[0], guarded(x, y))
    # Synthetic gradients exercise the public optimizer, without training.
    for penalty in (0.0, 2.5):
        for transport in (False, True):
            model = CSTLinear(
                *(chart_presets.regular_grid(n) for n in widths),
                atoms=len(points),
                kernel=kernels.split_fourier(),
                dtype=torch.double,
            )
            p = model.atoms.p
            with torch.no_grad():
                p.copy_(points)
            lr, eps, b1, b2 = 0.003, 1e-5, 0.7, 0.9
            opt = CSTAdam(
                model.parameters(),
                model=model,
                lr=lr,
                eps=eps,
                betas=(b1, b2),
                movement_penalty=penalty,
                transport_first=transport,
                transport_second=False,
            )
            q = points.clone()
            m, v = torch.zeros_like(q), torch.zeros_like(q)
            for t in range(1, 6):
                g = (
                    (torch.arange(1.0, 16.0).reshape_as(q) * t).cos()
                    if t != 4
                    else torch.zeros_like(q)
                )
                p.grad = g.clone()
                diag = torch.stack([jacobian(row).square().sum(0) for row in q])
                m = b1 * m + (1 - b1) * g
                old_v = v
                v = b2 * v + (1 - b2) * g.square()
                corrected = (
                    old_v / (1 - b2 ** (t - 1))
                    if penalty and t > 1
                    else v / (1 - b2**t)
                )
                step = (
                    -lr
                    * (m / (1 - b1**t))
                    / (corrected.sqrt() + eps + lr * penalty * diag)
                )
                if transport:
                    m = torch.stack(
                        [guarded(a, a + d) @ b for a, d, b in zip(q, step, m)]
                    )
                q = q + step
                opt.step()
                check(p.detach(), q)
                check(opt.state[p]["exp_avg"], m)
                check(opt.state[p]["exp_avg_sq"], v)
    print("Guard thresholds and 20 public CSTAdam state transitions matched.")
