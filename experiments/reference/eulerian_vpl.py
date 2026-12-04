"""Eulerian (grid-based) reference solver for the 1D-3V Vlasov-Poisson-Landau system.

    f_t + v1 f_x + E f_{v1} = nu Q(f, f),   dE/dx = rho - 1,  x in [0, L) periodic,

with the Coulomb Landau operator (gamma = -3), written as in the particle code:

    Q(f, f) = div_v [ (A * f) grad_v f - f ((div A) * f) ],
    A(z) = |z|^{-1} (I - z z^T / |z|^2) = Hess |z|,   div A(z) = -2 z / |z|^3 = 2 grad (1/|z|).

Hence A * f = Hess g and (div A) * f = 2 grad h with the Rosenbluth-type potentials
g = |.| * f and h = |.|^{-1} * f, which are computed by zero-padded FFT convolutions
with cell-averaged kernels (product midpoint rule, second order in dv).
All v-derivatives use fourth-order central differences.

Time stepping: Strang splitting
    x-advection (dt/2) -> v1-advection (dt/2) -> collisions (dt, RK4) -> v1-advection (dt/2) -> x-advection (dt/2),
where both advections are solved exactly in time with Fourier interpolation (periodic in x,
and in v1 on [-V1, V1], where f is negligible at the boundary).

This solver is independent of the particle code; it is used only to provide a resolved reference
for the transient dynamics.
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.fft as sfft

WORKERS = -1


# ----------------------------------------------------------------------------- grids & kernels
def velocity_grid(V, dv):
    """Cell centres of a uniform grid on [-V, V]^3 (V may be a 3-tuple)."""
    V = np.broadcast_to(np.asarray(V, dtype=float), (3,))
    N = [int(round(2 * Vi / dv)) for Vi in V]
    return [(-N[i] / 2 + 0.5 + np.arange(N[i])) * dv for i in range(3)], N


def cell_averaged_kernel(fun, N, dv, q_far=4, q_near=48):
    """Cell averages of fun(|z|) on the offsets m*dv, m in [-(N+1), N+1], in circular layout of size P=2N+4.

    Product-midpoint quadrature: (K * f)(v_i) ~ sum_k f_k * dv^3 * avg_{cell(i-k)} K.
    Cells touching the origin are integrated with a fine midpoint rule (integrable singularity).
    """
    P = [2 * n + 4 for n in N]
    m = [np.arange(-(n + 1), n + 2) for n in N]
    # Gauss-Legendre in each direction for the far field
    xg, wg = np.polynomial.legendre.leggauss(q_far)
    xg, wg = 0.5 * xg * dv, 0.5 * wg  # nodes in [-dv/2, dv/2], weights sum to 1
    K = np.zeros([len(mi) for mi in m])
    Z1, Z2, Z3 = np.meshgrid(m[0] * dv, m[1] * dv, m[2] * dv, indexing="ij")
    for a, wa in zip(xg, wg):
        for b, wb in zip(xg, wg):
            for c, wc in zip(xg, wg):
                r = np.sqrt((Z1 + a) ** 2 + (Z2 + b) ** 2 + (Z3 + c) ** 2)
                with np.errstate(divide="ignore"):
                    K += wa * wb * wc * fun(r)
    # near field: offsets with max |m_i| <= 1, fine midpoint rule (no node hits the origin)
    s = (np.arange(q_near) + 0.5) / q_near - 0.5
    S1, S2, S3 = np.meshgrid(s * dv, s * dv, s * dv, indexing="ij")
    c0 = [n + 1 for n in N]  # index of m = 0
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                r = np.sqrt((S1 + i * dv) ** 2 + (S2 + j * dv) ** 2 + (S3 + k * dv) ** 2)
                K[c0[0] + i, c0[1] + j, c0[2] + k] = fun(r).mean()
    # circular layout
    Kc = np.zeros(P)
    idx = [np.mod(mi, Pi) for mi, Pi in zip(m, P)]
    Kc[np.ix_(*idx)] = K
    return sfft.rfftn(Kc, workers=WORKERS), P


# ----------------------------------------------------------------------------- finite differences
def d1(u, axis, dv):
    """4th-order central first derivative; u has 2 ghost layers along `axis` (output loses them)."""
    n = u.shape[axis] - 4
    sl = lambda a: [slice(None)] * axis + [slice(a, a + n)]
    return (-u[tuple(sl(4))] + 8 * u[tuple(sl(3))] - 8 * u[tuple(sl(1))] + u[tuple(sl(0))]) / (12 * dv)


def d2(u, axis, dv):
    n = u.shape[axis] - 4
    sl = lambda a: [slice(None)] * axis + [slice(a, a + n)]
    return (-u[tuple(sl(4))] + 16 * u[tuple(sl(3))] - 30 * u[tuple(sl(2))] + 16 * u[tuple(sl(1))]
            - u[tuple(sl(0))]) / (12 * dv ** 2)


def interior(u, axes):
    sl = [slice(None)] * u.ndim
    for a in axes:
        sl[a] = slice(2, -2)
    return u[tuple(sl)]


# ----------------------------------------------------------------------------- collision operator
class Landau:
    def __init__(self, N, dv, chunk=8):
        self.N, self.dv, self.chunk = N, dv, chunk
        self.Kg, self.P = cell_averaged_kernel(lambda r: r, N, dv)
        self.Kh, _ = cell_averaged_kernel(lambda r: 1.0 / r, N, dv)

    def _potentials(self, f):
        """g = |.|*f and h = |.|^{-1}*f on the grid extended by 2 ghost layers per v-direction.

        The product-midpoint rule integrates the kernel against the piecewise-constant interpolant
        f~ = f + (dv^2/24) Lap f + O(dv^4); convolving with f - (dv^2/24) Lap_h f instead makes the
        quadrature fourth-order accurate.
        """
        P, N, dv = self.P, self.N, self.dv
        fz = np.pad(f, ((0, 0), (2, 2), (2, 2), (2, 2)))
        lap = sum(interior(d2(fz, a, dv), [b for b in (1, 2, 3) if b != a]) for a in (1, 2, 3))
        fp = np.zeros((f.shape[0],) + tuple(P))
        fp[:, :N[0], :N[1], :N[2]] = f - dv ** 2 / 24 * lap
        fh = sfft.rfftn(fp, axes=(1, 2, 3), workers=WORKERS)
        out = []
        for K in (self.Kg, self.Kh):
            y = sfft.irfftn(fh * K, s=P, axes=(1, 2, 3), workers=WORKERS) * dv ** 3
            # extended output indices -2..N+1
            for ax in (1, 2, 3):
                y = np.roll(y, 2, axis=ax)
            out.append(y[:, :N[0] + 4, :N[1] + 4, :N[2] + 4])
        return out

    def _Q_chunk(self, f):
        dv = self.dv
        g, h = self._potentials(f)
        fz = np.pad(f, ((0, 0), (2, 2), (2, 2), (2, 2)))
        # grad f on the interior
        gf = [interior(d1(fz, a, dv), [b for b in (1, 2, 3) if b != a]) for a in (1, 2, 3)]
        # Hessian of g (= A*f) on the interior
        G = {}
        for a in (1, 2, 3):
            G[a, a] = interior(d2(g, a, dv), [b for b in (1, 2, 3) if b != a])
        for a, b in ((1, 2), (1, 3), (2, 3)):
            c = 6 - a - b
            G[a, b] = G[b, a] = interior(d1(d1(g, a, dv), b, dv), [c])
        gh = [interior(d1(h, a, dv), [b for b in (1, 2, 3) if b != a]) for a in (1, 2, 3)]
        Q = np.zeros_like(f)
        for a in (1, 2, 3):
            Fa = G[a, 1] * gf[0] + G[a, 2] * gf[1] + G[a, 3] * gf[2] - 2.0 * f * gh[a - 1]
            pad = [(0, 0)] * 4
            pad[a] = (2, 2)
            Q += d1(np.pad(Fa, pad), a, dv)
        return Q

    def __call__(self, f):
        return np.concatenate([self._Q_chunk(f[i:i + self.chunk]) for i in range(0, f.shape[0], self.chunk)])


# ----------------------------------------------------------------------------- Vlasov-Poisson pieces
class VPL:
    def __init__(self, L, Nx, V, dv, nu, chunk=8):
        self.L, self.Nx, self.nu, self.dv = L, Nx, nu, dv
        self.x = np.arange(Nx) * L / Nx
        self.dx = L / Nx
        self.v, self.N = velocity_grid(V, dv)
        self.kx = 2 * np.pi * sfft.rfftfreq(Nx, d=self.dx)
        self.xi1 = 2 * np.pi * sfft.rfftfreq(self.N[0], d=dv)
        self.collide = Landau(self.N, dv, chunk) if nu > 0 else None
        self.V1, self.V2, self.V3 = np.meshgrid(*self.v, indexing="ij")
        self.v2sq = self.V1 ** 2 + self.V2 ** 2 + self.V3 ** 2

    def rho(self, f):
        return f.sum(axis=(1, 2, 3)) * self.dv ** 3

    def efield(self, f):
        rh = sfft.rfft(self.rho(f) - 1.0)
        Eh = np.zeros_like(rh)
        Eh[1:] = rh[1:] / (1j * self.kx[1:])
        return sfft.irfft(Eh, n=self.Nx)

    def advect_x(self, f, dt):
        fh = sfft.rfft(f, axis=0, workers=WORKERS)
        fh *= np.exp(-1j * self.kx[:, None] * self.v[0][None, :] * dt)[:, :, None, None]
        return sfft.irfft(fh, n=self.Nx, axis=0, workers=WORKERS)

    def advect_v1(self, f, E, dt):
        fh = sfft.rfft(f, axis=1, workers=WORKERS)
        fh *= np.exp(-1j * self.xi1[None, :] * E[:, None] * dt)[:, :, None, None]
        return sfft.irfft(fh, n=self.N[0], axis=1, workers=WORKERS)

    def collision_rk4(self, f, dt):
        Q = lambda u: self.nu * self.collide(u)
        k1 = Q(f)
        k2 = Q(f + 0.5 * dt * k1)
        k3 = Q(f + 0.5 * dt * k2)
        k4 = Q(f + dt * k3)
        return f + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def step(self, f, dt):
        f = self.advect_x(f, 0.5 * dt)
        E = self.efield(f)
        f = self.advect_v1(f, E, 0.5 * dt)
        if self.collide is not None:
            f = self.collision_rk4(f, dt)
        f = self.advect_v1(f, E, 0.5 * dt)
        f = self.advect_x(f, 0.5 * dt)
        return f

    def diagnostics(self, f):
        dv3, dx = self.dv ** 3, self.dx
        E = self.efield(f)
        ee = 0.5 * np.sum(E ** 2) * dx
        ke = 0.5 * np.sum(f * self.v2sq[None]) * dx * dv3
        mom = [np.sum(f * Vi[None]) * dx * dv3 for Vi in (self.V1, self.V2, self.V3)]
        fpos = np.maximum(f, 1e-300)
        H = np.sum(np.where(f > 0, f * np.log(fpos), 0.0)) * dx * dv3
        T = [np.sum(f * Vi[None] ** 2) * dx * dv3 / self.L for Vi in (self.V1, self.V2, self.V3)]
        return dict(E_L2=np.sqrt(ee), electric_energy=ee, kinetic_energy=ke, total_energy=ke + ee,
                    mass=np.sum(f) * dx * dv3, mom1=mom[0], mom2=mom[1], mom3=mom[2], entropy=H,
                    T1=T[0], T2=T[1], T3=T[2], fmin=float(f.min()))


# ----------------------------------------------------------------------------- initial data
def gauss(v, mu, T):
    return np.exp(-(v - mu) ** 2 / (2 * T)) / np.sqrt(2 * np.pi * T)


def initial_condition(sim, case, alpha, k, c=2.4):
    v1, v2, v3 = sim.v
    if case == "damping":
        fv = gauss(v1, 0, 1)[:, None, None] * gauss(v2, 0, 1)[None, :, None] * gauss(v3, 0, 1)[None, None, :]
    elif case == "two_stream":
        fv = (0.5 * (gauss(v1, c, 1) + gauss(v1, -c, 1)))[:, None, None] * gauss(v2, 0, 1)[None, :, None] \
             * gauss(v3, 0, 1)[None, None, :]
    else:
        raise ValueError(case)
    fv /= fv.sum() * sim.dv ** 3  # discrete unit mass
    return (1 + alpha * np.cos(k * sim.x))[:, None, None, None] * fv[None]


# ----------------------------------------------------------------------------- driver
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="damping", choices=["damping", "two_stream"])
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--k", type=float, default=0.5)
    p.add_argument("--c", type=float, default=2.4)
    p.add_argument("--nu", type=float, default=0.4)
    p.add_argument("--T", type=float, default=15.0)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--Nx", type=int, default=32)
    p.add_argument("--dv", type=float, default=0.25)
    p.add_argument("--V", type=float, nargs=3, default=[6.0, 6.0, 6.0])
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    L = 2 * np.pi / a.k
    sim = VPL(L, a.Nx, a.V, a.dv, a.nu, a.chunk)
    f = initial_condition(sim, a.case, a.alpha, a.k, a.c)
    nsteps = int(round(a.T / a.dt))
    print(f"{a.case}: Nx={a.Nx}, Nv={sim.N}, dv={a.dv}, V={a.V}, dt={a.dt}, nu={a.nu}, steps={nsteps}", flush=True)
    rows = [dict(time=0.0, **sim.diagnostics(f))]
    t0 = time.time()
    for n in range(1, nsteps + 1):
        f = sim.step(f, a.dt)
        if n % a.log_every == 0 or n == nsteps:
            rows.append(dict(time=n * a.dt, **sim.diagnostics(f)))
        if n % 50 == 0 or n == nsteps:
            r = rows[-1]
            print(f"step {n}/{nsteps} t={n * a.dt:.2f} E_L2={r['E_L2']:.5e} dTot={r['total_energy'] - rows[0]['total_energy']:.2e} "
                  f"fmin={r['fmin']:.1e} T=({r['T1']:.3f},{r['T2']:.3f},{r['T3']:.3f}) [{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    keys = list(rows[0].keys())
    np.savetxt(a.out, np.array([[r[k_] for k_ in keys] for r in rows]), delimiter=",", header=",".join(keys), comments="")
    json.dump(vars(a) | dict(Nv=sim.N, wall_time=time.time() - t0), open(a.out.replace(".csv", ".json"), "w"), indent=1)
    np.save(a.out.replace(".csv", "_final.npy"), f.astype(np.float32))


if __name__ == "__main__":
    main()
