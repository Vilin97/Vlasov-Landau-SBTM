"""Validation of the grid Landau operator against an independent Monte Carlo evaluation."""
import numpy as np, time
from eulerian_vpl import Landau, velocity_grid, gauss

def bimax(v, T):
    v1, v2, v3 = v
    return gauss(v1,0,T[0])[:,None,None]*gauss(v2,0,T[1])[None,:,None]*gauss(v3,0,T[2])[None,None,:]

def mc_dT1(T, n=4_000_000, seed=0):
    """d/dt int v1^2 f = -1/2 E_{v,w~f}[(grad phi(v)-grad phi(w))^T A(v-w) (s(v)-s(w))], phi=v1^2."""
    rng = np.random.default_rng(seed); T = np.asarray(T)
    acc = []
    for _ in range(10):
        v = rng.normal(size=(n,3))*np.sqrt(T); w = rng.normal(size=(n,3))*np.sqrt(T)
        z = v-w; r = np.linalg.norm(z,axis=1,keepdims=True)
        ds = -v/T + w/T
        Ads = (ds - z*np.sum(z*ds,1,keepdims=True)/r**2)/r
        dphi = np.zeros_like(z); dphi[:,0] = 2*(v[:,0]-w[:,0])
        acc.append(-0.5*np.sum(dphi*Ads,1))
    acc = np.concatenate(acc)
    return acc.mean(), acc.std()/np.sqrt(acc.size)

for dv, V in [(0.3, 6.0), (0.25, 6.0), (0.2, 6.0)]:
    v, N = velocity_grid(V, dv)
    t0=time.time(); Lop = Landau(N, dv, chunk=1); tk=time.time()-t0
    V1,V2,V3 = np.meshgrid(*v, indexing="ij"); d3=dv**3
    M = bimax(v,(1,1,1)); M/=M.sum()*d3
    QM = Lop(M[None])[0]
    T=(2.0,0.5,0.5); f = bimax(v,T); f/=f.sum()*d3
    t0=time.time(); Q = Lop(f[None])[0]; tq=time.time()-t0
    sc = np.abs(Q).max()
    print(f"dv={dv} N={N} kernel {tk:.1f}s, Q eval {tq:.2f}s")
    print(f"  |Q(M)|max/|Q(f)|max = {np.abs(QM).max()/sc:.2e}")
    print(f"  mass {Q.sum()*d3:.2e}, mom {[float('%.1e'%(np.sum(Q*Vi)*d3)) for Vi in (V1,V2,V3)]}, energy {np.sum(Q*(V1**2+V2**2+V3**2))*d3:.2e}")
    print(f"  dT1/dt grid = {np.sum(Q*V1**2)*d3:.5f}")
m, s = mc_dT1((2.0,0.5,0.5))
print(f"dT1/dt Monte Carlo = {m:.5f} +- {s:.5f}")
