"""Numerical example of the paper
  A. Benchebba, R. Postoyan, V. Andrieu, D. Astolfi,
  "On the construction of cost-detectability functions in optimal control", 2026.

Recurrent neural network x+ = A x + B u + G tanh(K x), y = C x, stage cost l = y^2 + u^2,
attractor A = {0}. The script
  1) certifies cost-detectability with W(x) = |x|^2 through the LMIs of Proposition 3(c),
  2) builds the set U_eta(x) of non-optimal inputs for Vhat = V* = p x1^2 and eta = 0.5,
  3) checks the strict decrease of Y = Vhat + mu W along 1000 random solutions,
  4) plots Fig. 1 (fig_nonoptimal.pdf / .png).
Run:  python rnn_nonoptimal_inputs.py
"""
import numpy as np, cvxpy as cp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

A = np.array([[1.2, 0.], [0.5, 0.8]]); B = np.array([[1.], [0.]])
G = np.array([[0.], [0.4]]);            K = np.array([[1., -1.]]); C = np.array([[1., 0.]])
f = lambda x, u: A@x + B[:, 0]*u + G[:, 0]*np.tanh(K@x)
ell = lambda x, u: x[0]**2 + u**2
D = (0.0, 1.0)

# ---- LMI (9) with lambda fixed, minimising k^2 (to choose L), then rounded certificate ----
lam_fix = 0.64
P = cp.Variable((2, 2), symmetric=True); Z = cp.Variable((2, 1)); s = cp.Variable()
cons = [P >> np.eye(2)]
for d in D:
    M = P@(A + d*G@K) - Z@C; cons.append(cp.bmat([[lam_fix*P, M.T], [M, P]]) >> 0)
Nm = cp.hstack([P@B, Z]); cons.append(cp.bmat([[s*np.eye(2), Nm.T], [Nm, P]]) >> 0)
cp.Problem(cp.Minimize(s), cons).solve(solver="CLARABEL")
print("LMI: P =", np.round(P.value, 4).tolist(), " L =", np.round(np.linalg.solve(P.value, Z.value).ravel(), 4))

P = np.eye(2); L = np.array([[0.55], [0.5]])
lam = max(np.linalg.eigvalsh((A + d*G@K - L@C).T@(A + d*G@K - L@C)).max() for d in D)
TIGHT_KAPPA = False   # False: kappa from the proof of Prop. 3(c); True: kappa(s)=||[B L]||_P s
BL = np.hstack([B, L])
k2 = np.linalg.eigvalsh(BL.T@BL).max() if TIGHT_KAPPA else (np.linalg.norm(B, 2) + np.linalg.norm(L, 2))**2
cT = (1-lam)/2; CW = (1+lam)/(1-lam)*k2
print(f"rounded certificate: lambda={lam:.4f} k2={k2:.4f} cT={cT:.4f} CW={CW:.4f}")
rng = np.random.default_rng(0); worst = -np.inf
for _ in range(200000):
    x = rng.normal(size=2)*rng.uniform(0, 20); u = rng.normal()*rng.uniform(0, 20)
    worst = max(worst, f(x, u)@f(x, u) - x@x + cT*(x@x) - CW*ell(x, u))
print("sampled max of W(f)-W+cT|x|^2-CW l (<=0 expected):", worst)

# ---- V* = p x1^2 (scalar Riccati p^2 - 1.44 p - 1 = 0), U_eta = {theta x1, theta in [th-, th+]} ----
p = 0.72 + np.sqrt(0.72**2 + 1); Fopt = 1.2*p/(1+p); eta = 0.5
disc = p**2 - 1.44*eta*p - eta**2
th_m = (-1.2*p - np.sqrt(disc))/(p + eta); th_p = (-1.2*p + np.sqrt(disc))/(p + eta)
print(f"p={p:.4f}  u*=-{Fopt:.4f} x1  theta in [{th_m:.4f}, {th_p:.4f}]")
mu = eta/CW; r = mu*cT/(p + mu); Mc = np.sqrt((p + mu)/(mu*cT))
print(f"mu={mu:.4f}  r={r:.5f}  sqrt(1-r)={np.sqrt(1-r):.5f}  M={Mc:.3f}")
Vh = lambda x: p*x[0]**2; Y = lambda x: Vh(x) + mu*(x@x)

worstY = -np.inf
for real in range(1000):
    x = np.array([2.0, 6.0]) if real == 0 else rng.uniform(-10, 10, 2); X = [x]; Uk = []
    for k in range(60):
        th = rng.uniform(th_m, th_p); u = th*x[0]; xn = f(x, u)
        assert Vh(xn) - Vh(x) <= -eta*ell(x, u) + 1e-9*(1 + x@x)
        worstY = max(worstY, Y(xn) - Y(x) + mu*cT*(x@x)); x = xn; X.append(x); Uk.append(u)
    if real == 0: X0, U0 = np.array(X), np.array(Uk)
print("max over 1000 runs of Y(k+1)-Y(k)+mu cT|x(k)|^2 (<=0 expected):", worstY)
print("u(0..4) =", np.round(U0[:5], 3), " u*(0..4) =", np.round(-Fopt*X0[:5, 0], 3))
n2 = (X0**2).sum(1); print("observed |x(k+1)|/|x(k)|, k=20..23:", np.round(np.sqrt(n2[21:25]/n2[20:24]), 3))

# ---- figure (one IEEE column) ----
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
kk = 20; Vk = p*X0[:, 0]**2; Yk = Vk + mu*n2
dV = Vk[:-1] - Vk[1:]; dY = Yk[:-1] - Yk[1:]              # decreases (>= 0)
fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.3), sharex=True)
ax[0].plot(range(kk), X0[:kk, 0], "o-", ms=2.5, lw=1, label=r"$y=x_1$")
ax[0].plot(range(kk), X0[:kk, 1], "s-", ms=2.5, lw=1, label=r"$x_2$")
ax[0].plot(range(kk), U0[:kk], "^-", ms=2.5, lw=1, label=r"$u\in\mathcal{U}_\eta(x)$")
ax[0].legend(fontsize=7, ncol=3, loc="upper right"); ax[0].grid(alpha=.3)
ax[1].semilogy(range(kk), dV[:kk], "o-", ms=2.5, lw=1, label=r"$\Delta\widehat V(k)$")
ax[1].semilogy(range(kk), dY[:kk], "s-", ms=2.5, lw=1, label=r"$\Delta Y(k)$")
ax[1].semilogy(range(kk), mu*cT*n2[:kk], "k--", lw=1, label=r"$\mu c_T|x(k)|^2$")
print("check dY >= mu cT |x|^2 on plotted steps:", np.all(dY[:kk] >= mu*cT*n2[:kk] - 1e-300))
ax[1].set_ylim(1e-15, 1e3); ax[1].set_xlabel(r"$k$")
ax[1].legend(fontsize=7, loc="upper right"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig_nonoptimal.pdf"); fig.savefig("fig_nonoptimal.png", dpi=200)
