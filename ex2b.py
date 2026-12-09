"""Exercício 2B - EKF-SLAM 2D com landmarks (cantos) extraídos dos scans do Ex. 2A.

  (1) Detecção de landmarks: cada scan é segmentado em agrupamentos contínuos (quebra quando a distância
      entre raios vizinhos salta), cada agrupamento é dividido em retas por split-and-merge (ajuste por
      mínimos quadrados totais) e um CANTO é o vértice entre duas retas consecutivas com ângulo de 55-125°
      (pico de curvatura do contorno). A posição do canto é a INTERSEÇÃO das duas retas ajustadas (usa todos
      os pontos das duas faces, bem mais preciso que um ponto isolado do scan). Medição: (distância, azimute).
      Associação entre frames por DISTÂNCIA MÍNIMA de Mahalanobis (vizinho mais próximo) com porta χ²(2) 99 %;
      observação longe de todos os landmarks (d² > 25) cria um landmark novo; zona intermediária é descartada
      (ambígua). Associação um-para-um por scan (gulosa, menor distância primeiro).
  (2) EKF-SLAM: estado μ = [x, y, θ, m1x, m1y, ..., mnx, mny], covariância Σ conjunta.
        predição: modelo de odometria com o incremento (dx, dy, dθ) do ICP do Ex. 2A como "controle";
                  só o bloco da pose e as covariâncias cruzadas pose-mapa mudam (O(n));
        atualização: modelo distância-azimute, Jacobiano H esparso (pose + 1 landmark), forma de Joseph;
        inicialização de landmark com os Jacobianos da observação inversa (aumento de Σ).
      Ruídos Q (odometria) e R (canto) CALIBRADOS numa sequência separada (outra semente do LiDAR), não nos
      dados avaliados.
  (3) Mapa de landmarks com elipses de incerteza 95 % e trajeto EKF x odometria pura x ground truth.
  (4) Redução do erro de posição com e sem SLAM, para as duas odometrias do Ex. 2A (ICP ponto-a-ponto, com
      drift maior, e ICP ponto-a-linha, já muito bom).

Saídas: outputs/ex2b_mapa_landmarks.png, outputs/ex2b_trajetorias.png, outputs/ex2b_cantos_scan.png,
logs/ex2b.txt.  Uso: python ex2b.py   (lê outputs/ex2a_scans.npz; rode antes o ex2a.py)
"""
import os
import time

import numpy as np

import lidar_sim as L
from common import OUT, Tee, table
from ex2a import icp, normais_2d, rpe

CHI2_99 = 9.21      # porta de associação (2 g.l., 99 %)
NOVO_D2 = 25.0      # acima disso a observação vira landmark novo
CHI2_95 = 5.991     # elipse de 95 %


# ====================================================================================== landmarks
def _split(P, thr):
    """Split-and-merge recursivo: índices de quebra de uma polilinha ordenada."""
    if len(P) < 3:
        return []
    a, b = P[0], P[-1]
    d = b - a
    n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-12)
    dist = np.abs((P - a) @ n)
    i = int(np.argmax(dist))
    if dist[i] < thr:
        return []
    return _split(P[:i + 1], thr) + [i] + [i + j for j in _split(P[i:], thr)]


def _reta(P):
    """Reta por mínimos quadrados totais: (centroide, direção unitária)."""
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c)
    return c, Vt[0]


def detectar_cantos(ang, r, r_max=20.0, split_thr=0.10, min_pts=3, min_len=0.4, devolver_segmentos=False):
    """Cantos (x, y no referencial do sensor) a partir de um scan polar ordenado por ângulo.
    Parâmetros escolhidos numa varredura contra os cantos reais (sequência de calibração): alcance 20 m,
    split 0,10 m, >= 3 pontos e >= 0,4 m por face -> 3,7 cantos/scan, 97 % corretos, erro RMS 6 cm.
    (Com 1° de resolução, um pilar de 0,8 m a 20 m tem só ~2 pontos por face: além disso não há canto.)"""
    ok = np.isfinite(r) & (r < r_max)
    P = np.c_[r * np.cos(ang), r * np.sin(ang)]
    # agrupamentos contínuos: quebra quando falta retorno ou há salto (> 0,3 m + 5 % do alcance)
    grupos, cur = [], []
    for i in range(len(r)):
        if not ok[i]:
            if cur:
                grupos.append(cur)
            cur = []
            continue
        if cur and np.linalg.norm(P[i] - P[cur[-1]]) > 0.3 + 0.05 * r[i]:
            grupos.append(cur)
            cur = []
        cur.append(i)
    if cur:
        grupos.append(cur)
    if len(grupos) > 1 and grupos[0][0] == 0 and grupos[-1][-1] == len(r) - 1 and \
            np.linalg.norm(P[0] - P[-1]) <= 0.3 + 0.05 * r[0]:
        grupos[0] = grupos.pop() + grupos[0]          # agrupamento que cruza 359° -> 0°
    cantos, segs = [], []
    for g in grupos:
        Q = P[g]
        if len(Q) < 2 * min_pts:
            continue
        cortes = [0] + _split(Q, split_thr) + [len(Q) - 1]
        retas = []
        for a, b in zip(cortes[:-1], cortes[1:]):
            S = Q[a:b + 1]
            comprimento = np.linalg.norm(S[-1] - S[0])
            retas.append((S, comprimento, _reta(S) if len(S) >= 2 else None))
            segs.append(S)
        for (S1, l1, f1), (S2, l2, f2) in zip(retas[:-1], retas[1:]):
            if len(S1) < min_pts or len(S2) < min_pts or l1 < min_len or l2 < min_len:
                continue
            (c1, d1), (c2, d2) = f1, f2
            ang_ = np.degrees(np.arccos(np.clip(abs(d1 @ d2), 0, 1)))
            if ang_ < 55:          # |cos| -> ângulo agudo entre direções em [0, 90]; precisa ser ~90°
                continue
            # interseção das duas retas: c1 + a d1 = c2 + b d2
            Am = np.c_[d1, -d2]
            if abs(np.linalg.det(Am)) < 1e-6:
                continue
            a_, _ = np.linalg.solve(Am, c2 - c1)
            X = c1 + a_ * d1
            if np.linalg.norm(X - S1[-1]) > 0.4:      # longe do vértice da polilinha: espúrio
                continue
            cantos.append(X)
    cantos = np.array(cantos).reshape(-1, 2)
    return (cantos, segs) if devolver_segmentos else cantos


def para_polar(C):
    return np.c_[np.hypot(C[:, 0], C[:, 1]), np.arctan2(C[:, 1], C[:, 0])]


# ========================================================================================== EKF-SLAM
class EKFSLAM:
    def __init__(self, pose0, Q, R, sigma0=1e-6):
        self.mu = np.array(pose0, float)
        self.S = np.eye(3) * sigma0             # pose inicial conhecida (define o referencial do mapa)
        self.Q, self.R = Q, R
        self.n_obs = []                         # nº de vezes que cada landmark foi observado

    @property
    def n(self):
        return (len(self.mu) - 3) // 2

    def predizer(self, u):
        dx, dy, dth = u
        x, y, th = self.mu[:3]
        c, s = np.cos(th), np.sin(th)
        self.mu[:3] = [x + c * dx - s * dy, y + s * dx + c * dy, L.wrap(th + dth)]
        G = np.array([[1, 0, -s * dx - c * dy], [0, 1, c * dx - s * dy], [0, 0, 1]])
        V = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        S = self.S
        S[:3, :3] = G @ S[:3, :3] @ G.T + V @ self.Q @ V.T
        S[:3, 3:] = G @ S[:3, 3:]
        S[3:, :3] = S[:3, 3:].T

    def _h(self, j):
        """Observação prevista e Jacobianos para o landmark j."""
        x, y, th = self.mu[:3]
        m = self.mu[3 + 2 * j: 5 + 2 * j]
        d = m - [x, y]
        q = d @ d
        sq = np.sqrt(q)
        z = np.array([sq, L.wrap(np.arctan2(d[1], d[0]) - th)])
        Hp = np.array([[-d[0] / sq, -d[1] / sq, 0], [d[1] / q, -d[0] / q, -1]])
        Hm = np.array([[d[0] / sq, d[1] / sq], [-d[1] / q, d[0] / q]])
        return z, Hp, Hm

    def _S_inov(self, j, Hp, Hm):
        k = 3 + 2 * j
        S = self.S
        return (Hp @ S[:3, :3] @ Hp.T + Hp @ S[:3, k:k + 2] @ Hm.T + Hm @ S[k:k + 2, :3] @ Hp.T +
                Hm @ S[k:k + 2, k:k + 2] @ Hm.T + self.R)

    def associar(self, Z):
        """Vizinho mais próximo por distância de Mahalanobis, com porta e exclusividade."""
        pares, novos = [], []
        cand = []
        for i, z in enumerate(Z):
            best, d2b = None, np.inf
            for j in range(self.n):
                zh, Hp, Hm = self._h(j)
                if abs(zh[0] - z[0]) > 3.0:          # pré-filtro barato por distância
                    continue
                nu = np.array([z[0] - zh[0], L.wrap(z[1] - zh[1])])
                Sj = self._S_inov(j, Hp, Hm)
                d2 = nu @ np.linalg.solve(Sj, nu)
                if d2 < d2b:
                    best, d2b = j, d2
            cand.append((d2b, i, best))
        usados = set()
        for d2, i, j in sorted(cand, key=lambda c: c[0]):
            if d2 < CHI2_99 and j not in usados:
                pares.append((i, j))
                usados.add(j)
            elif d2 > NOVO_D2:
                novos.append(i)
        return pares, novos

    def atualizar(self, z, j):
        zh, Hp, Hm = self._h(j)
        k = 3 + 2 * j
        N = len(self.mu)
        H = np.zeros((2, N))
        H[:, :3], H[:, k:k + 2] = Hp, Hm
        Sinov = H @ self.S @ H.T + self.R
        K = self.S @ H.T @ np.linalg.inv(Sinov)
        nu = np.array([z[0] - zh[0], L.wrap(z[1] - zh[1])])
        self.mu = self.mu + K @ nu
        self.mu[2] = L.wrap(self.mu[2])
        IKH = np.eye(N) - K @ H
        self.S = IKH @ self.S @ IKH.T + K @ self.R @ K.T          # forma de Joseph (simétrica, PSD)
        self.n_obs[j] += 1

    def adicionar(self, z):
        x, y, th = self.mu[:3]
        r, b = z
        a = th + b
        m = np.array([x + r * np.cos(a), y + r * np.sin(a)])
        Gp = np.array([[1, 0, -r * np.sin(a)], [0, 1, r * np.cos(a)]])
        Gz = np.array([[np.cos(a), -r * np.sin(a)], [np.sin(a), r * np.cos(a)]])
        N = len(self.mu)
        Snew = np.zeros((N + 2, N + 2))
        Snew[:N, :N] = self.S
        Smx = Gp @ self.S[:3, :]                               # covariância cruzada novo landmark x estado
        Snew[N:, :N] = Smx
        Snew[:N, N:] = Smx.T
        Snew[N:, N:] = Gp @ self.S[:3, :3] @ Gp.T + Gz @ self.R @ Gz.T
        self.mu = np.r_[self.mu, m]
        self.S = Snew
        self.n_obs.append(1)


def rodar_ekf(scans_polar, ang, incs, pose0, Q, R):
    ekf = EKFSLAM(pose0, Q, R)
    poses, covs, n_assoc, n_novos, tempos = [np.array(pose0)], [ekf.S[:3, :3].copy()], [], [], []
    for k in range(len(scans_polar)):
        t0 = time.perf_counter()
        if k > 0:
            ekf.predizer(incs[k - 1])
        Z = para_polar(detectar_cantos(ang, scans_polar[k]))
        pares, novos = ekf.associar(Z)
        for i, j in pares:
            ekf.atualizar(Z[i], j)
        for i in novos:
            ekf.adicionar(Z[i])
        tempos.append((time.perf_counter() - t0) * 1e3)
        n_assoc.append(len(pares))
        n_novos.append(len(novos))
        if k > 0:
            poses.append(ekf.mu[:3].copy())
            covs.append(ekf.S[:3, :3].copy())
    return ekf, np.array(poses), np.array(covs), np.array(n_assoc), np.array(n_novos), np.array(tempos)


# ======================================================================================= calibração
def calibrar(seed=99, n=50):
    """Q e R a partir de uma sequência de CALIBRAÇÃO (outra realização do ruído do LiDAR)."""
    A, B, _, cantos_gt = L.mundo()
    gt, _ = L.trajetoria(n)
    rng = np.random.default_rng(seed)
    scans, errs_c = [], []
    for p in gt:
        ang, r = L.raycast(p, A, B, rng=rng)
        scans.append((ang, r))
        C = detectar_cantos(ang, r)
        if len(C):
            Cw = L.apply(L.T(*p), C)
            d = np.linalg.norm(Cw[:, None] - cantos_gt[None], axis=2)
            j = d.argmin(1)
            okc = d.min(1) < 0.5
            z = para_polar(C[okc])
            zg = para_polar(L.apply(L.T_inv(L.T(*p)), cantos_gt[j[okc]]))
            errs_c.append(np.c_[z[:, 0] - zg[:, 0], L.wrap(z[:, 1] - zg[:, 1])])
    errs_c = np.vstack(errs_c)
    R = np.diag(np.maximum(np.std(errs_c, axis=0) * 1.5, [0.02, np.radians(0.2)]) ** 2)
    out = {}
    for met in ("p2p", "p2l"):
        incs, M_prev = [], np.eye(3)
        pts = [L.scan_to_points(a, r) for a, r in scans]
        for k in range(n - 1):
            M, _ = icp(pts[k + 1], pts[k], T0=M_prev, metodo=met, dst_cache=normais_2d(pts[k]))
            incs.append(L.pose_of(M))
            M_prev = M
        incs = np.array(incs)
        e = []
        for k, u in enumerate(incs):
            g = L.pose_of(L.T_inv(L.T(*gt[k])) @ L.T(*gt[k + 1]))
            e.append([u[0] - g[0], u[1] - g[1], L.wrap(u[2] - g[2])])
        e = np.array(e)
        sd = np.sqrt(np.mean(e ** 2, axis=0)) * 2.0                 # RMS inflado 2x (margem de consistência)
        out[met] = np.diag(np.maximum(sd, [0.005, 0.005, np.radians(0.05)]) ** 2)
    return out, R, len(errs_c)


# =========================================================================================== figuras
def elipse(mean, cov, k=1.0, n=60):
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w, 0)
    t = np.linspace(0, 2 * np.pi, n)
    circ = np.c_[np.cos(t), np.sin(t)] * np.sqrt(CHI2_95 * w)
    return mean + k * circ @ v.T


def plot_mapa(polys, cantos_gt, gt, odo, ekf, est, path, titulo, zoom=((36, 47), (11, 20))):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for ax, amp in ((axs[0], 10.0), (axs[1], 1.0)):
        for P in polys:
            Q = np.vstack([P, P[:1]])
            ax.plot(Q[:, 0], Q[:, 1], color="0.8", lw=2, zorder=1)
        ax.plot(cantos_gt[:, 0], cantos_gt[:, 1], "k+", ms=6, mew=0.8, zorder=2, label="cantos reais (GT)")
        for j in range(ekf.n):
            m = ekf.mu[3 + 2 * j: 5 + 2 * j]
            E = elipse(m, ekf.S[3 + 2 * j: 5 + 2 * j, 3 + 2 * j: 5 + 2 * j], amp)
            ax.plot(E[:, 0], E[:, 1], color="#1f77b4", lw=0.9, zorder=3)
        lm = ekf.mu[3:].reshape(-1, 2)
        ax.plot(lm[:, 0], lm[:, 1], ".", color="#1f77b4", ms=4, zorder=4,
                label=f"landmarks EKF ({ekf.n}) + elipse 95 %" + (f" (ampliada {amp:.0f}x)" if amp > 1 else ""))
        ax.plot(gt[:, 0], gt[:, 1], "k-", lw=1.6, zorder=5, label="ground truth")
        ax.plot(odo[:, 0], odo[:, 1], "--", color="#ff7f0e", lw=1.6, zorder=5, label="odometria pura (ICP)")
        ax.plot(est[:, 0], est[:, 1], "-", color="#2ca02c", lw=1.6, zorder=6, label="EKF-SLAM")
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
    axs[0].set_xlim(-2, 62)
    axs[0].set_ylim(-2, 42)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False, fontsize=8)
    axs[0].set_title(titulo, fontsize=10)
    axs[1].set_xlim(*zoom[0])
    axs[1].set_ylim(*zoom[1])
    axs[1].set_title("zoom (escala real das elipses 95 %)", fontsize=10)
    for (x0, x1), (y0, y1) in [zoom]:
        axs[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls=":", color="r"))
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def plot_erros(dist, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(res), figsize=(7 * len(res), 4.4), squeeze=False)
    for ax, (nome, (e_odo, e_ekf, sig)) in zip(axs[0], res.items()):
        ax.plot(dist, e_odo, "--o", ms=2.5, color="#ff7f0e", label="odometria pura (ICP)")
        ax.plot(dist, e_ekf, "-o", ms=2.5, color="#2ca02c", label="EKF-SLAM")
        ax.fill_between(dist, 0, 2.45 * sig, color="#2ca02c", alpha=0.12, label="limite 95 % do EKF (2,45 σ)")
        ax.set_title(f"odometria: {nome}", fontsize=10)
        ax.set_xlabel("distância percorrida (m)")
        ax.set_ylabel("erro de posição (m)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_cantos(ang, r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C, segs = detectar_cantos(ang, r, devolver_segmentos=True)
    P = L.scan_to_points(ang, r)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(P[:, 0], P[:, 1], s=3, c="0.6", label="pontos do scan (σ = 5 cm)")
    for i, S in enumerate(segs):
        ax.plot(S[[0, -1], 0], S[[0, -1], 1], "-", lw=1.5, color=plt.cm.tab10(i % 10))
    ax.plot(C[:, 0], C[:, 1], "rx", ms=9, mew=2, label=f"cantos detectados ({len(C)})")
    ax.plot(0, 0, "k^", ms=10, label="sensor")
    ax.set_aspect("equal")
    ax.set_xlim(-26, 26)
    ax.set_ylim(-26, 26)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Split-and-merge + cantos = interseção de retas (alcance ≤ 20 m)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    tee = Tee("ex2b")
    path = os.path.join(OUT, "ex2a_scans.npz")
    if not os.path.exists(path):
        raise SystemExit("rode antes: python ex2a.py")
    D = np.load(path)
    ranges, ang, gt = D["ranges"], D["angles"], D["gt"]
    A, B, polys, cantos_gt = L.mundo()
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]

    Qs, R, n_cal = calibrar()
    print(f"Calibração (sequência independente, semente 99): {n_cal} cantos -> R = diag(σ_r = "
          f"{np.sqrt(R[0, 0]) * 100:.1f} cm, σ_b = {np.degrees(np.sqrt(R[1, 1])):.2f}°)")
    for met, Q in Qs.items():
        print(f"  Q[{met}] = diag(σ_dx = {np.sqrt(Q[0, 0]) * 100:.1f} cm, σ_dy = {np.sqrt(Q[1, 1]) * 100:.1f} cm, "
              f"σ_dθ = {np.degrees(np.sqrt(Q[2, 2])):.3f}°) por par de scans")

    nc = [len(detectar_cantos(ang, r)) for r in ranges]
    print(f"\nLandmarks por scan: média {np.mean(nc):.1f}, mín {min(nc)}, máx {max(nc)}")
    plot_cantos(ang, ranges[10], os.path.join(OUT, "ex2b_cantos_scan.png"))

    # odometrias do Ex. 2A (recalculadas aqui com o mesmo ICP para ter as duas variantes)
    pts = [L.scan_to_points(ang, r) for r in ranges]
    odos = {}
    for met in ("p2p", "p2l"):
        incs, poses, M_prev = [], [L.T(*gt[0])], np.eye(3)
        for k in range(len(pts) - 1):
            M, _ = icp(pts[k + 1], pts[k], T0=M_prev, metodo=met, dst_cache=normais_2d(pts[k]))
            incs.append(L.pose_of(M))
            poses.append(poses[-1] @ M)
            M_prev = M
        odos[met] = (np.array(incs), np.array([L.pose_of(P) for P in poses]))

    linhas, res_err, ekfs = [], {}, {}
    nomes = {"p2p": "ICP ponto-a-ponto", "p2l": "ICP ponto-a-linha"}
    for met in ("p2p", "p2l"):
        incs, odo = odos[met]
        ekf, est, covs, n_as, n_nv, tms = rodar_ekf(ranges, ang, incs, gt[0], Qs[met], R)
        ekfs[met] = (ekf, est, odo)
        e_odo = np.linalg.norm(odo[:, :2] - gt[:, :2], axis=1)
        e_ekf = np.linalg.norm(est[:, :2] - gt[:, :2], axis=1)
        th_odo = np.degrees(np.abs(L.wrap(odo[:, 2] - gt[:, 2])))
        th_ekf = np.degrees(np.abs(L.wrap(est[:, 2] - gt[:, 2])))
        sig = np.sqrt(np.maximum(covs[:, 0, 0], covs[:, 1, 1]))
        # consistência: GT dentro da elipse 95 % da pose?
        nees = np.array([(est[k, :2] - gt[k, :2]) @ np.linalg.solve(covs[k][:2, :2] + 1e-12 * np.eye(2),
                                                                      est[k, :2] - gt[k, :2]) for k in range(1, len(gt))])
        cons = 100 * np.mean(nees < CHI2_95)
        lm = ekf.mu[3:].reshape(-1, 2)[np.array(ekf.n_obs) >= 2]     # landmarks confirmados (>= 2 observações)
        e_lm = np.linalg.norm(lm[:, None] - cantos_gt[None], axis=2).min(1)
        res_err[nomes[met]] = (e_odo, e_ekf, sig)
        ate_o, ate_e = np.sqrt(np.mean(e_odo ** 2)), np.sqrt(np.mean(e_ekf ** 2))
        linhas += [[f"odometria pura ({nomes[met]})", ate_o, e_odo[-1], e_odo.max(), th_odo[-1], "-", "-", "-"],
                   [f"EKF-SLAM ({nomes[met]})", ate_e, e_ekf[-1], e_ekf.max(), th_ekf[-1],
                    f"{ekf.n}, {len(lm)} confirm. (RMSE {np.sqrt(np.mean(e_lm ** 2)) * 100:.1f} cm)", f"{cons:.0f} %",
                    f"{np.mean(tms):.0f} / {tms[-1]:.0f}"]]
        print(f"\n[{nomes[met]}] EKF-SLAM: {ekf.n} landmarks no mapa, {n_as.sum()} atualizações "
              f"({n_as.mean():.1f}/scan), estado final com {len(ekf.mu)} variáveis "
              f"(Σ {len(ekf.mu)}x{len(ekf.mu)})")
        print(f"   erro de posição: ATE {ate_o:.3f} m -> {ate_e:.3f} m  (redução de {100 * (1 - ate_e / ate_o):.1f} %); "
              f"erro final {e_odo[-1]:.3f} m -> {e_ekf[-1]:.3f} m (redução de {100 * (1 - e_ekf[-1] / e_odo[-1]):.1f} %)"
              f"; orientação final {th_odo[-1]:.2f}° -> {th_ekf[-1]:.2f}°")

    print("\nResumo - erro de posição com e sem correção SLAM (50 scans, 117 m)")
    table(["trajeto", "ATE RMSE (m)", "erro final (m)", "erro máx (m)", "erro θ final (°)", "landmarks",
           "consistência (GT na elipse 95 %)", "ms/scan (médio/último)"], linhas,
          [None, "{:.3f}", "{:.3f}", "{:.3f}", "{:.2f}", None, None, None])

    ekf, est, odo = ekfs["p2p"]
    plot_mapa(polys, cantos_gt, gt, odo, ekf, est, os.path.join(OUT, "ex2b_mapa_landmarks.png"),
              "Ex. 2B - EKF-SLAM: landmarks (cantos) com elipses 95 % e trajetos (odometria ICP ponto-a-ponto)")
    ekf2, est2, odo2 = ekfs["p2l"]
    plot_mapa(polys, cantos_gt, gt, odo2, ekf2, est2, os.path.join(OUT, "ex2b_mapa_landmarks_p2l.png"),
              "Ex. 2B - EKF-SLAM com odometria ICP ponto-a-linha")
    plot_erros(dist, res_err, os.path.join(OUT, "ex2b_trajetorias.png"))
    print("\nfiguras: outputs/ex2b_mapa_landmarks.png, outputs/ex2b_mapa_landmarks_p2l.png, "
          "outputs/ex2b_trajetorias.png, outputs/ex2b_cantos_scan.png")
    tee.close()

# =====================================================================================================
# LIMITAÇÕES DO EKF-SLAM COM MUITOS LANDMARKS E COMO O GRAPH-SLAM AS ENDEREÇA
# * Custo: o estado tem 3 + 2n variáveis e a covariância é DENSA (toda observação correlaciona a pose com
#   todos os landmarks). Cada atualização custa O(n²) em tempo e a matriz O(n²) em memória: com 10⁴ landmarks
#   (um bairro) são 2·10⁸ números e cada canto observado reescreve a matriz inteira; a 10 Hz com dezenas de
#   observações por scan isso é inviável em tempo real. O log mostra o ms/scan crescendo com n.
# * Linearização única: o EKF lineariza no estado ATUAL e nunca revisita; erros de linearização (sobretudo
#   de orientação) ficam "congelados" no mapa e a covariância fica otimista (inconsistência - ver a coluna
#   de consistência e o limite 95 % no gráfico). Em laços grandes, quando o erro de θ é grande, a correção
#   de fechamento de laço sai torta.
# * Associação de dados frágil: a decisão é tomada uma vez, por vizinho mais próximo; uma associação errada
#   (dois pilares iguais lado a lado - ambiente repetitivo como este estacionamento) entra no filtro e não
#   pode ser desfeita, podendo divergir. Precisa de landmarks pontuais bem separados.
# * Graph-SLAM (pose-graph / factor graph: g2o, GTSAM, iSAM2, Cartographer) guarda TODAS as poses como nós e
#   as medições como restrições (fatores: odometria ICP entre poses consecutivas, observações de landmarks,
#   fechamentos de laço por scan matching). Resolve por mínimos quadrados não lineares (Gauss-Newton /
#   Levenberg-Marquardt) RELINEARIZANDO a cada iteração. A matriz de informação é ESPARSA (cada fator liga
#   2 nós), então a solução usa Cholesky esparso com ordenação (COLAMD) em ~O(n) a O(n^1,5) em vez de O(n²) a
#   O(n³); o iSAM2 ainda atualiza incrementalmente só a parte afetada. Associações podem ser revistas
#   (fatores removidos/robustos - kernels de Huber/Cauchy, switchable constraints) e o mapa pode até ser
#   denso (scans inteiros por pose), sem landmarks explícitos. Por isso sistemas atuais (Cartographer,
#   LIO-SAM, ORB-SLAM3) usam grafo + otimização em janela/keyframes, e o EKF fica restrito a fusão local
#   de baixa dimensão (pose + velocidade + IMU).
# =====================================================================================================
