"""Exercício 2A - Odometria por ICP com LiDAR 2D simulado, mapa acumulado e drift.

  (1) LiDAR 2D simulado em numpy (lidar_sim.py): anel horizontal de um Velodyne VLP-16, 360 raios (1°),
      alcance 100 m, ruído gaussiano σ = 0,05 m, num estacionamento subterrâneo 60 x 40 m (ambiente sem GPS).
  (2) ICP implementado em numpy (scipy cKDTree para vizinho mais próximo), em duas variantes:
        * ponto-a-ponto: correspondência por vizinho mais próximo + solução fechada por SVD (Kabsch/Umeyama);
        * ponto-a-linha (o "ponto-a-plano" em 2D): minimiza a distância de cada ponto à reta tangente do
          scan de referência (normal por PCA de 6 vizinhos); linearização de Gauss-Newton em (tx, ty, θ).
      Rejeição de pares com limiar decrescente (2 m -> max(0,25 m, 3·mediana)) para ignorar regiões que só
      aparecem num dos scans (oclusões) e chute inicial por modelo de velocidade constante (incremento
      anterior). As duas variantes são conferidas contra o open3d.pipelines.registration (mesmos dados).
  (3) As transformações relativas T_k,k+1 são acumuladas (T_k+1 = T_k · T_k,k+1) ao longo de 50 scans ->
      trajeto estimado + mapa 2D acumulado (todos os pontos levados ao referencial do 1º scan).
  (4) Erro de drift acumulado vs. ground truth do simulador: posição e orientação a cada scan, erro final
      (m e % da distância percorrida), ATE (RMSE de posição) e RPE (erro por par).

Saídas: outputs/ex2a_mapa_icp.png, outputs/ex2a_registro_par.png, outputs/ex2a_drift.png,
outputs/ex2a_scans.npz (scans + poses, usado pelo Ex. 2B), logs/ex2a.txt.
Uso: python ex2a.py
"""
try:  # o open3d precisa ser importado antes de outras libs com DLLs próprias no Windows
    import open3d as o3d
except Exception:      # pragma: no cover
    o3d = None
import os
import time

import numpy as np
from scipy.spatial import cKDTree

import lidar_sim as L
from common import OUT, Tee, table

N_SCANS = 50
SEED = 7


# =============================================================================================== ICP
def normais_2d(P, k=6):
    """Normal de cada ponto pela PCA dos k vizinhos (autovetor do menor autovalor)."""
    tree = cKDTree(P)
    _, idx = tree.query(P, k)
    nb = P[idx] - P[idx].mean(axis=1, keepdims=True)
    C = np.einsum("nki,nkj->nij", nb, nb)
    w, v = np.linalg.eigh(C)
    return v[:, :, 0], tree


def kabsch(S, D):
    """Melhor (R, t) que leva S em D no sentido de mínimos quadrados (SVD)."""
    cs, cd = S.mean(0), D.mean(0)
    H = (S - cs).T @ (D - cd)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = R, cd - R @ cs
    return M


def icp(src, dst, T0=None, metodo="p2l", max_iter=60, tol=1e-7, dst_cache=None):
    """Registra src (scan k+1, no seu referencial) em dst (scan k). Devolve M = T_k^-1 · T_k+1 e info."""
    if dst_cache is None:
        normals, tree = normais_2d(dst)
    else:
        normals, tree = dst_cache
    M = np.eye(3) if T0 is None else T0.copy()
    thr0, it = 2.0, 0
    for it in range(1, max_iter + 1):
        S = L.apply(M, src)
        d, j = tree.query(S)
        thr = max(0.25, 3 * np.median(d)) if it > 3 else thr0
        keep = d < thr
        if keep.sum() < 10:
            break
        if metodo == "p2p":
            dM = kabsch(S[keep], dst[j[keep]])
            M = dM @ M
            step = np.linalg.norm(dM[:2, 2]) + abs(np.arctan2(dM[1, 0], dM[0, 0]))
        else:
            s, q, n = S[keep], dst[j[keep]], normals[j[keep]]
            r = np.sum((s - q) * n, axis=1)                       # distância ponto-reta (com sinal)
            J = np.c_[n[:, 0], n[:, 1], n[:, 0] * -s[:, 1] + n[:, 1] * s[:, 0]]
            w = 1.0 / np.maximum(1.0, np.abs(r) / 0.1)              # peso de Huber (δ = 0,1 m)
            Hm = J.T @ (J * w[:, None])
            g = J.T @ (w * r)
            dx = -np.linalg.solve(Hm + 1e-9 * np.eye(3), g)
            M = L.T(*dx) @ M
            step = np.linalg.norm(dx)
        if step < tol:
            break
    S = L.apply(M, src)
    d, _ = tree.query(S)
    inl = d < 0.25
    return M, dict(iters=it, rmse=float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else np.nan,
                   inliers=float(inl.mean()))


def icp_open3d(src, dst, T0, metodo, dst_normals):
    """Mesmo registro com o open3d (pontos levantados para z = 0); resultado projetado em SE(2)."""
    def pc(P, nrm=None):
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.c_[P, np.zeros(len(P))]))
        if nrm is not None:
            c.normals = o3d.utility.Vector3dVector(np.c_[nrm, np.zeros(len(nrm))])
        return c
    T4 = np.eye(4)
    T4[:2, :2], T4[:2, 3] = T0[:2, :2], T0[:2, 2]
    est = (o3d.pipelines.registration.TransformationEstimationPointToPoint() if metodo == "p2p"
           else o3d.pipelines.registration.TransformationEstimationPointToPlane())
    # dois estágios (grosso 2,0 m -> fino 0,3 m), equivalentes ao limiar decrescente da versão numpy:
    # com um limiar único de 0,5 m o 1º par (chute = identidade, 2,4 m de deslocamento) não converge
    for dmax, iters in ((2.0, 20), (0.3, 60)):
        r = o3d.pipelines.registration.registration_icp(
            pc(src), pc(dst, dst_normals), dmax, T4, est,
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters))
        T4 = r.transformation
    R = T4
    return L.T(R[0, 3], R[1, 3], np.arctan2(R[1, 0], R[0, 0]))


# ======================================================================================= odometria
def odometria(scans, metodo, usar_o3d=False):
    """Acumula os registros scan-a-scan. Devolve poses (N, 3) no referencial do mundo (ancoradas na pose
    inicial verdadeira, como se o mapa começasse onde o veículo está), incrementos e tempos."""
    poses = [np.eye(3)]
    incs, tempos, infos = [], [], []
    M_prev = np.eye(3)
    for k in range(len(scans) - 1):
        dst, src = scans[k], scans[k + 1]
        cache = normais_2d(dst)
        t0 = time.perf_counter()
        if usar_o3d:
            M = icp_open3d(src, dst, M_prev, metodo, cache[0])
            info = {}
        else:
            M, info = icp(src, dst, T0=M_prev, metodo=metodo, dst_cache=cache)
        tempos.append((time.perf_counter() - t0) * 1e3)
        poses.append(poses[-1] @ M)
        incs.append(L.pose_of(M))
        infos.append(info)
        M_prev = M                                   # chute inicial do próximo par: velocidade constante
    return np.array([L.pose_of(P) for P in poses]), np.array(incs), np.array(tempos), infos


def ancorar(poses_rel, pose0):
    """Leva poses relativas ao 1º scan para o mundo (pose inicial conhecida)."""
    T0 = L.T(*pose0)
    return np.array([L.pose_of(T0 @ L.T(*p)) for p in poses_rel])


def erros(est, gt):
    e_pos = np.linalg.norm(est[:, :2] - gt[:, :2], axis=1)
    e_th = np.degrees(np.abs(L.wrap(est[:, 2] - gt[:, 2])))
    return e_pos, e_th


def rpe(incs, gt):
    """Erro relativo por par: incremento estimado x incremento verdadeiro."""
    et, er = [], []
    for k, u in enumerate(incs):
        g = L.pose_of(L.T_inv(L.T(*gt[k])) @ L.T(*gt[k + 1]))
        et.append(np.linalg.norm(u[:2] - g[:2]))
        er.append(abs(np.degrees(L.wrap(u[2] - g[2]))))
    return np.array(et), np.array(er)


# ========================================================================================== figuras
def plot_mapa(polys, gt, est, scans, path, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 7.6))
    for P in polys:
        Q = np.vstack([P, P[:1]])
        ax.plot(Q[:, 0], Q[:, 1], color="0.75", lw=2.5, zorder=1)
    pts = np.vstack([L.apply(L.T(*p), s) for p, s in zip(est, scans)])
    ax.scatter(pts[:, 0], pts[:, 1], s=0.6, c="#1f77b4", alpha=0.5, zorder=2,
               label=f"mapa acumulado pelo ICP ({len(pts)} pontos, {len(scans)} scans)")
    ax.plot(gt[:, 0], gt[:, 1], "-", color="k", lw=1.8, zorder=3, label="trajeto ground truth")
    ax.plot(est[:, 0], est[:, 1], "o-", color="#d62728", ms=3, lw=1.4, zorder=4, label="trajeto estimado (ICP)")
    ax.plot(*gt[0, :2], "g*", ms=14, zorder=5, label="início")
    ax.set_aspect("equal")
    ax.set_xlim(-2, 62)
    ax.set_ylim(-2, 42)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(titulo)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_par(src, dst, M0, M, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, Mx, tt in ((axs[0], M0, "antes do ICP (chute inicial = incremento anterior)"),
                       (axs[1], M, "depois do ICP ponto-a-linha")):
        S = L.apply(Mx, src)
        ax.scatter(dst[:, 0], dst[:, 1], s=4, c="k", label="scan k (referência)")
        ax.scatter(S[:, 0], S[:, 1], s=4, c="#d62728", label="scan k+1 transformado")
        ax.set_aspect("equal")
        ax.set_title(tt, fontsize=10)
        ax.set_xlim(-25, 25)
        ax.set_ylim(-15, 25)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_drift(res, dist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for nome, (ep, eth, c) in res.items():
        axs[0].plot(dist, ep, "-o", ms=2.5, color=c, label=nome)
        axs[1].plot(dist, eth, "-o", ms=2.5, color=c, label=nome)
    axs[0].set_ylabel("erro de posição acumulado (m)")
    axs[1].set_ylabel("erro de orientação acumulado (°)")
    for ax in axs:
        ax.set_xlabel("distância percorrida (m)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Drift da odometria por ICP vs. ground truth do simulador (50 scans)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    tee = Tee("ex2a")
    A, B, polys, cantos = L.mundo()
    gt, Ltot = L.trajetoria(N_SCANS)
    rng = np.random.default_rng(SEED)
    ranges, scans = [], []
    t0 = time.perf_counter()
    for p in gt:
        ang, r = L.raycast(p, A, B, rng=rng)
        ranges.append(r)
        scans.append(L.scan_to_points(ang, r))
    print(f"LiDAR 2D simulado: {N_SCANS} scans x {L.N_RAYS} raios (VLP-16, anel 0°), σ = {L.SIGMA} m, alcance "
          f"{L.MAX_RANGE:.0f} m - {(time.perf_counter() - t0) * 1e3 / N_SCANS:.1f} ms/scan de ray casting")
    print(f"cenário: estacionamento subterrâneo 60 x 40 m, {len(A)} segmentos; circuito de {Ltot:.0f} m, "
          f"{N_SCANS} poses ({np.mean(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1)):.2f} m entre scans)")
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]

    variantes = [("ICP ponto-a-linha (numpy)", "p2l", False, "#d62728"),
                 ("ICP ponto-a-ponto (numpy)", "p2p", False, "#ff7f0e")]
    if o3d is not None:
        variantes += [("open3d ponto-a-plano", "p2l", True, "#9467bd"),
                      ("open3d ponto-a-ponto", "p2p", True, "#8c564b")]
    res, linhas, guardado = {}, [], {}
    for nome, met, uo3d, cor in variantes:
        rel, incs, tempos, infos = odometria(scans, met, uo3d)
        est = ancorar(rel, gt[0])
        ep, eth = erros(est, gt)
        et, er = rpe(incs, gt)
        res[nome] = (ep, eth, cor)
        it = np.mean([i["iters"] for i in infos]) if infos and infos[0] else np.nan
        linhas.append([nome, ep[-1], 100 * ep[-1] / dist[-1], eth[-1], np.sqrt(np.mean(ep ** 2)), ep.max(),
                       np.sqrt(np.mean(et ** 2)) * 100, np.sqrt(np.mean(er ** 2)), np.mean(tempos), it])
        guardado[met + ("_o3d" if uo3d else "")] = (est, incs)
    print("\nErro de drift acumulado (comparação com o ground truth do simulador)")
    table(["método", "erro final (m)", "drift (% da dist.)", "erro final θ (°)", "ATE RMSE (m)",
           "erro máx (m)", "RPE trans. (cm/par)", "RPE rot. (°/par)", "ms/par", "iterações"], linhas,
          [None, "{:.3f}", "{:.2f}", "{:.2f}", "{:.3f}", "{:.3f}", "{:.2f}", "{:.3f}", "{:.1f}", "{:.1f}"])

    est, incs = guardado["p2l"]
    ep, eth = erros(est, gt)
    print(f"\nICP ponto-a-linha (usado como odometria no Ex. 2B): distância percorrida {dist[-1]:.1f} m, "
          f"erro de posição no último scan {ep[-1]:.3f} m ({100 * ep[-1] / dist[-1]:.2f} %), "
          f"erro de orientação {eth[-1]:.2f}°")
    print("erro de posição a cada 10 scans (m): " +
          ", ".join(f"scan {k}: {ep[k]:.3f}" for k in range(0, N_SCANS, 10)) + f", scan {N_SCANS - 1}: {ep[-1]:.3f}")

    plot_mapa(polys, gt, est, scans, os.path.join(OUT, "ex2a_mapa_icp.png"),
              f"Ex. 2A - mapa 2D acumulado e trajeto por ICP ponto-a-linha (erro final {ep[-1]:.2f} m, "
              f"{100 * ep[-1] / dist[-1]:.2f} % de {dist[-1]:.0f} m)")
    k = 3   # par em curva para ilustrar o registro
    M_prev = L.T(*guardado["p2l"][1][k - 1])
    M, _ = icp(scans[k + 1], scans[k], T0=M_prev)
    plot_par(scans[k + 1], scans[k], M_prev, M, os.path.join(OUT, "ex2a_registro_par.png"))
    plot_drift(res, dist, os.path.join(OUT, "ex2a_drift.png"))
    np.savez_compressed(os.path.join(OUT, "ex2a_scans.npz"), ranges=np.array(ranges), angles=ang, gt=gt,
                        icp_poses=est, icp_incs=incs, cantos=cantos, seed=SEED)
    print("\nfiguras: outputs/ex2a_mapa_icp.png, outputs/ex2a_registro_par.png, outputs/ex2a_drift.png | "
          "dados: outputs/ex2a_scans.npz")
    tee.close()
