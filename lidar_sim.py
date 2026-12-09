"""Simulador de LiDAR 2D (numpy) usado nos Ex. 2A e 2B.

Cenário: ESTACIONAMENTO SUBTERRÂNEO 60 m x 40 m (ambiente típico sem GPS): paredes externas, um bloco
central (rampa/núcleo de elevadores) e 24 pilares de 0,8 m x 0,8 m ao longo dos corredores, além de alguns
carros estacionados. Todos os obstáculos são polígonos -> lista de segmentos.

Sensor: anel horizontal de um Velodyne VLP-16 (o canal de elevação 0°) com 360 raios (1° de resolução
azimutal), alcance máximo de 100 m (especificação do VLP-16) e RUÍDO GAUSSIANO σ = 0,05 m na distância.
A trajetória de referência (ground truth) é um circuito fechado pelos corredores (~120 m), amostrado em
50 poses (um scan a cada ~2,4 m, como num LiDAR a 10 Hz usando 1 scan-chave por segundo a ~9 km/h).
"""
import numpy as np

SIGMA = 0.05          # m - ruído de distância
N_RAYS = 360
MAX_RANGE = 100.0     # m (VLP-16)


def _rect(cx, cy, w, h):
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def mundo():
    """Devolve (segmentos A, B, polígonos, cantos ground truth)."""
    polys = [np.array([[0, 0], [60, 0], [60, 40], [0, 40]], float)]      # paredes externas
    polys.append(_rect(30, 20, 28, 6))                                  # bloco central
    for x in (12, 20, 28, 36, 44):                                       # pilares junto às paredes
        polys += [_rect(x, 4.5, 0.8, 0.8), _rect(x, 35.5, 0.8, 0.8)]
    for x in (16, 24, 32, 40):                                           # pilares junto ao bloco central
        polys += [_rect(x, 13.6, 0.8, 0.8), _rect(x, 26.4, 0.8, 0.8)]
    for y in (14, 20, 26):                                               # pilares dos corredores laterais
        polys += [_rect(4.5, y, 0.8, 0.8), _rect(55.5, y, 0.8, 0.8)]
    polys += [_rect(7.5, 2.8, 1.9, 4.6), _rect(50.0, 37.2, 1.9, 4.6),     # carros estacionados (4,6 x 1,9 m)
              _rect(57.5, 33.0, 4.6, 1.9)]
    A, B = [], []
    for P in polys:
        for i in range(len(P)):
            A.append(P[i])
            B.append(P[(i + 1) % len(P)])
    cantos = np.vstack(polys)
    return np.array(A, float), np.array(B, float), polys, cantos


def trajetoria(n=50, seed=0):
    """Circuito fechado (retângulo de cantos arredondados) pelos corredores; poses (x, y, θ)."""
    x0, x1, y0, y1, r = 9.0, 51.0, 9.0, 31.0, 5.0
    pts = []
    # contorno anti-horário com arcos de raio r nos cantos, amostrado densamente
    def arco(cx, cy, a0, a1):
        a = np.linspace(a0, a1, 40)
        return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]
    pts.append(np.c_[np.linspace(x0 + r, x1 - r, 200), np.full(200, y0)])
    pts.append(arco(x1 - r, y0 + r, -np.pi / 2, 0))
    pts.append(np.c_[np.full(200, x1), np.linspace(y0 + r, y1 - r, 200)])
    pts.append(arco(x1 - r, y1 - r, 0, np.pi / 2))
    pts.append(np.c_[np.linspace(x1 - r, x0 + r, 200), np.full(200, y1)])
    pts.append(arco(x0 + r, y1 - r, np.pi / 2, np.pi))
    pts.append(np.c_[np.full(200, x0), np.linspace(y1 - r, y0 + r, 200)])
    pts.append(arco(x0 + r, y0 + r, np.pi, 1.5 * np.pi))
    P = np.vstack(pts)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    L = s[-1]
    # 50 poses, espaçamento ligeiramente irregular (velocidade variável), começando no meio do corredor de baixo
    rng = np.random.default_rng(seed)
    ds = np.full(n - 1, L * 0.985 / (n - 1)) * rng.uniform(0.85, 1.15, n - 1)
    ds *= L * 0.985 / ds.sum()          # termina um pouco antes do ponto inicial (quase fecha o laço)
    sq = (np.r_[0, np.cumsum(ds)] + 0.3 * L) % L
    x = np.interp(sq, s, P[:, 0])
    y = np.interp(sq, s, P[:, 1])
    tang = np.gradient(P, axis=0)
    th = np.arctan2(np.interp(sq, s, tang[:, 1]), np.interp(sq, s, tang[:, 0]))
    # pequeno desvio lateral (o veículo não anda exatamente no eixo do corredor)
    lat = 0.4 * np.sin(np.linspace(0, 6 * np.pi, n))
    x, y = x - lat * np.sin(th), y + lat * np.cos(th)
    return np.c_[x, y, th], L


def raycast(pose, A, B, n_rays=N_RAYS, max_range=MAX_RANGE, sigma=SIGMA, rng=None):
    """Distâncias de n_rays raios (ângulos no referencial do sensor, 0..359°) com ruído gaussiano.
    Interseção raio-segmento vetorizada: o + t·d = A + u·(B - A)."""
    x, y, th = pose
    ang = np.deg2rad(np.arange(n_rays) * 360.0 / n_rays)
    d = np.c_[np.cos(ang + th), np.sin(ang + th)]            # (M, 2) no mundo
    e = B - A                                                 # (N, 2)
    ao = A - np.array([x, y])                                 # (N, 2)
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    den = cross(d[:, None, :], e[None, :, :])                 # (M, N)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(ao[None, :, :], e[None, :, :]) / den
        u = cross(ao[None, :, :], d[:, None, :]) / den
    ok = (np.abs(den) > 1e-12) & (t > 1e-6) & (u >= 0) & (u <= 1)
    t = np.where(ok, t, np.inf).min(axis=1)
    r = t.copy()
    hit = np.isfinite(r) & (r <= max_range)
    if rng is not None and sigma > 0:
        r[hit] += rng.normal(0, sigma, hit.sum())
    r[~hit] = np.nan
    return ang, r


def scan_to_points(ang, r):
    ok = np.isfinite(r)
    return np.c_[r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok])]


# ------------------------------------------------------------------------------- transformações SE(2)
def T(x, y, th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def T_inv(M):
    R, t = M[:2, :2], M[:2, 2]
    out = np.eye(3)
    out[:2, :2] = R.T
    out[:2, 2] = -R.T @ t
    return out


def pose_of(M):
    return np.array([M[0, 2], M[1, 2], np.arctan2(M[1, 0], M[0, 0])])


def apply(M, P):
    return P @ M[:2, :2].T + M[:2, 2]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
