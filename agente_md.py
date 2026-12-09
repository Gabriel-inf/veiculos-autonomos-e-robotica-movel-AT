"""Agente autônomo MODULAR para o MetaDrive: percepção -> planejamento -> execução (Ex. 1B e Ex. 4A).

PERCEPÇÃO (só câmera frontal 1280x720; nenhum dado privilegiado do simulador entra na decisão, exceto o
radar de ponto cego e o mapa - ver abaixo)
  * faixas:   detector do TP1 Q3 (tp1_lane.LaneDetector: BEV + HLS/Sobel + janelas deslizantes + polyfit)
              -> desvio lateral, polinômios das linhas e centro da faixa a qualquer distância à frente;
  * objetos:  YOLOv8n (TP2 Q4, pesos COCO) -> veículos e pedestres; a distância de cada objeto vem da
              HOMOGRAFIA do solo (o ponto de contato da caixa com o chão, centro da borda inferior, levado à
              BEV métrica) e a faixa do objeto vem da comparação com os polinômios das linhas na mesma
              distância (funciona em curva). Gap e velocidade relativa do líder filtrados por um filtro α-β;
  * fluxo:    Shi-Tomasi + Lucas-Kanade piramidal com verificação ida-e-volta na BEV (TP2 Q3b): o solo
              "anda" para trás com -v, então a mediana do deslocamento longitudinal x m/px / dt = velocidade
              do ego (odometria visual; cantos sobre veículos detectados pelo YOLO são excluídos). A
              velocidade usada pela FSM e pelo ACC é essa estimativa (filtrada), com VOTAÇÃO de plausibilidade
              contra o hodômetro (sensor de roda, presente em todo carro): se divergem mais que
              max(1,5 m/s, 15 %) - fluxo falha em guinadas fortes e com a BEV ocupada - usa-se o hodômetro
              naquele step (redundância 2-de-2, como em ADAS reais);
  * ponto cego (BSM): radar traseiro-lateral simulado a partir das posições do simulador (alcance 30 m,
              ruído 0,3 m) - a câmera frontal não vê o que vem por trás, e todo carro com troca de faixa
              automática tem esse radar. O mapa (HD map) informa se existe faixa à esquerda/direita e a
              geometria das curvas à frente (usada só no PLANEJAMENTO: proibir troca de faixa antes de curva
              e planejar a velocidade de curva; o controle lateral usa apenas a câmera).
PLANEJAMENTO
  * FSM do Ex. 1 (fsm.py): SEGUIR_FAIXA / ULTRAPASSAR / FREAR_EMERGENCIA / PARADO a partir do gap e da
    velocidade relativa ao líder (YOLO), dos gaps nas faixas adjacentes (YOLO + BSM) e de pedestres no
    corredor do ego (YOLO);
  * trajetória de mudança de faixa: spline quíntica do TP3 Q4b (tp3_componentes.LaneChangeSpline),
    L = max(25 m, v x 4 s), sobre o centro da faixa de ORIGEM (o desvio medido é "desembrulhado" quando o
    detector troca de faixa no meio da manobra).
  * velocidade de curva planejada pelo HD map (a_lat <= 3 m/s², frenagem de 2 m/s² até a curva) e
    proibição de troca de faixa quando há curva dentro do comprimento da manobra.
EXECUÇÃO
  * PID do TP3 Q4a (tp3_componentes.PID): lateral sobre o erro lateral a 12 m à frente (centro da faixa
    + referência da spline, que já embute o erro de orientação) + feedforward da curvatura NA POSIÇÃO DO
    CARRO (κ medida na BEV, atrasada de 14 m pelo hodômetro - preview), e longitudinal ACC (velocidade e
    distância, arbitrados por mínimo) -> ação [esterçamento, acelerador/freio] do MetaDrive.
"""
import time
from collections import deque

import cv2
import numpy as np

from fsm import FREAR, PARADO, SEGUIR, ULTRAPASSAR, CORES_BGR, Entradas, FSMConducao, Params
from md_utils import D_NEAR, LANE_W, XM_PER_PX, YM_PER_PX, detector_for
from tp1_lane import BEV_H, BEV_W
from tp3_componentes import PID, LaneChangeSpline

DT = 0.1                       # step do MetaDrive (physics 0,02 s x decision_repeat 5)
EGO_HALF_LEN = 2.26            # m (DefaultVehicle 4,515 m)
VEICULOS = {"car", "truck", "bus", "motorcycle", "bicycle"}
PEDESTRES = {"person"}
LOOK = 12.0                    # m - distância de visada do controle lateral (dentro da BEV de 8-24 m)
WHEELBASE = 2.469              # m (DefaultVehicle: 1,052 + 1,417)
MAX_STEER = np.deg2rad(40.0)   # rad - ação de esterçamento ±1 = ±40° no MetaDrive
A_LAT_MAX = 3.0                # m/s² - aceleração lateral máxima em curva (limita a velocidade de referência)
A_DEC_CURVA = 2.0              # m/s² - desaceleração de conforto para chegar à velocidade da curva do mapa
D_PREVIEW = 14.0               # m - a curvatura medida na BEV (8-24 m à frente) só vale na posição do carro
ALVO_MAX = 1.2                 # m - saturação da referência lateral fora de manobra (ver AgenteModular.passo)
                               #     depois que ele percorre ~14 m (centro da janela) - ver AgenteModular.passo
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


# ============================================================================================ PERCEPÇÃO
class AlphaBeta:
    """Filtro α-β (Kalman de regime permanente) para distância e velocidade relativa do líder."""

    def __init__(self, a=0.35, b=0.06):
        self.a, self.b = a, b
        self.x, self.v = None, 0.0

    def reset(self):
        self.x, self.v = None, 0.0

    def update(self, z, dt=DT):
        if self.x is None:
            self.x, self.v = z, 0.0
            return self.x, self.v
        xp = self.x + self.v * dt
        r = z - xp
        self.x = xp + self.a * r
        self.v = self.v + self.b * r / dt
        return self.x, self.v


class Percepcao:
    def __init__(self, env, yolo=None, imgsz=640, device="cpu", width=1280, height=720):
        self.det = detector_for(env, width, height)
        self.M = self.det.M
        self.yolo, self.imgsz, self.device = yolo, imgsz, device
        self.prev_bev = None
        self.v_flow = None
        self.n_falha_fluxo = 0
        self.lead = AlphaBeta()
        self.lead_d = None

    # ---- faixas (TP1)
    def centro_faixa(self, fits, d):
        """Posição lateral (m, + = esquerda do eixo do ego) do centro da faixa detectada a d m à frente."""
        fl, fr = fits
        y = BEV_H - 1 - (d - D_NEAR) / YM_PER_PX
        y0 = float(np.clip(y, 0, BEV_H - 1))
        xc = lambda f: np.polyval(f, y0) + np.polyval(np.polyder(f), y0) * (y - y0)   # extrapolação tangente
        x = (xc(fl) + xc(fr)) / 2
        return (BEV_W / 2 - x) * XM_PER_PX

    @staticmethod
    def curvatura(fits):
        """Curvatura da faixa (1/m, + = curva para a esquerda) a partir do termo quadrático dos polinômios
        x(y) da BEV: lat(d) = (W/2 - x)*xm, y = y0 - d/ym  ->  d²lat/dd² = -2A xm/ym² (média das 2 linhas)."""
        A = (fits[0][0] + fits[1][0]) / 2
        return float(np.clip(-2 * A * XM_PER_PX / YM_PER_PX ** 2, -1 / 20, 1 / 20))

    # ---- objetos (YOLO + homografia do solo)
    def detectar(self, frame):
        """Inferência do YOLOv8n: caixas (xyxy), confianças e classes."""
        if self.yolo is None:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
        r = self.yolo.predict(frame, imgsz=self.imgsz, conf=0.3, verbose=False, device=self.device)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)

    def objetos(self, frame, det, fits):
        """Distância (homografia do solo) e faixa (polinômios das linhas) de cada veículo/pedestre."""
        B, C, K = det
        out = []
        if len(B) == 0:
            return out
        pts = np.float32([[(x1 + x2) / 2, y2] for x1, y1, x2, y2 in B] + [[x1, y2] for x1, y1, x2, y2 in B] +
                         [[x2, y2] for x1, y1, x2, y2 in B]).reshape(-1, 1, 2)
        bev = cv2.perspectiveTransform(pts, self.M).reshape(3, -1, 2)
        for i, ((x1, y1, x2, y2), c, k) in enumerate(zip(B, C, K)):
            name = self.yolo.names[k]
            if name not in VEICULOS and name not in PEDESTRES:
                continue
            xb, yb = bev[0, i]
            d = D_NEAR + (BEV_H - 1 - yb) * YM_PER_PX               # distância ao centro do ego (m)
            if not 0 < d < 120 or y2 < frame.shape[0] * 0.45:        # acima do horizonte: inválido
                continue
            lat = (BEV_W / 2 - xb) * XM_PER_PX                      # m, + = esquerda do eixo do ego
            lat_l = (BEV_W / 2 - bev[1, i, 0]) * XM_PER_PX
            lat_r = (BEV_W / 2 - bev[2, i, 0]) * XM_PER_PX
            c_f = self.centro_faixa(fits, d) if fits is not None else 0.0
            yl = lat - c_f                                          # relativo ao centro da faixa do ego
            out.append(dict(cls=name, conf=float(c), box=(int(x1), int(y1), int(x2), int(y2)), d=float(d),
                            lat=float(lat), y_faixa=float(yl), faixa=int(np.round(yl / LANE_W)),
                            span=(float(lat_r - c_f), float(lat_l - c_f)),
                            pedestre=name in PEDESTRES))
        return out

    # ---- fluxo óptico na BEV (TP2 Q3b)
    def fluxo(self, bev, veic_bev=None):
        """veic_bev: máscara (BEV) dos veículos detectados pelo YOLO - cantos sobre um carro que se move
        em relação ao solo enviesariam a mediana, então só se rastreiam cantos do SOLO."""
        g = cv2.cvtColor(cv2.resize(bev, (BEV_W // 2, BEV_H // 2)), cv2.COLOR_BGR2GRAY)
        v = None
        if self.prev_bev is not None:
            m = None
            if veic_bev is not None:
                m = np.uint8(cv2.resize(np.uint8(~veic_bev), (BEV_W // 2, BEV_H // 2),
                                        interpolation=cv2.INTER_NEAREST) * 255)
            p0 = cv2.goodFeaturesToTrack(self.prev_bev, maxCorners=200, qualityLevel=0.001, minDistance=5, blockSize=3,
                                         mask=m)
            if p0 is not None and len(p0) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_bev, g, p0, None, **LK)
                p0r, st2, _ = cv2.calcOpticalFlowPyrLK(g, self.prev_bev, p1, None, **LK)
                fb = np.linalg.norm(p0 - p0r, axis=2).ravel()
                ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
                if ok.sum() >= 5:
                    dy = (p1[ok][:, 0, 1] - p0[ok][:, 0, 1]) * (2 * YM_PER_PX)
                    v = float(np.median(dy) / DT)
        self.prev_bev = g
        valido = v is not None and -1 < v < 45 and (self.v_flow is None or abs(v - self.v_flow) < 4.0)
        if valido:
            if self.v_flow is not None:          # limite físico: |dv| <= 0,8 m/s por step (8 m/s²)
                v = float(np.clip(v, self.v_flow - 0.8, self.v_flow + 0.8))
            self.v_flow = v if self.v_flow is None else 0.6 * self.v_flow + 0.4 * v
            self.n_falha_fluxo = 0
        else:                    # sem medida (poucos cantos, veículo cobrindo a BEV) ou salto > 4 m/s
            self.n_falha_fluxo += 1
            if self.n_falha_fluxo >= 3:          # 0,3 s sem fluxo -> estimativa velha: cai para o hodômetro
                self.v_flow = None
        return v if valido else None

    def predizer(self, v, steer):
        """Predição do rastreador de faixas pelo movimento do ego desde o último quadro (ação anterior)."""
        self.det.predizer(v, steer, DT, WHEELBASE, MAX_STEER)

    def processar(self, frame):
        t = {}
        t0 = time.perf_counter()
        det = self.detectar(frame)
        t["yolo"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        # caixas de VEÍCULOS E PEDESTRES são apagadas da máscara de faixas: na BEV o corpo de um pedestre vira um
        # traço longo e quase vertical que passa no Sobel-X como "linha de faixa" - com só os veículos apagados,
        # o rastreador agarrava o pedestre que atravessava e o carro seguia uma faixa falsa cruzando a pista
        obst = [b for b, k in zip(det[0], det[2]) if self.yolo.names[k] in VEICULOS | PEDESTRES] if self.yolo else []
        res = self.det.process(frame, caixas=obst)       # faixas, sem os pixels de veículos/pedestres detectados
        t["faixas"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        objs = self.objetos(frame, det, res.get("fits"))
        t["yolo"] += (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        v_inst = self.fluxo(res["bev"], res.get("veic_bev"))
        t["fluxo"] = (time.perf_counter() - t0) * 1e3
        return res, objs, v_inst, t


# ======================================================================================== PLANEJAMENTO
class Planejador:
    def __init__(self, p: Params, log=print):
        self.p = p
        self.fsm = FSMConducao(p, log=log)
        self.spline = None
        self.s_lc = 0.0
        self.off_alvo = 0.0          # deslocamento lateral total da manobra (m, + = esquerda)
        self.c_orig = None           # centro da faixa de ORIGEM a LOOK m (m, + = esquerda), desembrulhado
        self.n_rej = 0

    def desembrulhar(self, c_det):
        """O detector trava na faixa sob o veículo; ao cruzar a linha o centro detectado salta ±3,5 m.
        Mantém a referência contínua escolhendo o múltiplo de LANE_W mais próximo da estimativa anterior."""
        if self.c_orig is None:
            self.c_orig = c_det
            return self.c_orig
        cands = [c_det + m * LANE_W for m in (-1, 0, 1)]
        c = min(cands, key=lambda c_: abs(c_ - self.c_orig))
        # salto que não é múltiplo de uma largura de faixa: medição espúria -> mantém a referência anterior
        # (no máximo 5 steps seguidos; a 12,5 m/s o centro a 12 m muda < 0,15 m/step mesmo na entrada da curva)
        if abs(c - self.c_orig) > 0.8 and self.n_rej < 5:
            self.n_rej += 1
            return self.c_orig
        self.n_rej = 0
        self.c_orig = c
        return self.c_orig

    def entradas(self, t, v, objs, lead_ab, bsm, faixas_existem, kappa=0.0, curva_mapa=False):
        """Monta as entradas da FSM a partir das detecções.
        Mudança de faixa só em trecho de raio grande (|κ| <= 1/100 m, como as funções de troca de faixa
        da UNECE R79/R157): numa curva de R = 28 m o centro da faixa já está 2,6 m deslocado a 12 m e,
        somado aos 3,5 m da manobra, as linhas saem da BEV - o rastreador perde a faixa no meio da manobra.
        curva_mapa: o HD map indica curva dentro do comprimento da manobra (a câmera só vê 24 m à frente e
        a curvatura medida ainda é ~0 quando a curva começa logo depois da BEV)."""
        lead = [o for o in objs if not o["pedestre"] and o["span"][0] < 1.3 and o["span"][1] > -1.3]
        if self.spline is not None:      # durante a manobra o corredor inclui a faixa-alvo
            alvo = [o for o in objs if not o["pedestre"] and
                    abs(o["y_faixa"] - self.off_alvo) < 1.75 and o["d"] > EGO_HALF_LEN]
            lead += alvo
        gap, v_rel = np.inf, 0.0
        if lead:
            o = min(lead, key=lambda o_: o_["d"])
            g_meas = o["d"] - EGO_HALF_LEN
            if lead_ab.x is not None and abs(g_meas - lead_ab.x) > 6:     # líder mudou: reinicia o filtro
                lead_ab.reset()
            gap, v_rel = lead_ab.update(g_meas)
            if lead_ab.x is not None and abs(v_rel) > 15:
                v_rel = float(np.clip(v_rel, -15, 15))
        else:
            lead_ab.reset()
        ped = [o["d"] - EGO_HALF_LEN for o in objs if o["pedestre"] and o["span"][0] < 1.8 and o["span"][1] > -1.8]
        adj = {}
        for d_fsm, lado in ((-1, +1), (1, -1)):        # FSM: -1 = esquerda; nas detecções, faixa +1 = esquerda
            if not faixas_existem[d_fsm] or abs(kappa) > 1 / 100 or curva_mapa:
                adj[d_fsm] = None
                continue
            fr = [o["d"] - EGO_HALF_LEN for o in objs if not o["pedestre"] and o["faixa"] == lado]
            rg, rv = bsm[d_fsm]
            adj[d_fsm] = dict(front_gap=min(fr) if fr else np.inf, front_vrel=0.0, rear_gap=rg, rear_vrel=rv)
        return Entradas(t=t, v=v, gap=gap, v_rel=v_rel, adj=adj, obstaculo_gap=min(ped) if ped else np.inf)

    def passo(self, e: Entradas, c_det, v, kappa=0.0, arco=None):
        """Atualiza a FSM e devolve (estado, referência lateral a LOOK m).
        Seguindo o centro de uma faixa com curvatura κ(s), o centro a LOOK m à frente fica
        arco = ∫0^LOOK (LOOK - s)·κ(s) ds para dentro da curva (= LOOK²/2R em curva constante); esse arco é
        descontado da referência - senão o controlador "corta" a curva (puro seguimento do ponto a 12 m dá
        ~0,6-1 m de erro para dentro em R = 60 m). arco vem do perfil de curvatura do preview
        (AgenteModular.arco_ref); se None, usa a curvatura constante kappa (na posição do carro)."""
        c = self.desembrulhar(c_det)
        # manobra concluída? (spline percorrida e veículo perto do centro da faixa-alvo)
        if self.spline is not None:
            self.s_lc += v * DT
            e.manobra_concluida = self.spline.done(self.s_lc) and abs(c + self.off_alvo) < 0.4
            e.manobra_frac = self.s_lc / self.spline.L
        antes = self.fsm.estado
        estado = self.fsm.update(e)
        if estado == ULTRAPASSAR and antes != ULTRAPASSAR:
            self.off_alvo = -self.fsm.dir_manobra * LANE_W            # FSM -1 (esq.) -> +3,5 m
            self.spline = LaneChangeSpline(0.0, self.off_alvo, L=max(25.0, v * 4.0))
            self.s_lc = 0.0
        if antes == ULTRAPASSAR and estado != ULTRAPASSAR:
            if e.manobra_concluida:                                   # nova faixa vira a de origem
                self.c_orig = c + self.off_alvo
            self.spline, self.off_alvo = None, 0.0
        y_ref = self.spline.y(self.s_lc + LOOK) if self.spline is not None else 0.0
        arco = 0.5 * kappa * LOOK ** 2 if arco is None else arco
        alvo = self.c_orig + y_ref - arco                             # ponto-alvo lateral a LOOK m
        return estado, alvo


# ============================================================================================ EXECUÇÃO
class Controle:
    def __init__(self, p: Params):
        self.p = p
        self.pid_lat = PID(kp=0.085, ki=0.01, kd=0.02, dt=DT, out_min=-0.6, out_max=0.6, i_limit=5.0, tau_d=0.2)
        self.pid_v = PID(kp=0.25, ki=0.04, kd=0.0, dt=DT, out_min=-0.6, out_max=0.7, i_limit=8.0)
        self.pid_gap = PID(kp=0.06, ki=0.0, kd=0.18, dt=DT, out_min=-0.6, out_max=0.7)

    def acao(self, estado, alvo_lat, v, gap, v_rel, kappa=0.0, obst=np.inf, v_max=np.inf, kappa_vel=None):
        """kappa: curvatura da faixa NA POSIÇÃO DO CARRO (feedforward); kappa_vel: curvatura À FRENTE (BEV),
        usada para reduzir a velocidade antes da curva (se None, usa kappa)."""
        kappa_vel = kappa if kappa_vel is None else kappa_vel
        # PID sobre o erro lateral + alimentação direta (feedforward) da curvatura: δ = atan(L·κ) (bicicleta)
        steer = float(np.clip(self.pid_lat.step(alvo_lat) + np.arctan(WHEELBASE * kappa) / MAX_STEER, -1, 1))
        if estado == FREAR:
            acc = -1.0
        elif estado == PARADO:
            acc = -0.6
        else:
            # controle de velocidade em curva: a_lat = v²κ <= 3 m/s² (conforto; R = 28 m -> 33 km/h)
            # e v_max = velocidade de curva planejada pelo HD map (Planejamento, AgenteModular.v_max_mapa)
            v_ref = min(self.p.v_set, np.sqrt(A_LAT_MAX / max(abs(kappa_vel), 1e-4)), v_max)
            acc = self.pid_v.step(v_ref - v)
            if np.isfinite(gap):
                acc = min(acc, self.pid_gap.step(gap - (4.0 + 1.5 * v), d_error=v_rel))
            else:
                self.pid_gap.reset()
            if np.isfinite(obst):     # pedestre no corredor = "líder parado": aproximação suave até ~6 m
                v_lim = np.sqrt(max(0.0, 2 * 2.5 * (obst - 6.0)))        # perfil de 2,5 m/s² até parar a 6 m
                acc = min(acc, float(np.clip(0.5 * (v_lim - v), -1.0, 0.7)))
        return np.array([steer, acc], np.float32)


# ============================================================================================ AGENTE
class AgenteModular:
    def __init__(self, env, yolo, p: Params, log=print, imgsz=640, width=1280, height=720, usar_fluxo=True):
        self.env = env
        self.per = Percepcao(env, yolo, imgsz=imgsz, width=width, height=height)
        self.plan = Planejador(p, log=log)
        self.ctl = Controle(p)
        self.p = p
        self.usar_fluxo = usar_fluxo
        self.k = 0
        self.kappa = 0.0             # curvatura da faixa À FRENTE (BEV, 8-24 m), suavizada
        self.kappa_veh = 0.0         # curvatura na posição do carro (preview atrasado de D_PREVIEW m)
        self.s_odo = 0.0             # distância percorrida (hodômetro) - base do atraso em distância
        self.buf_kappa = deque()
        self.v_ant, self.steer_ant = 0.0, 0.0
        self.v_max = np.inf
        self.sem_faixa = False       # câmera sem faixa -> curvatura do HD map em malha aberta (ver passo)
        self.rng = np.random.default_rng(0)
        self.ultimo = {}

    def bsm(self):
        """Radar de ponto cego (traseiro-lateral), simulado a partir das posições do simulador."""
        ego = self.env.agent
        th = ego.heading_theta
        c, s = np.cos(th), np.sin(th)
        out = {-1: (np.inf, 0.0), 1: (np.inf, 0.0)}
        for v in self.env.engine.traffic_manager.vehicles:
            if v is ego:
                continue
            dx, dy = np.asarray(v.position) - np.asarray(ego.position)
            x, y = c * dx + s * dy, -s * dx + c * dy                  # x frente, y esquerda
            if not -30 < x < 3:
                continue
            for d_fsm, lado in ((-1, 1), (1, -1)):
                if abs(y - lado * LANE_W) < 1.9:
                    gap = max(0.0, -x - 2 * EGO_HALF_LEN) + self.rng.normal(0, 0.3)
                    if x > -2 * EGO_HALF_LEN:                         # lado a lado
                        gap = 0.0
                    vrel = float(np.dot(v.velocity, [c, s]) - ego.speed)
                    if gap < out[d_fsm][0]:
                        out[d_fsm] = (gap, vrel)
        return out

    def faixas_existem(self):
        """HD map: existe faixa à esquerda / à direita da faixa atual?"""
        ego = self.env.agent
        idx = ego.lane_index[-1]
        n = len(ego.navigation.current_ref_lanes)
        return {-1: idx > 0, 1: idx < n - 1}

    def arco_ref(self):
        """∫0^LOOK (LOOK - s)·κ(s) ds com κ(s) do buffer de preview (curvatura medida na BEV, indexada pela
        posição no hodômetro onde vai valer). Com só κ na posição do carro (κ·LOOK²/2), na ENTRADA da curva o
        ponto a 12 m já está deslocado para dentro e o carro ainda na reta: o controle virava cedo e cortava a
        curva ~1 m (semente 1, R = 24 m); na SAÍDA, o inverso. Em curva constante os dois são iguais."""
        s0, k0, arco = 0.0, self.kappa_veh, 0.0
        for p, k in self.buf_kappa:
            s1 = min(p - self.s_odo, LOOK)
            if s1 <= s0:
                continue
            arco += 0.5 * (k0 + k) * ((LOOK - s0) ** 2 - (LOOK - s1) ** 2) / 2   # κ médio no trecho [s0, s1]
            s0, k0 = s1, k
            if s0 >= LOOK:
                break
        return arco + k0 * (LOOK - s0) ** 2 / 2

    def kappa_mapa(self):
        """Curvatura (com sinal, + = esquerda, como a da câmera) da faixa do ego no HD map, na posição do carro."""
        from metadrive.component.lane.circular_lane import CircularLane
        lane = self.env.agent.lane
        return lane.direction / lane.radius if isinstance(lane, CircularLane) else 0.0

    def curvas_mapa(self, dist):
        """HD map: curvas (CircularLane) da rota nos próximos `dist` m, na faixa do ego -> [(distância até o
        início da curva, curvatura 1/R)]. Percorre o grafo de vias do mapa a partir do trecho atual somando os
        comprimentos (a câmera só enxerga 24 m à frente)."""
        from metadrive.component.lane.circular_lane import CircularLane
        ego = self.env.agent
        idx = ego.lane_index[-1]
        out = []
        if isinstance(ego.lane, CircularLane):
            out.append((0.0, 1.0 / ego.lane.radius))
        s, _ = ego.lane.local_coordinates(ego.position)
        resto = ego.lane.length - s
        nav = ego.navigation
        ck, g = nav.checkpoints, nav.map.road_network.graph
        i = nav._target_checkpoints_index[1]
        while resto < dist and i + 1 < len(ck):
            lanes = g[ck[i]][ck[i + 1]]
            lane = lanes[min(idx, len(lanes) - 1)]
            if isinstance(lane, CircularLane):
                out.append((resto, 1.0 / lane.radius))
            resto += lane.length
            i += 1
        return out

    def v_max_mapa(self, curvas):
        """Velocidade máxima permitida AGORA para chegar a cada curva do mapa com a_lat <= A_LAT_MAX, freando
        no máximo A_DEC_CURVA: v = sqrt(v_curva² + 2·a·d). Na faixa interna da curva mais fechada do mapa
        (R ~ 20 m) a linha interna sai da BEV e a curvatura vista pela câmera cai para ~1/3 da real; sem a
        velocidade planejada pelo mapa o carro entrava a 40 km/h (a_lat ~ 6 m/s²) e cortava a curva."""
        v = np.inf
        for d, k in curvas:
            v_c = np.sqrt(A_LAT_MAX / max(k, 1e-4))
            v = min(v, np.sqrt(v_c ** 2 + 2 * A_DEC_CURVA * d))
        return v

    def passo(self, frame):
        """Um ciclo completo percepção -> planejamento -> execução. Devolve ação e tempos (ms)."""
        t_all = time.perf_counter()
        if self.k > 0:
            self.per.predizer(self.v_ant, self.steer_ant)
        # re-ancoragem do rastreador de faixas só durante uma troca de faixa planejada (md_utils.LaneTracker)
        self.per.det.reancorar = self.plan.fsm.estado == ULTRAPASSAR
        res, objs, v_inst, tm = self.per.processar(frame)
        t0 = time.perf_counter()
        v_odo = float(self.env.agent.speed)          # sensor de velocidade das rodas (hodômetro)
        vf = self.per.v_flow
        if self.usar_fluxo and vf is not None and abs(vf - v_odo) <= max(1.5, 0.15 * v_odo):
            v, fonte_v = vf, "fluxo"
        else:
            v, fonte_v = v_odo, "hodometro"
        if res.get("fits") is not None:
            c_det = self.per.centro_faixa(res["fits"], LOOK)
            if res["ok"]:
                self.kappa = 0.7 * self.kappa + 0.3 * self.per.curvatura(res["fits"])
        else:
            c_det = self.plan.c_orig if self.plan.c_orig is not None else 0.0
        # HD map: curvas nos próximos 80 m -> (i) sem troca de faixa se a curva começa antes do fim da manobra
        # (spline de max(25 m, 4 s·v); na semente 1 o retorno à faixa de origem começava 10 m antes de uma curva
        # de R = 24 m) e (ii) velocidade máxima de curva planejada antes de a curva entrar na câmera
        curvas = self.curvas_mapa(80.0)
        curva = any(d < max(25.0, 4.0 * v) + 15.0 for d, _ in curvas)
        self.v_max = self.v_max_mapa(curvas)
        # PREVIEW DE CURVATURA: a κ medida agora descreve a faixa 8-24 m à frente. Aplicá-la de imediato no
        # feedforward e na correção do arco fazia o carro virar ainda na RETA, antes da curva, e "cortar" para
        # dentro (na faixa interna da curva de R = 20 m da semente 1 isso cruzava a linha amarela). A κ entra
        # num buffer indexado pela distância percorrida e só é aplicada quando o carro chega ao ponto medido.
        self.s_odo += v * DT
        if res.get("fits") is not None and res["ok"]:
            self.buf_kappa.append((self.s_odo + D_PREVIEW, self.kappa))
        while self.buf_kappa and self.buf_kappa[0][0] <= self.s_odo:
            self.kappa_veh = self.buf_kappa.popleft()[1]
        e = self.plan.entradas(self.k * DT, v, objs, self.per.lead, self.bsm(), self.faixas_existem(), self.kappa,
                               curva_mapa=curva)
        estado, alvo = self.plan.passo(e, c_det, v, self.kappa_veh, arco=self.arco_ref())
        # DEGRADAÇÃO GRACIOSA: sem faixa válida da câmera, a referência vem do polinômio PREDITO pelo movimento do
        # ego, que numa curva "desdobra" em poucos quadros. Na semente 8 do Ex. 4A (pedestre na entrada da curva),
        # o rastreador se perdeu, reiniciou com curvatura errada e se perdeu de novo: o PID passou a anular o
        # feedforward e o carro saiu reto da curva. Com a faixa perdida por >= 2 quadros (fora de manobra), o
        # carro segue a curvatura do HD map em malha aberta (erro lateral 0 para o PID) até a câmera readquirir
        # a faixa - o que um sistema com mapa faz por 1-2 s, em vez de seguir uma faixa que não está vendo.
        kappa_ff = self.kappa_veh
        self.sem_faixa = not (res.get("fits") is not None and res["ok"]) and self.per.det.lost >= 2
        if self.sem_faixa and estado != ULTRAPASSAR:
            alvo, kappa_ff = 0.0, self.kappa_mapa()
        elif estado != ULTRAPASSAR:
            # fora de manobra a referência a 12 m fica em |alvo| < 0,9 m nos testes; quando o rastreador
            # readquire a faixa "pulando" uma faixa inteira, ela saltava para 5-6 m e comandava uma guinada.
            # Saturar em ±ALVO_MAX limita o efeito de um salto espúrio e ainda corrige um desvio real.
            alvo = float(np.clip(alvo, -ALVO_MAX, ALVO_MAX))
        tm["planejamento"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        a = self.ctl.acao(estado, alvo, v, e.gap, e.v_rel, kappa_ff, e.obstaculo_gap, v_max=self.v_max,
                          kappa_vel=self.kappa)
        tm["controle"] = (time.perf_counter() - t0) * 1e3
        self.v_ant, self.steer_ant = v, float(a[0])
        tm["total"] = (time.perf_counter() - t_all) * 1e3
        self.k += 1
        self.ultimo = dict(res=res, objs=objs, e=e, estado=estado, alvo=alvo, v=v, v_odo=v_odo, v_inst=v_inst,
                           acao=a, tm=tm, kappa=self.kappa, fonte_v=fonte_v, v_flow=vf)
        return a, tm

    # ------------------------------------------------------------------------------------------ HUD
    def hud(self, frame, extra=""):
        u = self.ultimo
        res, objs, e, estado = u["res"], u["objs"], u["e"], u["estado"]
        out = res["overlay"].copy() if res.get("overlay") is not None else frame.copy()
        for o in objs:
            if o["pedestre"]:
                cor = (0, 220, 0)
            elif o["span"][0] < 1.3 and o["span"][1] > -1.3:
                cor = (0, 0, 255)
            elif abs(o["faixa"]) == 1:
                cor = (0, 200, 255)
            else:
                cor = (160, 160, 160)
            x1, y1, x2, y2 = o["box"]
            cv2.rectangle(out, (x1, y1), (x2, y2), cor, 2)
            cv2.putText(out, f"{o['cls']} {o['d']:.0f}m F{o['faixa']:+d}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 2, cv2.LINE_AA)
        cv2.rectangle(out, (0, 0), (out.shape[1], 112), (0, 0, 0), -1)
        cv2.rectangle(out, (10, 10), (330, 55), CORES_BGR[estado], -1)
        cv2.putText(out, estado, (18, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        g = f"{e.gap:.1f} m" if np.isfinite(e.gap) else "livre"
        ttc = e.gap / -e.v_rel if (np.isfinite(e.gap) and e.v_rel < -0.1) else np.inf
        tt = f"{ttc:.1f}s" if np.isfinite(ttc) else "inf"
        off = res["offset"]
        cv2.putText(out, f"v fluxo {u['v'] * 3.6:5.1f} km/h (odom {u['v_odo'] * 3.6:5.1f})  lider {g}  "
                         f"v_rel {e.v_rel:+.1f} m/s  TTC {tt}  desvio {off:+.2f} m",
                    (345, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        tm = u["tm"]
        cv2.putText(out, f"latencia: faixas {tm['faixas']:.0f} | YOLO {tm['yolo']:.0f} | fluxo {tm['fluxo']:.0f} | "
                         f"plan {tm['planejamento']:.1f} | PID {tm['controle']:.2f} | total {tm['total']:.0f} ms "
                         f"({1000 / tm['total']:.1f} FPS)", (345, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (200, 255, 255), 1, cv2.LINE_AA)
        a = u["acao"]
        cv2.putText(out, f"acao: esterco {a[0]:+.2f}  acel/freio {a[1]:+.2f}  {extra}", (345, 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        if res.get("mask") is not None:
            mini = cv2.resize(cv2.cvtColor(res["mask"], cv2.COLOR_GRAY2BGR), (256, 144))
            out[122:266, out.shape[1] - 266:out.shape[1] - 10] = mini
        return out
