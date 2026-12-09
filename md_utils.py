"""Funções auxiliares do MetaDrive (reaproveitadas do TP2, md_utils.py) usadas nos Ex. 1B e 4A.

  * make_env(...)      MetaDriveEnv com câmera RGB frontal (image_observation=True);
  * bev_src(env)       calibração da BEV a partir da GEOMETRIA da câmera simulada (projeção de 4 pontos do
                       solo com a lente do Panda3D) - calibração extrínseca exata, como no TP2;
  * detector_for(env)  detector de faixas do TP1 (tp1_lane.LaneDetector) com essa calibração;
  * lane_truth(agent)  ground truth do simulador (desvio lateral, raio) - usado SÓ para avaliar;
  * main_window_shot   captura da janela 3D (use_render=True) para o vídeo de tela.
"""
import cv2
import numpy as np

from tp1_lane import BEV_H, BEV_W, LaneDetector

CAM_OFFSET = (0.0, 0.8, 1.5)   # = metadrive.constants.DEFAULT_SENSOR_OFFSET (x lateral, y frente, z alto)
# Janela da BEV no solo. No TP2 era ±3,2 m x 8-38 m (igual ao TP1, rodovia quase reta). As curvas do
# MetaDrive têm raio de ~40-80 m: numa curva de R = 62 m a linha da faixa se desloca d²/2R = 11,6 m
# lateralmente a 38 m e sai da BEV já a ~15 m, e o ajuste do polinômio degenera (o carro saía da pista na 1ª
# curva). Para o controle em malha fechada a janela foi recalibrada para ±4 m x 8-24 m (a câmera não vê o
# solo antes de ~7,8 m). O ALGORITMO do detector do TP1 é o mesmo; só a calibração muda.
LAT_HALF = 4.0                 # m -> BEV de 8 m de largura (faixa de 3,5 m ocupa ~560 px)
D_NEAR, D_FAR = 8.0, 24.0      # m -> 16 m em 720 px
XM_PER_PX = 2 * LAT_HALF / BEV_W
YM_PER_PX = (D_FAR - D_NEAR) / BEV_H
LANE_W = 3.5


def make_env(width=1280, height=720, use_render=False, traffic_density=0.12, map_str="SCSCSC",
             seed=0, num_scenarios=1, **extra):
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.envs.metadrive_env import MetaDriveEnv
    cfg = dict(
        use_render=use_render,             # janela 3D do Panda3D (visão em terceira pessoa)
        image_observation=True,            # observação = imagem da câmera frontal
        norm_pixel=False,                  # uint8 0..255 (formato direto para OpenCV)
        stack_size=1,
        sensors={"rgb_camera": (RGBCamera, width, height)},
        vehicle_config=dict(image_source="rgb_camera"),
        map=map_str, start_seed=seed, num_scenarios=num_scenarios,
        traffic_density=traffic_density, log_level=50,
        show_interface=False, show_logo=False, show_fps=False,
    )
    cfg.update(extra)
    return MetaDriveEnv(cfg)


def camera_image(obs):
    """obs['image'] tem forma (H, W, 3, stack); o MetaDrive já entrega em BGR (compatível com OpenCV)."""
    return np.ascontiguousarray(obs["image"][..., -1])


def bev_src(env, width=1280, height=720):
    """Projeta os cantos do retângulo do solo na imagem usando pose e lente reais da câmera simulada."""
    from panda3d.core import Point2, Point3
    cam = env.engine.get_sensor("rgb_camera")
    lens = cam.get_lens()
    v = env.agent
    th = v.heading_theta
    px, py = v.position

    def proj(d, lat):
        wx = px + d * np.cos(th) - lat * np.sin(th)
        wy = py + d * np.sin(th) + lat * np.cos(th)
        p = cam.cam.getRelativePoint(env.engine.render, Point3(wx, wy, 0.0))
        p2 = Point2()
        lens.project(p, p2)
        return [(p2[0] + 1) / 2 * width, (1 - p2[1]) / 2 * height]

    # ordem TL, TR, BR, BL (lat>0 = esquerda do veículo no MetaDrive)
    return np.float32([proj(D_FAR, LAT_HALF), proj(D_FAR, -LAT_HALF), proj(D_NEAR, -LAT_HALF), proj(D_NEAR, LAT_HALF)])


class LaneTracker(LaneDetector):
    """Detector do TP1 + RASTREAMENTO entre quadros e modelo de faixa PARALELA, necessários em malha fechada.

    O detector do TP1 reinicia a busca a cada quadro pelo histograma da metade inferior da BEV e ajusta as
    duas linhas de forma independente. Em curva (R ~ 60 m) as linhas atravessam a BEV na diagonal, a linha
    tracejada tem só 1-2 traços visíveis antes de sair da BEV e o histograma pega marcas de outras faixas;
    o centro da faixa saltava 1-2 m de um quadro ao outro e o carro saía da pista na 1ª curva. Aqui:
      1. busca ao redor do polinômio anterior (±margem px, "search around poly" do TP1 Q3) enquanto o
         rastreio está válido; janelas deslizantes do TP1 só na inicialização ou após `max_lost` perdas.
         Antes da busca o polinômio anterior é PREDITO pelo movimento do ego (modelo cinemático de
         bicicleta com a última ação: avanço v·dt e rotação dψ = v·dt·tan(δ)/L) - numa troca de faixa a
         guinada move as linhas até 0,7 m por quadro no topo da BEV, mais que a margem de busca;
      2. modelo de faixa paralela: x_esq(y) = Ay² + By + C_e e x_dir(y) = Ay² + By + C_d (mesma forma,
         ajuste conjunto por mínimos quadrados com 2 iterações de rejeição de resíduos > 30 px). A linha
         contínua (muitos pixels) define a forma e a tracejada só o deslocamento; com uma só linha visível
         a outra fica a uma largura de faixa PERPENDICULAR (3,5 m, ou seja 3,5/cos θ na horizontal da BEV);
      3. portas de plausibilidade: largura perpendicular (C_d - C_e)·cos θ dentro de ±15 % de 3,5 m (em curva
         fechada a distância HORIZONTAL entre as linhas chega a ~4 m), |curvatura| <= 1/20 m e continuidade
         com o quadro anterior (< margem px na borda inferior da BEV);
      4. re-ancoragem na faixa do ego: se o veículo cruza uma linha (troca de faixa), as linhas são
         re-rotuladas (a linha cruzada passa a ser a do outro lado). Só é permitida DURANTE uma manobra
         planejada (`reancorar = True`, posto pelo agente quando a FSM está em ULTRAPASSAR): o desvio na
         posição do veículo é extrapolado 8 m para trás da BEV e, na ENTRADA de uma curva, essa extrapolação
         chega a errar 1,5-2 m - fora de manobra isso disparava uma re-ancoragem espúria e o rastreador
         passava para a faixa vizinha;
      5. fusão com o YOLO: os pixels das caixas de veículos E pedestres detectados são apagados da máscara
         antes da busca (bordas e sombra de um caminhão na faixa vizinha passam no Sobel-X; na BEV o corpo de
         um pedestre vira um traço longo quase vertical, que o rastreador confundia com uma linha de faixa).
    """

    def __init__(self, *a, margin=70, max_lost=5, **kw):
        super().__init__(*a, **kw)
        self.W = self.lane_w_expected / self.xm          # largura da faixa em px da BEV
        self.margin, self.max_lost = margin, max_lost
        self.track, self.lost, self.reancoragens = None, 0, 0
        self.reancorar = True                            # o agente desliga fora de manobra (ver item 4)
        self.modo = "janelas"

    def _predizer_poly(self, f, avanco, dpsi):
        """Polinômio x(y) da BEV após o ego avançar `avanco` m e girar `dpsi` rad (+ = esquerda)."""
        a, b, c = f
        dy = avanco / self.ym                     # o solo desce dy px na BEV: x'(y) = x(y - dy)
        b, c = b - 2 * a * dy, a * dy * dy - b * dy + c
        # rotação: um ponto a d m à frente desloca-se d·dψ para a direita (x cresce); d(y) é linear em y
        d0 = (BEV_H - 1) * self.ym + (self.y_eval - (BEV_H - 1)) * self.ym   # d(y) = d0 - ym·y
        b -= dpsi * self.ym / self.xm
        c += dpsi * d0 / self.xm
        return np.array([a, b, c])

    def predizer(self, v, steer, dt, wheelbase, max_steer):
        """Etapa de predição do rastreador (chamada antes de process)."""
        dpsi = v * dt * np.tan(steer * max_steer) / wheelbase
        if self.track is not None:
            self.track = tuple(self._predizer_poly(f, v * dt, dpsi) for f in self.track)
        if self.prev is not None:
            self.prev = tuple(self._predizer_poly(f, v * dt, dpsi) for f in self.prev)

    def _busca(self, mask, f):
        nz_y, nz_x = mask.nonzero()
        sel = np.abs(nz_x - np.polyval(f, nz_y)) < self.margin
        return nz_x[sel], nz_y[sel]

    def _x_veic(self, f):
        """x (px) da linha extrapolada até a posição do veículo (y_eval) pelo PRÓPRIO polinômio: com a forma
        estimada pelo modelo paralelo a curvatura é confiável, e a extrapolação pela tangente (TP1) teria um
        viés de ~d²κ/2 = 0,5 m numa curva de R = 60 m."""
        return np.polyval(f, self.y_eval)

    def _cos_inclinacao(self, a, b, y):
        """cos θ da linha x(y) = a·y² + b·y + c na linha y da BEV (θ = ângulo com a direção de avanço, em m)."""
        s = (2 * a * y + b) * self.xm / self.ym
        return 1.0 / np.sqrt(1.0 + s * s)

    def largura_perp(self, fl, fr, y=None):
        """Largura PERPENDICULAR (m) da faixa: no modelo paralelo as duas linhas diferem só pelo termo
        constante, então a distância HORIZONTAL na BEV é W/cos θ. Em curva fechada (R ~ 25 m) as linhas cruzam
        a BEV inclinadas de 20-30° e a distância horizontal chega a 3,9-4,1 m para uma faixa de 3,5 m."""
        y = 0.75 * BEV_H if y is None else y
        return (fr[2] - fl[2]) * self.xm * self._cos_inclinacao(fl[0], fl[1], y)

    def _ajuste_paralelo(self, pl, pr):
        """Ajuste conjunto das duas linhas com forma comum. Devolve (fl, fr, n_linhas) ou None."""
        usa = [len(x) >= 120 and np.ptp(y) >= 0.2 * BEV_H for x, y in (pl, pr)]
        if not any(usa):
            return None
        X = np.r_[pl[0] if usa[0] else [], pr[0] if usa[1] else []].astype(float)
        Y = np.r_[pl[1] if usa[0] else [], pr[1] if usa[1] else []].astype(float) / BEV_H   # normalizado
        R = np.r_[np.zeros(len(pl[0]) if usa[0] else 0), np.ones(len(pr[0]) if usa[1] else 0)]
        if all(usa):
            M = np.c_[Y ** 2, Y, 1 - R, R]
        else:                                             # uma só linha: a outra a uma largura de faixa
            M = np.c_[Y ** 2, Y, np.ones_like(Y)]
        keep = np.ones(len(X), bool)
        for _ in range(3):
            coef = np.linalg.lstsq(M[keep], X[keep], rcond=None)[0]
            res = np.abs(M @ coef - X)
            novo = res < 30
            if novo.sum() < 100 or (novo == keep).all():
                break
            keep = novo
        a, b = coef[0] / BEV_H ** 2, coef[1] / BEV_H
        if all(usa):
            cl, cr = coef[2], coef[3]
        else:
            # uma só linha: a outra fica a uma largura de faixa PERPENDICULAR, ou seja, a W/cos θ na horizontal
            # da BEV (antes era W na horizontal: em curva fechada o erro de ~0,5 m reprovava o ajuste na porta
            # de continuidade, o rastreio era perdido e o reinício por janelas pegava o par de linhas errado)
            Wh = self.W / self._cos_inclinacao(a, b, 0.75 * BEV_H)
            cl, cr = (coef[2], coef[2] + Wh) if usa[0] else (coef[2] - Wh, coef[2])
        return np.array([a, b, cl]), np.array([a, b, cr]), sum(usa)

    def process(self, frame, caixas=None):
        h, w = frame.shape[:2]
        bev = self.to_bev(frame)
        mask = self.lane_mask(bev)
        veic_bev = None
        if caixas is not None and len(caixas):              # apaga veículos detectados pelo YOLO
            m_img = np.zeros((h, w), np.uint8)
            for x1, y1, x2, y2 in caixas:
                dx = 0.1 * (x2 - x1)
                cv2.rectangle(m_img, (int(x1 - dx), int(y1)), (int(x2 + dx), int(y2 + 10)), 255, -1)
            veic_bev = cv2.warpPerspective(m_img, self.M, (BEV_W, BEV_H), flags=cv2.INTER_NEAREST) > 0
            mask[veic_bev] = 0
        if self.track is not None and self.lost <= self.max_lost:
            pl, pr = self._busca(mask, self.track[0]), self._busca(mask, self.track[1])
            self.modo = "rastreio"
        else:
            pl, pr = self.sliding_window(mask)
            self.modo = "janelas"
        aj = self._ajuste_paralelo(pl, pr)
        # porta de largura sobre a largura PERPENDICULAR (a horizontal cresce com 1/cos θ em curva)
        ok = aj is not None and abs(self.largura_perp(aj[0], aj[1]) - self.lane_w_expected) <= 0.15 * self.lane_w_expected
        if ok:
            # forma plausível: |curvatura| <= 1/20 m (a faixa interna das curvas mais fechadas do MetaDrive
            # tem R ~ 28 m) ...
            kappa = -2 * aj[0][0] * self.xm / self.ym ** 2
            ok = abs(kappa) <= 1 / 20
            # ... e continuidade com o rastreio na borda inferior da BEV (o ego anda < 0,4 m de lado por step)
            if ok and self.track is not None and self.lost <= self.max_lost:
                yb = BEV_H - 1
                ok = abs(np.polyval(aj[0], yb) - np.polyval(self.track[0], yb)) < self.margin
        if ok:
            fl, fr, nl = aj
            if nl == 1:
                self.modo += "+1 linha"
            # re-ancoragem: o ego cruzou uma linha -> rotula de novo (a nova linha fica a uma largura)
            sh = np.array([0.0, 0.0, fr[2] - fl[2]])
            off = (BEV_W / 2 - (self._x_veic(fl) + self._x_veic(fr)) / 2) * self.xm
            if self.reancorar and off > self.lane_w_expected / 2:       # ego já está na faixa da DIREITA
                fl, fr = fr, fr + sh
                self.prev, self.reancoragens = None, self.reancoragens + 1
            elif self.reancorar and off < -self.lane_w_expected / 2:    # ego já está na faixa da ESQUERDA
                fl, fr = fl - sh, fl
                self.prev, self.reancoragens = None, self.reancoragens + 1
            self.track, self.lost = (fl, fr), 0
            if self.prev is not None:                          # suavização exponencial (TP1)
                fl = self.smooth * fl + (1 - self.smooth) * self.prev[0]
                fr = self.smooth * fr + (1 - self.smooth) * self.prev[1]
            self.prev = (fl, fr)
        else:
            self.lost += 1
            if self.lost > self.max_lost:
                self.track = None
            if self.prev is None:
                return dict(ok=False, bev=bev, mask=mask, offset=np.nan, curv=np.nan,
                            overlay=frame.copy(), lane_w=np.nan, modo=self.modo, veic_bev=veic_bev)
            fl, fr = self.prev
        xl, xr = self._x_veic(fl), self._x_veic(fr)
        offset = (BEV_W / 2 - (xl + xr) / 2) * self.xm
        curv = (self.curvature(fl) + self.curvature(fr)) / 2
        ys = np.arange(BEV_H)
        pl_ = np.stack([np.polyval(fl, ys), ys], 1)
        pr_ = np.stack([np.polyval(fr, ys), ys], 1)[::-1]
        lay = np.zeros((BEV_H, BEV_W, 3), np.uint8)
        cv2.fillPoly(lay, [np.int32(np.vstack([pl_, pr_]))], (0, 255, 0))
        cv2.polylines(lay, [np.int32(pl_)], False, (0, 0, 255), 14)
        cv2.polylines(lay, [np.int32(pr_[::-1])], False, (255, 0, 0), 14)
        overlay = cv2.addWeighted(frame, 1, cv2.warpPerspective(lay, self.M_inv, (w, h)), 0.4, 0)
        return dict(ok=ok, bev=bev, mask=mask, fits=(fl, fr), offset=offset, curv=curv,
                    overlay=overlay, lane_w=self.largura_perp(fl, fr), bev_lay=lay, modo=self.modo, veic_bev=veic_bev)


def detector_for(env, width=1280, height=720):
    # desvio medido na posição do VEÍCULO (D_NEAR m abaixo da borda inferior da BEV), comparável ao GT
    return LaneTracker(bev_src(env, width, height), XM_PER_PX, YM_PER_PX, y_eval=BEV_H - 1 + D_NEAR / YM_PER_PX,
                       lane_w_expected=LANE_W)


def main_window_shot(env):
    """Captura (BGR) da janela 3D principal do MetaDrive (use_render=True); None se headless."""
    try:
        tex = env.engine.win.getScreenshot()
        buf = np.frombuffer(tex.getRamImageAs("RGB").getData(), np.uint8)
        img = buf.reshape(tex.getYSize(), tex.getXSize(), 3)
        return cv2.cvtColor(np.flipud(img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def lane_truth(agent):
    """Desvio lateral na convenção do TP1 (>0 = veículo à direita do centro) e raio da faixa (inf se reta)."""
    lane = agent.lane
    _, lat = lane.local_coordinates(agent.position)
    radius = float(getattr(lane, "radius", np.inf)) if lane.__class__.__name__ == "CircularLane" else np.inf
    return float(lat), radius


def body_inside_lane(agent):
    """True se a carroceria inteira está dentro de uma faixa (|lat| <= (largura da faixa - largura do carro)/2)."""
    lane = agent.lane
    _, lat = lane.local_coordinates(agent.position)
    return abs(lat) <= (lane.width - agent.WIDTH) / 2 + 0.05, abs(lat) <= lane.width / 2
