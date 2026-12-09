"""Detector de faixas do TP1 (Q3A + Q3B) reempacotado como classe reutilizável.

O algoritmo é EXATAMENTE o do TP1 (ex3a.lane_mask, ex3b.sliding_window/fit/curvature):
  imagem -> BEV 1280x720 (homografia por 4 pontos) -> máscara HLS(S) OU Sobel-X(L) -> opening 3x3
  -> janelas deslizantes -> polyfit 2º grau -> desvio lateral (m) e raio de curvatura (m).
A única generalização é que os 4 pontos de origem (SRC), o tamanho da imagem de entrada e a
escala métrica (m/px) passam a ser parâmetros, pois cada câmera (sintética do TP1, MetaDrive,
dashcam real) tem geometria própria. O espaço BEV de saída é sempre 1280x720, com a faixa de
rodagem ocupando ~700 px de largura, de modo que os limiares do TP1 continuam válidos.
"""
import cv2
import numpy as np

BEV_W, BEV_H = 1280, 720
BEV_DST = np.float32([[0, 0], [BEV_W, 0], [BEV_W, BEV_H], [0, BEV_H]])

# Calibração do TP1 (vídeo sintético 1280x720): trapézio cobrindo ~30 m à frente.
TP1_SRC = np.float32([[500, 430], [780, 430], [1230, 720], [50, 720]])
TP1_XM, TP1_YM = 3.7 / 700, 30 / 720


class LaneDetector:
    def __init__(self, src=TP1_SRC, xm_per_px=TP1_XM, ym_per_px=TP1_YM, smooth=0.7, y_eval=BEV_H - 1,
                 lane_w_expected=None):
        """y_eval: linha da BEV (px, pode ser > 719) onde o desvio é medido. No TP1 era a última linha da BEV;
        quando se conhece a distância da borda inferior da BEV ao veículo (MetaDrive: 8 m), usa-se
        y_eval = 719 + 8 m / ym, extrapolando o polinômio até a posição do veículo - senão uma guinada psi
        soma 8*tan(psi) ao desvio medido.
        lane_w_expected: se dado (m), ajustes cuja largura de faixa difere > 30 % são rejeitados (par de
        linhas errado - ex.: veículo muito guinado, linha vizinha entrando na BEV) e mantém-se o anterior."""
        self.src = np.float32(src)
        self.M = cv2.getPerspectiveTransform(self.src, BEV_DST)      # imagem -> BEV
        self.M_inv = cv2.getPerspectiveTransform(BEV_DST, self.src)  # BEV -> imagem
        self.xm, self.ym = xm_per_px, ym_per_px
        self.smooth = smooth
        self.y_eval = y_eval
        self.lane_w_expected = lane_w_expected
        self.prev = None

    # ---------------- TP1 Q3A ----------------
    def to_bev(self, frame):
        return cv2.warpPerspective(frame, self.M, (BEV_W, BEV_H), flags=cv2.INTER_LINEAR)

    @staticmethod
    def lane_mask(bev):
        """Canal S (HLS) captura faixa amarela; Sobel-X no canal L captura bordas verticais da faixa
        branca (baixa saturação, alto contraste lateral). A união cobre os dois tipos."""
        hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
        s = hls[:, :, 2]
        l_ch = cv2.GaussianBlur(hls[:, :, 1], (5, 5), 0)
        sob = np.abs(cv2.Sobel(l_ch, cv2.CV_64F, 1, 0, ksize=3))
        sob = np.uint8(255 * sob / (sob.max() + 1e-6))
        mask = np.zeros_like(s)
        mask[(s >= 120) | (sob >= 40)] = 255
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # ---------------- TP1 Q3B ----------------
    @staticmethod
    def sliding_window(mask, nwin=9, margin=90, minpix=40):
        H, W = mask.shape
        hist = mask[H // 2:].sum(axis=0)
        mid = W // 2
        cur = [int(np.argmax(hist[:mid])), mid + int(np.argmax(hist[mid:]))]
        nz_y, nz_x = mask.nonzero()
        win_h = H // nwin
        idx = [[], []]
        for w in range(nwin):
            y_lo, y_hi = H - (w + 1) * win_h, H - w * win_h
            for k in range(2):
                good = ((nz_y >= y_lo) & (nz_y < y_hi) & (nz_x >= cur[k] - margin) &
                        (nz_x < cur[k] + margin)).nonzero()[0]
                idx[k].append(good)
                if len(good) > minpix:
                    cur[k] = int(nz_x[good].mean())
        return [(nz_x[np.concatenate(i)], nz_y[np.concatenate(i)]) for i in idx]

    def curvature(self, fit_px, y_px=BEV_H - 1):
        ys = np.arange(BEV_H)
        A, B, _ = np.polyfit(ys * self.ym, np.polyval(fit_px, ys) * self.xm, 2)
        y = y_px * self.ym
        return (1 + (2 * A * y + B) ** 2) ** 1.5 / max(abs(2 * A), 1e-9)

    def process(self, frame):
        """Retorna dict com bev, mask, ajustes, desvio lateral (m), curvatura (m) e overlay.
        offset > 0: veículo à DIREITA do centro da faixa (convenção do TP1)."""
        h, w = frame.shape[:2]
        bev = self.to_bev(frame)
        mask = self.lane_mask(bev)
        (lx, ly), (rx, ry) = self.sliding_window(mask)
        ok = len(lx) >= 200 and len(rx) >= 200
        if ok:
            fl, fr = np.polyfit(ly, lx, 2), np.polyfit(ry, rx, 2)
            if self.lane_w_expected:  # porta de plausibilidade: largura da faixa na borda inferior da BEV
                w_m = (np.polyval(fr, BEV_H - 1) - np.polyval(fl, BEV_H - 1)) * self.xm
                ok = abs(w_m - self.lane_w_expected) <= 0.3 * self.lane_w_expected
        if ok:
            if self.prev is not None:  # suavização exponencial (como no TP1)
                fl = self.smooth * fl + (1 - self.smooth) * self.prev[0]
                fr = self.smooth * fr + (1 - self.smooth) * self.prev[1]
            self.prev = (fl, fr)
        elif self.prev is not None:
            fl, fr = self.prev
        else:
            return dict(ok=False, bev=bev, mask=mask, offset=np.nan, curv=np.nan,
                        overlay=frame.copy(), lane_w=np.nan)
        # extrapolação LINEAR (tangente na borda inferior): extrapolar a parábola 190 px além dos dados
        # amplifica o erro do termo quadrático
        y0 = BEV_H - 1
        ext = lambda f: np.polyval(f, y0) + np.polyval(np.polyder(f), y0) * (self.y_eval - y0)
        xl, xr = ext(fl), ext(fr)
        offset = (BEV_W / 2 - (xl + xr) / 2) * self.xm
        curv = (self.curvature(fl) + self.curvature(fr)) / 2
        ys = np.arange(BEV_H)
        pl = np.stack([np.polyval(fl, ys), ys], 1)
        pr = np.stack([np.polyval(fr, ys), ys], 1)[::-1]
        lay = np.zeros((BEV_H, BEV_W, 3), np.uint8)
        cv2.fillPoly(lay, [np.int32(np.vstack([pl, pr]))], (0, 255, 0))
        cv2.polylines(lay, [np.int32(pl)], False, (0, 0, 255), 14)
        cv2.polylines(lay, [np.int32(pr[::-1])], False, (255, 0, 0), 14)
        overlay = cv2.addWeighted(frame, 1, cv2.warpPerspective(lay, self.M_inv, (w, h)), 0.4, 0)
        return dict(ok=ok, bev=bev, mask=mask, fits=(fl, fr), offset=offset, curv=curv,
                    overlay=overlay, lane_w=(xr - xl) * self.xm, bev_lay=lay)


# Calibração MANUAL para o vídeo REAL da dashcam (data/real/dashcam.webm, 1920x1080, quadro 400 em diante:
# ponte de Oldenburg, faixa delimitada por linha branca contínua à esquerda e meio-fio à direita).
# Linhas da faixa marcadas à mão: esquerda (350,1080)-(830,750), direita (1400,1080)-(1030,760);
# ponto de fuga ~(935,678). O trapézio (y = 800..1040) foi alargado ~41 % para cada lado, de forma que a
# faixa ocupe ~700 px da BEV (x = 290..990), como no TP1. Escalas são ESTIMATIVAS (sem calibração da
# câmera): largura da faixa ~3,25 m; profundidade de ~2,3 m a ~6,9 m (altura ~1,25 m, FOV ~110°).
REAL_SRC = np.float32([[625, 800], [1208, 800], [1745, 1040], [17, 1040]])
REAL_XM, REAL_YM = 3.25 / 700, 4.55 / 720
