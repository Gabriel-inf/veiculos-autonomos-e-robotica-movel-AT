"""Máquina de estados de condução (FSM) compartilhada pelo Ex. 1A (highway-env) e pelo Ex. 4A (MetaDrive).

Estados
  SEGUIR_FAIXA      LKA + ACC: mantém o centro da faixa e a velocidade de cruzeiro ou o intervalo de tempo
                    (time gap) para o veículo da frente.
  ULTRAPASSAR       mudança de faixa automática por trajetória spline (só no nível L3). Também é usada para
                    o RETORNO à faixa de origem depois de passar o veículo lento.
  FREAR_EMERGENCIA  frenagem máxima (AEB): o ACC sozinho não consegue evitar a colisão.
  PARADO            veículo imobilizado atrás de um obstáculo/veículo parado (Stop & Go do ACC).

Transições (todas baseadas em DISTÂNCIA ao veículo da frente e VELOCIDADE RELATIVA, com histerese/tempo
mínimo para evitar oscilação):
  * qualquer -> FREAR_EMERGENCIA se TTC = gap / v_aprox < TTC_EMERG (2,0 s)  OU  a desaceleração necessária
    a_req = v_aprox² / (2 (gap - margem)) > A_ACC_MAX (3,5 m/s², limite do ACC pela ISO 15622)  OU
    gap < GAP_CRIT. (A desaceleração necessária pega casos de TTC "alto" mas distância curta demais.)
  * FREAR_EMERGENCIA -> PARADO quando v < V_STOP;  -> SEGUIR_FAIXA quando a ameaça some (TTC > 4 s,
    a_req < 2 m/s² e o gap volta a crescer) depois de pelo menos 1 s no estado.
  * SEGUIR_FAIXA -> PARADO quando o ACC leva o carro a v < V_STOP atrás de um veículo próximo.
  * PARADO -> SEGUIR_FAIXA quando o veículo da frente se afasta (gap > gap_parado + 3 m e v_rel > 0,5 m/s)
    ou desaparece, depois de pelo menos 1 s parado.
  * SEGUIR_FAIXA -> ULTRAPASSAR (só L3) quando a velocidade fica abaixo da VELOCIDADE MÍNIMA
    (V_MIN_FRAC x v_cruzeiro) por T_LENTO segundos POR CAUSA de um veículo mais lento à frente e a faixa
    adjacente está livre (gap à frente e atrás suficientes, sem veículo se aproximando por trás).
  * ULTRAPASSAR -> SEGUIR_FAIXA quando a manobra termina (spline concluída e erro lateral pequeno).
  * ULTRAPASSAR -> SEGUIR_FAIXA (abortada, opção `abortar_manobra`, usada só no MetaDrive) quando, antes de
    cruzar a linha, o radar de ponto cego deixa de ver a faixa-alvo livre atrás; o carro volta à faixa.
  * SEGUIR_FAIXA -> ULTRAPASSAR (retorno, só L3) quando a faixa de origem fica livre de novo.
"""
from dataclasses import dataclass, field

import numpy as np

SEGUIR, ULTRAPASSAR, FREAR, PARADO = "SEGUIR_FAIXA", "ULTRAPASSAR", "FREAR_EMERGENCIA", "PARADO"
ESTADOS = [SEGUIR, ULTRAPASSAR, FREAR, PARADO]
CORES = {SEGUIR: "#2ca02c", ULTRAPASSAR: "#1f77b4", FREAR: "#d62728", PARADO: "#7f7f7f"}
CORES_BGR = {SEGUIR: (44, 160, 44), ULTRAPASSAR: (180, 119, 31), FREAR: (40, 39, 214), PARADO: (127, 127, 127)}


@dataclass
class Params:
    v_set: float = 30.0          # velocidade de cruzeiro (m/s)
    nivel: str = "L3"            # "L2": sem mudança de faixa automática; "L3": com ULTRAPASSAR
    v_min_frac: float = 0.85     # velocidade mínima = 85 % da de cruzeiro
    t_lento: float = 2.0         # s abaixo da velocidade mínima para decidir ultrapassar
    ttc_emerg: float = 2.0       # s
    a_acc_max: float = 3.5       # m/s² - desaceleração máxima que o ACC (conforto) pode comandar
    gap_crit: float = 3.0        # m
    margem: float = 2.0          # m mantidos na conta da desaceleração necessária
    v_stop: float = 0.3          # m/s
    gap_parado_max: float = 15.0  # m - SEGUIR -> PARADO só se houver veículo perto
    # faixa adjacente "livre"
    adj_front_min: float = 25.0  # m livres à frente na faixa-alvo
    adj_front_extra: float = 10.0  # e pelo menos 10 m a mais do que na faixa atual
    adj_rear_min: float = 12.0   # m livres atrás na faixa-alvo
    adj_rear_ttc: float = 3.0    # s - TTC mínimo com o veículo que vem por trás na faixa-alvo
    t_min_retorno: float = 4.0   # s na faixa de ultrapassagem antes de considerar o retorno
    retorno_front_min: float = 30.0
    permite_direita: bool = True
    # aborta a troca de faixa se, ANTES de cruzar a linha (1ª metade da spline), o radar de ponto cego deixa de
    # ver a faixa-alvo livre atrás (mesmos limiares da decisão de iniciar). Desligado no Ex. 1A (resultados já
    # registrados); ligado no agente do MetaDrive (ex1b.params_md), onde a manobra a ~5 m/s dura ~6 s e um carro
    # que vinha devagar atrás pode acelerar nesse meio-tempo (colisão na semente 1 do Ex. 1B).
    abortar_manobra: bool = False


@dataclass
class Entradas:
    t: float
    v: float                       # velocidade do ego (m/s)
    gap: float = np.inf            # distância ao veículo da frente na trajetória (m)
    v_rel: float = 0.0             # v_frente - v_ego (m/s): < 0 => aproximando
    manobra_concluida: bool = False
    manobra_frac: float = 0.0      # fração da spline de mudança de faixa já percorrida (planejador)
    # faixas adjacentes: {-1: esquerda, +1: direita} -> dict(front_gap, front_vrel, rear_gap, rear_vrel)
    # ou None se a faixa não existe/não é observável
    adj: dict = field(default_factory=dict)
    obstaculo_gap: float = np.inf  # pedestre/obstáculo no corredor (Ex. 4A) - entra no critério de emergência


def ttc(gap, v_rel):
    return gap / -v_rel if v_rel < -1e-3 else np.inf


def a_req(gap, v_rel, margem):
    """Desaceleração constante necessária para não colidir (só a velocidade relativa importa)."""
    if v_rel >= 0:
        return 0.0
    return v_rel ** 2 / (2 * max(gap - margem, 0.1))


class FSMConducao:
    def __init__(self, p: Params, log=print):
        self.p = p
        self.log = log
        self.estado = SEGUIR
        self.t_entrada = 0.0
        self.t_lento = 0.0
        self.dir_manobra = 0          # -1 esquerda / +1 direita (manobra em curso)
        self.retorno_pendente = 0     # direção do retorno à faixa de origem (0 = nenhum)
        self.t_fim_ultrapassagem = -np.inf
        self.gap_parado = 0.0
        self.historico = []           # (t, estado) por step
        self.transicoes = []          # (t, de, para, motivo)
        self.n_emerg = 0
        self.t_prev = None

    # ----------------------------------------------------------------------------- auxiliares
    def _ir(self, e: Entradas, novo, motivo):
        self.transicoes.append((e.t, self.estado, novo, motivo))
        self.log(f"  t={e.t:6.1f}s  {self.estado:>16s} -> {novo:<16s} | {motivo}")
        self.estado, self.t_entrada = novo, e.t
        self.t_lento = 0.0
        if novo == FREAR:
            self.n_emerg += 1

    def _ameaca(self, e: Entradas):
        """Avalia o critério de emergência para o veículo da frente e para obstáculos (pedestres)."""
        g, vr = e.gap, e.v_rel
        if e.obstaculo_gap < g:          # obstáculo parado no corredor: v_rel = -v_ego
            g, vr = e.obstaculo_gap, -e.v
        t_c, a_r = ttc(g, vr), a_req(g, vr, self.p.margem)
        crit = []
        if t_c < self.p.ttc_emerg:
            crit.append(f"TTC={t_c:.2f}s<{self.p.ttc_emerg}s")
        if a_r > self.p.a_acc_max:
            crit.append(f"a_req={a_r:.1f}m/s²>{self.p.a_acc_max}")
        if g < self.p.gap_crit and e.v > self.p.v_stop:
            crit.append(f"gap={g:.1f}m<{self.p.gap_crit}m")
        return crit, g, vr, t_c, a_r

    def _faixa_livre(self, e: Entradas, d, retorno=False):
        info = e.adj.get(d)
        if info is None:
            return False, "faixa inexistente"
        fg, fv, rg, rv = info["front_gap"], info["front_vrel"], info["rear_gap"], info["rear_vrel"]
        need_front = self.p.retorno_front_min if retorno else max(self.p.adj_front_min,
                                                                  min(e.gap, 200) + self.p.adj_front_extra)
        rear_ttc = rg / rv if rv > 1e-3 else np.inf     # rear_vrel > 0: veículo de trás mais rápido
        ok = fg >= need_front and rg >= self.p.adj_rear_min and rear_ttc >= self.p.adj_rear_ttc
        # durante o retorno o veículo à frente na faixa-alvo não pode estar mais lento que nós
        if retorno and fg < 60 and fv < -1.0:
            ok = False
        txt = f"frente {fg:.0f}m (mín {need_front:.0f}), trás {rg:.0f}m, TTC_tras {rear_ttc:.1f}s"
        return ok, txt

    # ----------------------------------------------------------------------------- passo
    def update(self, e: Entradas):
        p = self.p
        crit, g, vr, t_c, a_r = self._ameaca(e)
        dt_estado = e.t - self.t_entrada
        dt = 0.1 if self.t_prev is None else e.t - self.t_prev
        self.t_prev = e.t
        # "lento por causa de um veículo": abaixo da velocidade mínima, com veículo à frente (< 80 m) que não
        # está se afastando
        lento = (e.v < p.v_min_frac * p.v_set and e.gap < 80 and e.v_rel < 1.0)

        if self.estado != FREAR and crit:
            self._ir(e, FREAR, "ameaça frontal: " + ", ".join(crit) + f" (gap {g:.1f} m, v_rel {vr:+.1f} m/s)")
            self.dir_manobra = 0
        elif self.estado == FREAR:
            if e.v < p.v_stop:
                self.gap_parado = g
                self._ir(e, PARADO, f"v={e.v:.2f} m/s < {p.v_stop} (gap {g:.1f} m)")
            elif (dt_estado >= 1.0 and not crit and t_c > 4.0 and a_r < 2.0 and vr >= -0.5
                  and not (g < p.gap_parado_max and e.v + vr < 0.5)):   # veículo da frente parado perto: parar
                self._ir(e, SEGUIR, f"ameaça cessou: TTC={t_c:.1f}s, a_req={a_r:.1f} m/s², v_rel={vr:+.1f}")
        elif self.estado == PARADO:
            if dt_estado >= 1.0 and (g > self.gap_parado + 3.0 and vr > 0.5 or g > 40):
                self._ir(e, SEGUIR, f"veículo da frente saiu (gap {g:.1f} m, v_rel {vr:+.1f} m/s)")
        elif self.estado == SEGUIR:
            if e.v < p.v_stop and g < p.gap_parado_max and vr <= 0.3 and dt_estado >= 1.0:
                self.gap_parado = g
                self._ir(e, PARADO, f"ACC Stop&Go: v={e.v:.2f} m/s atrás de veículo a {g:.1f} m")
            elif p.nivel == "L3":
                self.t_lento = self.t_lento + dt if lento else 0.0
                if self.t_lento >= p.t_lento:
                    for d in ([-1, 1] if p.permite_direita else [-1]):
                        ok, txt = self._faixa_livre(e, d)
                        if ok:
                            self.ret_antes = self.retorno_pendente      # restaurado se a manobra for abortada
                            self.dir_manobra = d
                            self.retorno_pendente = -d
                            self.t_lento = 0.0
                            self._ir(e, ULTRAPASSAR,
                                     f"v={e.v:.1f} < v_min={p.v_min_frac * p.v_set:.1f} m/s por {p.t_lento:.0f}s "
                                     f"atrás de veículo a {e.gap:.0f} m (v_rel {e.v_rel:+.1f}); faixa "
                                     f"{'esquerda' if d < 0 else 'direita'} livre: {txt}")
                            break
                if (self.estado == SEGUIR and self.retorno_pendente and
                        e.t - self.t_fim_ultrapassagem >= p.t_min_retorno):
                    ok, txt = self._faixa_livre(e, self.retorno_pendente, retorno=True)
                    if ok:
                        self.ret_antes = self.retorno_pendente
                        self.dir_manobra = self.retorno_pendente
                        self.retorno_pendente = 0
                        self._ir(e, ULTRAPASSAR, f"retorno à faixa de origem: {txt}")
        elif self.estado == ULTRAPASSAR:
            if e.manobra_concluida:
                self.dir_manobra = 0
                self.t_fim_ultrapassagem = e.t
                self._ir(e, SEGUIR, "mudança de faixa concluída")
            elif p.abortar_manobra and self.dir_manobra and e.manobra_frac < 0.5:
                info = e.adj.get(self.dir_manobra)
                if info is not None:
                    rg, rv = info["rear_gap"], info["rear_vrel"]
                    rear_ttc = rg / rv if rv > 1e-3 else np.inf
                    if rg < p.adj_rear_min or rear_ttc < p.adj_rear_ttc:
                        self.dir_manobra = 0
                        self.retorno_pendente = getattr(self, "ret_antes", 0)   # o carro continua na faixa
                        self._ir(e, SEGUIR, f"manobra ABORTADA antes de cruzar a linha: veículo se aproximando "
                                            f"por trás na faixa-alvo (trás {rg:.0f} m, TTC_tras {rear_ttc:.1f} s)")
        self.historico.append((e.t, self.estado))
        return self.estado

    def tempos_por_estado(self, dt):
        tot = {s: 0.0 for s in ESTADOS}
        for _, s in self.historico:
            tot[s] += dt
        return tot


def plot_gantt(ax, historico, dt, titulo=None, y=0, h=0.8, label_estados=True, uma_linha=False):
    """Desenha os intervalos contíguos de cada estado como barras horizontais (diagrama de Gantt).
    uma_linha=True põe todos os estados na mesma linha y (só a cor distingue), para empilhar vários episódios."""
    if not historico:
        return
    rows = {s: (0 if uma_linha else i) for i, s in enumerate(ESTADOS)}
    t0, s0 = historico[0]
    segs = []
    for t, s in historico[1:] + [(historico[-1][0] + dt, None)]:
        if s != s0:
            segs.append((s0, t0, t - t0))
            t0, s0 = t, s
    for s, start, dur in segs:
        ax.broken_barh([(start, dur)], (y + rows[s] - h / 2, h), facecolors=CORES[s], edgecolor="none")
    if label_estados:
        ax.set_yticks([y + rows[s] for s in ESTADOS])
        ax.set_yticklabels(ESTADOS)
    if titulo:
        ax.set_title(titulo, loc="left", fontsize=10)
    return segs
