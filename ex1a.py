"""Exercício 1A - Simulador de decisão por regras para os níveis SAE L2 e L3 no highway-env.

  (1) L2 = Lane Keeping Assist (LKA) + Adaptive Cruise Control (ACC), ambos com o controlador PID do TP3
      (tp3_componentes.PID):
        * LKA: PID sobre o erro lateral em relação ao centro da faixa-alvo. A saída do PID é uma ACELERAÇÃO
          LATERAL desejada (m/s²), convertida em ângulo de esterçamento pelo modelo bicicleta do highway-env
          (sin β = a_lat (L/2) / v², δ = atan(2 tan β)). Isso equivale a um escalonamento de ganho com 1/v²:
          a mesma sintonia vale de 10 a 35 m/s. O termo D usa a derivada MEDIDA do erro
          (ė = v·y_ref'(s) − v·sin(ψ − ψ_faixa)), sem derivar numericamente a posição.
        * ACC: dois PIDs arbitrados por mínimo (como nos ACC comerciais): controle de velocidade
          (v_set − v) e controle de distância com política de intervalo de tempo constante
          (d_des = 5 m + 1,5 s · v), cujo termo D é a velocidade relativa do "radar". Saída limitada a
          [−3,5; +2] m/s² (ISO 15622: o ACC não freia mais que ~3,5 m/s²; acima disso é papel do AEB).
  (2) L3 = L2 + mudança de faixa AUTOMÁTICA por velocidade mínima: se o ego fica abaixo de 85 % da
      velocidade de cruzeiro por 2 s por causa de um veículo mais lento e a faixa adjacente está livre
      (frente/trás e TTC do veículo que vem por trás), a FSM entra em ULTRAPASSAR e a referência lateral passa
      a ser a spline quíntica do TP3 (tp3_componentes.LaneChangeSpline, mínimo jerk, L = v · 4 s).
      Depois de passar o veículo lento, a FSM faz o retorno à faixa de origem quando ela fica livre.
  (3) FSM (fsm.py) com os estados SEGUIR_FAIXA, ULTRAPASSAR, FREAR_EMERGENCIA e PARADO; as transições usam a
      distância ao veículo da frente e a velocidade relativa (TTC, desaceleração necessária, gap).

Cenário: highway-v0 com 3 faixas e tráfego IDM/MOBIL (40 veículos, densidade 1,5, ~35 % lentos), política a 10 Hz (500 steps = 50 s).
Para exercitar FREAR_EMERGENCIA e PARADO de forma reprodutível há um INCIDENTE programado: em t = 35 s o
veículo imediatamente à frente do ego freia a 6 m/s² até parar e fica parado 6 s (veículo em pane), depois
volta a acelerar. O mesmo cenário (mesma semente, mesmo incidente) é rodado em L2 e em L3.
Sensoriamento: posições/velocidades dos vizinhos lidas do simulador (equivalente a radar + câmera ideais,
alcance de 120 m) - o objetivo aqui é a LÓGICA DE DECISÃO; a percepção real (câmera + YOLO) está no Ex. 1B/4A.

Saídas: logs/ex1a.txt (log das transições), outputs/ex1a_gantt.png (Gantt dos estados L2 x L3),
outputs/ex1a_feed_L3.mp4 e ex1a_feed_L2.mp4 (feed do highway-env com a FSM ativa), outputs/ex1a_estado_*.jpg,
outputs/ex1a_registro_L3.csv / _L2.csv.

Uso:
  python ex1a.py            # roda L3 e L2 (500 steps cada), grava vídeos/figuras
  python ex1a.py --show     # também abre a janela OpenCV com o feed + HUD da FSM em tempo real
"""
# =====================================================================================================
# POR QUE A DIFERENÇA ENTRE L2 E L3 É CRÍTICA (legal e segurança)
# -----------------------------------------------------------------------------------------------------
# * Quem dirige. Em L2 (SAE J3016) o sistema executa o controle lateral E longitudinal, mas o MOTORISTA
#   continua executando a tarefa de condução: monitora o ambiente, detecta objetos e eventos (OEDR) e decide
#   manobras. No código, o L2 nunca troca de faixa sozinho: fica atrás do caminhão lento até o humano agir.
#   Em L3 o SISTEMA executa toda a tarefa dinâmica de condução dentro do seu ODD, inclusive decidir e executar a
#   mudança de faixa (estado ULTRAPASSAR), checando sozinho a faixa adjacente e o tráfego que vem por trás.
#   O humano deixa de ser supervisor e vira "usuário de prontidão" (fallback-ready user), que só precisa
#   responder a um PEDIDO DE INTERVENÇÃO com antecedência.
# * Responsabilidade legal. Em L2 a responsabilidade por um acidente continua com o motorista: o sistema é
#   "assistência" (UNECE R79/R171 DCAS, ou o CTB no Brasil, que pressupõe condutor no controle). Em L3, enquanto
#   o sistema está ativo e dentro do ODD, a responsabilidade pela condução passa ao FABRICANTE/operador do
#   sistema: UNECE R157 (ALKS, até 130 km/h com troca de faixa desde a emenda de 2022), lei alemã StVG
#   §1a/1b, Convenção de Viena art. 34 bis. Por isso fabricantes como a Mercedes (Drive Pilot) assumem
#   formalmente a responsabilidade em L3 - e por isso há tão poucos sistemas L3 homologados. O momento exato
#   da transferência (quando o sistema pediu a retomada e quantos segundos o humano teve) vira prova
#   pericial: o veículo precisa de um registrador (DSSAD) que grave os estados da FSM - exatamente o log
#   de transições que este script imprime.
# * Segurança funcional. Em L2 o humano é a redundância: se a câmera perde a faixa, o sistema pode
#   simplesmente desligar (fail-silent) e devolver o controle na hora. Em L3 isso não é aceitável: o sistema
#   precisa detectar as próprias falhas, continuar seguro durante todo o tempo de retomada (~10 s na R157) e,
#   se o humano não responder, executar uma manobra de risco mínimo (parar na faixa/acostamento). Isso exige
#   arquitetura fail-operational: sensores redundantes e diversos (câmera + radar + LiDAR), freio e direção
#   redundantes, alimentação dupla, monitor do motorista (DMS) e validação de cenários muito maior
#   (ISO 26262 + ISO 21448/SOTIF). A decisão de ULTRAPASSAR é o ponto mais crítico: um erro na checagem da
#   faixa adjacente (veículo rápido no ponto cego) vira colisão lateral sem ninguém para vetar a manobra.
# * Fator humano. L2 sofre de complacência (o motorista confia demais e para de supervisionar); L3 sofre do
#   problema da retomada: um humano fora do circuito leva de 3 a 10 s para recuperar a consciência
#   situacional. Um L2 que "parece" L3 (como no nosso FSM sem a trava de nível) é o cenário mais perigoso:
#   o motorista age como passageiro, mas legalmente continua sendo o responsável.
# =====================================================================================================
import argparse
import csv
import os
import time

import cv2
import gymnasium as gym
import highway_env  # noqa: F401  (registra os ambientes)
import numpy as np
from highway_env.vehicle.kinematics import Vehicle

from common import OUT, Tee, VideoWriter, imwrite, table, put_text
from fsm import CORES, CORES_BGR, ESTADOS, FREAR, PARADO, SEGUIR, ULTRAPASSAR, Entradas, FSMConducao, Params, \
    plot_gantt
from tp3_componentes import PID, LaneChangeSpline

DT = 0.1                 # política a 10 Hz
ACC_RANGE = (-6.0, 3.0)  # m/s² que a ação [-1, 1] representa
STEER_RANGE = (-np.pi / 4, np.pi / 4)
RANGE_SENSOR = 120.0     # m
T_LC = 4.0               # duração da mudança de faixa (s)


def make_env(seed, render):
    cfg = {
        "action": {"type": "ContinuousAction", "acceleration_range": list(ACC_RANGE),
                   "steering_range": list(STEER_RANGE), "speed_range": [0, 40]},
        "observation": {"type": "Kinematics"},
        "lanes_count": 3, "vehicles_count": 40, "vehicles_density": 1.5, "initial_lane_id": 1,
        "simulation_frequency": 20, "policy_frequency": 10, "duration": 60,
        "screen_width": 1000, "screen_height": 230, "scaling": 4.0, "centering_position": [0.3, 0.5],
        "offroad_terminal": False, "show_trajectories": False,
    }
    env = gym.make("highway-v0", config=cfg, render_mode="rgb_array" if render else None)
    env.reset(seed=seed)
    # tráfego heterogêneo: ~35 % dos veículos são "caminhões/lentos" (alvo 16-20 m/s), o resto 22-26 m/s.
    # Sem isso todo o tráfego IDM anda a 23-25 m/s e o ego (30 m/s) raramente fica preso atrás de alguém.
    rng = np.random.default_rng(seed)
    for v in env.unwrapped.road.vehicles:
        if v is not env.unwrapped.vehicle:
            v.target_speed = float(rng.uniform(16, 20) if rng.random() < 0.35 else rng.uniform(22, 26))
    return env


def to_action(acc, steer):
    """(m/s², rad) -> ação normalizada [-1, 1] do ContinuousAction (mapeamento linear lmap do highway-env)."""
    u_a = 2 * (acc - ACC_RANGE[0]) / (ACC_RANGE[1] - ACC_RANGE[0]) - 1
    u_s = 2 * (steer - STEER_RANGE[0]) / (STEER_RANGE[1] - STEER_RANGE[0]) - 1
    return np.clip([u_a, u_s], -1, 1).astype(np.float32)


# --------------------------------------------------------------------------------------------- sensores
class Sensores:
    """'Radar + câmera' ideais: para uma faixa dada devolve gap e velocidade relativa do veículo da frente e
    do de trás (ao longo da faixa, para-choque a para-choque)."""

    def __init__(self, env):
        self.env = env.unwrapped

    @property
    def ego(self):
        return self.env.vehicle

    def faixa(self, idx):
        return self.env.road.network.get_lane(idx)

    def vizinhos(self, lane_index):
        ego, road = self.ego, self.env.road
        lane = self.faixa(lane_index)
        s_e = lane.local_coordinates(ego.position)[0]
        h = lane.heading_at(s_e)
        v_e = ego.speed * np.cos(ego.heading - h)
        front, rear = road.neighbour_vehicles(ego, lane_index)
        out = dict(front_gap=np.inf, front_vrel=0.0, rear_gap=np.inf, rear_vrel=0.0, front=None)
        if front is not None:
            g = lane.local_coordinates(front.position)[0] - s_e - (front.LENGTH + ego.LENGTH) / 2
            if g < RANGE_SENSOR:
                out.update(front_gap=g, front_vrel=front.speed * np.cos(front.heading - h) - v_e, front=front)
        if rear is not None:
            g = s_e - lane.local_coordinates(rear.position)[0] - (rear.LENGTH + ego.LENGTH) / 2
            if g < RANGE_SENSOR:
                out.update(rear_gap=g, rear_vrel=rear.speed * np.cos(rear.heading - h) - v_e)
        return out

    def adjacentes(self, lane_index):
        _f, _t, i = lane_index
        n = len(self.env.road.network.graph[_f][_t])
        return {d: (self.vizinhos((_f, _t, i + d)) if 0 <= i + d < n else None) for d in (-1, 1)}


# ------------------------------------------------------------------------------------------ controlador
class Controlador:
    """LKA + ACC (L2) com os PIDs do TP3 e rastreamento da spline de mudança de faixa (L3)."""

    def __init__(self, p: Params):
        self.p = p
        self.pid_v = PID(kp=0.8, ki=0.08, kd=0.0, dt=DT, out_min=-3.5, out_max=2.0, i_limit=10)
        self.pid_gap = PID(kp=0.25, ki=0.0, kd=0.9, dt=DT, out_min=-3.5, out_max=2.0)
        self.pid_lat = PID(kp=0.9, ki=0.05, kd=1.7, dt=DT, out_min=-4.0, out_max=4.0, i_limit=2.0)
        self.spline = None
        self.s_lc = 0.0

    def iniciar_manobra(self, lat0, v):
        """lat0: posição lateral atual medida no referencial da FAIXA-ALVO (≈ ±4 m)."""
        self.spline = LaneChangeSpline(lat0, 0.0, L=max(30.0, v * T_LC))
        self.s_lc = 0.0
        self.pid_lat.reset()

    def longitudinal(self, estado, v, gap, v_rel):
        if estado == FREAR:
            return max(ACC_RANGE[0], -v / DT)                # frenagem máxima (AEB), sem "dar ré" ao parar
        if estado == PARADO:
            return float(np.clip(-v / DT, -2.0, 2.0))         # segura o veículo em v = 0
        a_v = self.pid_v.step(self.p.v_set - v)
        if np.isfinite(gap):
            d_des = 5.0 + 1.5 * v
            a_g = self.pid_gap.step(gap - d_des, d_error=v_rel)
            return min(a_v, a_g)
        self.pid_gap.reset()
        return a_v

    def lateral(self, v, lat, psi_err):
        """lat: posição lateral no referencial da faixa-alvo (+ = direita); psi_err: ψ - ψ_faixa."""
        y_ref = dy_ref = ddy_ref = 0.0
        if self.spline is not None:
            self.s_lc += v * DT
            y_ref, dy_ref, ddy_ref = self.spline.y(self.s_lc), self.spline.dy(self.s_lc), self.spline.ddy(self.s_lc)
        e = y_ref - lat
        e_dot = v * dy_ref - v * np.sin(psi_err)
        a_lat = self.pid_lat.step(e, d_error=e_dot) + v ** 2 * ddy_ref      # feedback PID + feedforward
        vv = max(v, 1.0)
        L2 = Vehicle.LENGTH / 2
        beta = np.arcsin(np.clip(a_lat * L2 / vv ** 2, -0.99, 0.99))
        steer = np.arctan(2 * np.tan(beta))
        return float(np.clip(steer, *STEER_RANGE)), y_ref

    def manobra_concluida(self, lat, psi_err):
        if self.spline is None:
            return False
        ok = self.spline.done(self.s_lc) and abs(lat) < 0.3 and abs(psi_err) < 0.03
        if ok:
            self.spline = None
        return ok


# ------------------------------------------------------------------------------------------- incidente
class Incidente:
    """Veículo à frente do ego freia a 6 m/s² até parar, fica parado `dur` s e volta a andar (IDM)."""

    def __init__(self, t_ini=35.0, dur=6.0, log=print):
        self.t_ini, self.dur, self.log = t_ini, dur, log
        self.veh, self.t_parou, self.fim = None, None, False

    def update(self, env, sens, t):
        if self.fim or t < self.t_ini:
            return
        if self.veh is None:
            viz = sens.vizinhos(sens.ego.lane_index)
            if viz["front"] is not None and viz["front_gap"] < 80:
                v = self.veh = viz["front"]
                v.target_lane_index = v.lane_index

                def act_pane(action=None, v=v):
                    if v.crashed:
                        return
                    st = float(np.clip(v.steering_control(v.lane_index), -v.MAX_STEERING_ANGLE, v.MAX_STEERING_ANGLE))
                    if v.speed <= 0.2:
                        v.speed = 0.0
                    Vehicle.act(v, {"steering": st, "acceleration": -6.0 if v.speed > 0 else 0.0})

                v.act = act_pane
                self.log(f"  t={t:6.1f}s  [INCIDENTE] veículo à frente (gap {viz['front_gap']:.1f} m, "
                         f"{v.speed:.1f} m/s) freia a 6 m/s² até parar e fica parado {self.dur:.0f} s")
            return
        if self.t_parou is None and self.veh.speed <= 0.2:
            self.t_parou = t
        if self.t_parou is not None and t - self.t_parou >= self.dur:
            del self.veh.act                                   # volta ao IDM/MOBIL original
            self.fim = True
            self.log(f"  t={t:6.1f}s  [INCIDENTE] veículo em pane volta a acelerar")


# ---------------------------------------------------------------------------------------------- HUD
def hud(frame_rgb, nivel, t, estado, v, v_set, gap, v_rel, acc, steer, lane):
    img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    bar = np.full((90, img.shape[1], 3), 30, np.uint8)
    cv2.rectangle(bar, (10, 10), (300, 50), CORES_BGR[estado], -1)
    cv2.putText(bar, estado, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    ttc = gap / -v_rel if (np.isfinite(gap) and v_rel < -1e-3) else np.inf
    g = f"{gap:5.1f} m" if np.isfinite(gap) else "  livre"
    put_text(bar, f"SAE {nivel}  t={t:5.1f}s  faixa {lane}", (320, 30), 0.6, bg=None)
    put_text(bar, f"v={v * 3.6:5.1f} km/h (set {v_set * 3.6:.0f})  gap={g}  v_rel={v_rel:+5.1f} m/s  "
                  f"TTC={'inf' if not np.isfinite(ttc) else f'{ttc:4.1f}s'}", (320, 58), 0.55, bg=None)
    put_text(bar, f"a_cmd={acc:+5.2f} m/s2  delta={np.degrees(steer):+5.2f} deg", (20, 80), 0.5, bg=None)
    return np.vstack([img, bar])


# ---------------------------------------------------------------------------------------------- loop
def rodar(nivel, seed, steps, show, log=print, gravar=True):
    """Roda um episódio de `steps` passos no nível SAE dado. gravar=False: sem render/vídeo/CSV (só métricas)."""
    p = Params(v_set=30.0, nivel=nivel)
    env = make_env(seed, render=gravar)
    sens = Sensores(env)
    fsm = FSMConducao(p, log=log)
    ctl = Controlador(p)
    inc = Incidente(log=log)
    alvo = sens.ego.lane_index                    # faixa-alvo da FSM
    rows, vw, snaps = [], None, {}
    log(f"\n=== Nível {nivel}  (semente {seed}, {steps} steps de {DT:.1f} s, v_cruzeiro {p.v_set * 3.6:.0f} km/h)")
    n_lc, crash, x0 = 0, False, sens.ego.position[0]
    t_wall = time.perf_counter()
    for k in range(steps):
        t = k * DT
        inc.update(env, sens, t)
        ego = sens.ego
        v = ego.speed
        lane_t = sens.faixa(alvo)
        s_t, lat_t = lane_t.local_coordinates(ego.position)
        psi_err = (ego.heading - lane_t.heading_at(s_t) + np.pi) % (2 * np.pi) - np.pi
        # veículo da frente: na faixa-alvo e (durante a manobra) também na faixa ocupada agora
        lead = sens.vizinhos(alvo)
        if ego.lane_index != alvo:
            l2 = sens.vizinhos(ego.lane_index)
            if l2["front_gap"] < lead["front_gap"]:
                lead = l2
        adj = sens.adjacentes(alvo)
        e = Entradas(t=t, v=v, gap=lead["front_gap"], v_rel=lead["front_vrel"],
                     manobra_concluida=ctl.manobra_concluida(lat_t, psi_err), adj=adj)
        antes = fsm.estado
        estado = fsm.update(e)
        if estado == ULTRAPASSAR and (antes != ULTRAPASSAR):
            alvo = (alvo[0], alvo[1], alvo[2] + fsm.dir_manobra)
            lane_t = sens.faixa(alvo)
            s_t, lat_t = lane_t.local_coordinates(ego.position)
            ctl.iniciar_manobra(lat_t, v)
            n_lc += 1
        acc = ctl.longitudinal(estado, v, e.gap, e.v_rel)
        steer, y_ref = ctl.lateral(v, lat_t, psi_err)
        obs, r, term, trunc, info = env.step(to_action(acc, steer))
        if gravar:
            frame = hud(env.render(), nivel, t, estado, v, p.v_set, e.gap, e.v_rel, acc, steer, alvo[2])
            if vw is None:
                vw = VideoWriter(os.path.join(OUT, f"ex1a_feed_{nivel}.mp4"), 10, (frame.shape[1], frame.shape[0]))
            vw.write(frame)
            if estado not in snaps:
                snaps[estado] = k
                imwrite(os.path.join(OUT, f"ex1a_estado_{nivel}_{estado}.jpg"), frame)
            if show:
                cv2.imshow(f"ex1a - FSM {nivel}", frame)
                cv2.waitKey(1)
        ttc = e.gap / -e.v_rel if (np.isfinite(e.gap) and e.v_rel < -1e-3) else np.inf
        rows.append([k, round(t, 2), estado, round(v, 3), round(e.gap, 2) if np.isfinite(e.gap) else "",
                     round(e.v_rel, 3), round(ttc, 2) if np.isfinite(ttc) else "", round(acc, 3),
                     round(np.degrees(steer), 3), alvo[2], round(lat_t, 3), round(y_ref, 3)])
        if info.get("crashed") or sens.ego.crashed:
            crash = True
            log(f"  t={t:6.1f}s  COLISÃO!")
        if term or trunc:
            log(f"  episódio encerrado pelo ambiente em t={t:.1f}s (term={term}, trunc={trunc})")
            break
    dist = sens.ego.position[0] - x0
    env.close()
    wall = time.perf_counter() - t_wall
    if gravar:
        vw.release()
        with open(os.path.join(OUT, f"ex1a_registro_{nivel}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "t_s", "estado", "v_ms", "gap_m", "v_rel_ms", "ttc_s", "acc_cmd_ms2", "steer_deg",
                        "faixa_alvo", "lat_faixa_alvo_m", "lat_ref_m"])
            w.writerows(rows)
    vs = np.array([r[3] for r in rows])
    ttcs = [r[6] for r in rows if r[6] != ""]
    tempos = fsm.tempos_por_estado(DT)
    res = dict(nivel=nivel, steps=len(rows), v_med=vs.mean() * 3.6, dist=dist, n_lc=n_lc,
               n_emerg=fsm.n_emerg, ttc_min=min(ttcs) if ttcs else np.inf, crash=crash,
               tempos=tempos, fsm=fsm, rows=rows, wall=wall, n_trans=len(fsm.transicoes))
    log(f"  -> {len(rows)} steps em {wall:.1f} s de relógio ({len(rows) / wall:.1f} steps/s), "
        f"{len(fsm.transicoes)} transições")
    return res


def plot(resultados, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axs = plt.subplots(4, 1, figsize=(13, 9.5), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.3, 1.3, 1.1, 1.1]))
    for ax, r in zip(axs[:2], resultados):
        plot_gantt(ax, r["fsm"].historico, DT,
                   titulo=f"SAE {r['nivel']} - diagrama de Gantt dos estados da FSM ({r['steps']} steps, "
                          f"{r['n_trans']} transições)")
        for t, de, para, _ in r["fsm"].transicoes:
            ax.axvline(t, color="k", lw=0.4, alpha=0.3)
        ax.set_ylim(-0.6, len(ESTADOS) - 0.4)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    for r, c in zip(resultados, ("#ff7f0e", "#1f77b4")):
        t = np.array([row[1] for row in r["rows"]])
        axs[2].plot(t, np.array([row[3] for row in r["rows"]]) * 3.6, color=c, label=f"{r['nivel']}")
        gap = np.array([row[4] if row[4] != "" else np.nan for row in r["rows"]], float)
        axs[3].plot(t, gap, color=c, label=f"{r['nivel']}")
    axs[2].axhline(30 * 3.6, color="k", ls="--", lw=0.8, label="v cruzeiro")
    axs[2].axhline(0.85 * 30 * 3.6, color="gray", ls=":", lw=0.8, label="v mínima (85 %)")
    axs[2].set_ylabel("velocidade (km/h)")
    axs[3].set_ylabel("gap ao veículo\nda frente (m)")
    axs[3].set_xlabel("tempo (s)  [10 steps = 1 s]")
    axs[3].set_ylim(0, 125)
    for ax in axs[2:]:
        ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
    axs[0].legend(handles=[Patch(color=CORES[s], label=s) for s in ESTADOS], ncol=4, frameon=False,
                  loc="upper right", fontsize=8, bbox_to_anchor=(1, 1.35))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seeds-extra", type=int, nargs="*", default=[10, 11, 12, 13, 14])
    args = ap.parse_args()
    tee = Tee("ex1a")
    print("Exercício 1A - FSM de condução L2 x L3 no highway-env (log de transições)")
    res = [rodar("L2", args.seed, args.steps, args.show), rodar("L3", args.seed, args.steps, args.show)]
    cv2.destroyAllWindows()
    cols = ["nível", "steps", "v média (km/h)", "distância (m)", "mudanças de faixa", "frenagens emerg.",
            "TTC mín (s)", "colisão"] + [f"% {s_}" for s_ in ESTADOS]
    fmt = [None, "{}", "{:.1f}", "{:.0f}", "{}", "{}", "{:.2f}", None] + ["{:.1f}"] * 4
    print("\nResumo (mesmo cenário, mesma semente, mesmo incidente)")
    rows = []
    for r in res:
        tp = r["tempos"]
        tot = sum(tp.values())
        rows.append([r["nivel"], r["steps"], r["v_med"], r["dist"], r["n_lc"], r["n_emerg"], r["ttc_min"],
                     "sim" if r["crash"] else "não"] + [100 * tp[s_] / tot for s_ in ESTADOS])
    table(cols, rows, fmt)
    plot(res, os.path.join(OUT, "ex1a_gantt.png"))
    lc = [r for r in res[1]["rows"] if r[2] == ULTRAPASSAR]
    if lc:   # erro de rastreamento lateral da spline durante as mudanças de faixa (L3)
        err = np.abs([r[10] - r[11] for r in lc])
        print(f"\nRastreamento da spline (L3, {len(lc)} steps em ULTRAPASSAR): erro lateral médio "
              f"{err.mean():.3f} m, máximo {err.max():.3f} m")

    # robustez: o mesmo protocolo em outras sementes (sem render, só métricas)
    print(f"\nComparação L2 x L3 em {len(args.seeds_extra)} sementes adicionais {args.seeds_extra} "
          f"(sem vídeo; log de transições omitido)")
    agg = []
    for nivel in ("L2", "L3"):
        rs = [rodar(nivel, sd, args.steps, False, log=lambda *a, **k: None, gravar=False) for sd in args.seeds_extra]
        tp = {s_: np.mean([r["tempos"][s_] for r in rs]) for s_ in ESTADOS}
        tot = sum(tp.values())
        agg.append([nivel, len(rs), np.mean([r["v_med"] for r in rs]), np.mean([r["dist"] for r in rs]),
                    sum(r["n_lc"] for r in rs), sum(r["n_emerg"] for r in rs), min(r["ttc_min"] for r in rs),
                    f"{sum(r['crash'] for r in rs)}/{len(rs)}"] + [100 * tp[s_] / tot for s_ in ESTADOS])
    table(["nível", "episódios", "v média (km/h)", "distância média (m)", "mudanças de faixa (total)",
           "frenagens emerg. (total)", "TTC mín (s)", "colisões"] + [f"% {s_}" for s_ in ESTADOS], agg, fmt)
    print("\nfiguras: outputs/ex1a_gantt.png | vídeos: outputs/ex1a_feed_L2.mp4, outputs/ex1a_feed_L3.mp4")
    tee.close()
