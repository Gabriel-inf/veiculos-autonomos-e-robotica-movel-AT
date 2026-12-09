"""Exercício 4A - Agente autônomo final no MetaDrive (integração de tudo).

Agente (agente_md.AgenteModular, o mesmo pipeline do Ex. 1B):
  * PERCEPÇÃO: YOLOv8n (TP2 Q4) detecta VEÍCULOS e PEDESTRES na câmera frontal; distância pela homografia do
    solo; detector de faixas do TP1 Q3 (com rastreamento, ver md_utils.LaneTracker) -> desvio lateral,
    curvatura e a faixa de cada objeto; velocidade por fluxo óptico (TP2 Q3b) validada pelo hodômetro;
  * DECISÃO: a FSM do Ex. 1 (fsm.FSMConducao) com os estados SEGUIR_FAIXA, ULTRAPASSAR e FREAR_EMERGENCIA
    (+ PARADO, a parada completa que sucede a frenagem) - entradas: gap/velocidade relativa do líder,
    ocupação das faixas vizinhas e PEDESTRE no corredor do ego (obstaculo_gap);
  * CONTROLE: PID do TP3 (lateral com feedforward de curvatura; longitudinal ACC) + spline quíntica de
    mudança de faixa (TP3 Q4b).
Cenário: o mapa procedural padrão do MetaDrive não tem pedestres, então eles são INSERIDOS (modelo 3D animado
do MetaDrive, metadrive.component.traffic_participants.pedestrian.Pedestrian) por `Pedestres`:
  * 2 travessias por episódio (steps 120 e 330): um pedestre surge na borda direita da faixa do ego, 42 m à
    frente, e atravessa a 0,8 m/s - o agente tem de detectá-lo pelo YOLO, frear e esperar;
  * 1 pedestre no acostamento (step 230) andando no sentido do tráfego - deve ser detectado SEM frear.
5 episódios x 500 steps (sementes 5-9 do mapa 'SCSSCSSCSS', diferentes das usadas no ajuste e no Ex. 1B),
tráfego 0,2. O episódio 1 roda com a janela 3D e gera o vídeo de tela (janela 3D + câmera/HUD).

Saídas: outputs/ex4a_metricas.csv (FPS médio do pipeline, colisões, distância, % do tempo na faixa ...),
outputs/ex4a_steps.csv, outputs/ex4a_tela_ep1.mp4 (vídeo de tela do episódio completo), outputs/ex4a_gantt.png,
outputs/ex4a_ep*_step*.jpg, logs/ex4a.txt.
Uso:
  python ex4a.py                 # ep. 1 com janela 3D + vídeo de tela; ep. 2-5 headless
  python ex4a.py --sem-janela    # todos headless (vídeo do ep. 1 só com a câmera + HUD)
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

from common import OUT, Tee, table
from ex1b import MODULOS, rodar_episodio
from fsm import ESTADOS, FREAR, PARADO, SEGUIR, ULTRAPASSAR, plot_gantt

SEMENTES = [5, 6, 7, 8, 9]
STEPS = 500
TRAFEGO = 0.2


class Pedestres:
    """Insere e move pedestres no MetaDrive (chamado a cada step, antes do agente)."""

    def __init__(self, travessias=(120, 330), acostamento=(230,), dist=42.0, v_trav=0.8, v_acost=1.2, log=print):
        self.travessias, self.acostamento = set(travessias), set(acostamento)
        self.dist, self.v_trav, self.v_acost = dist, v_trav, v_acost
        self.ativos = []          # dicts: obj, direção (unitária, mundo), velocidade, step de criação, tipo
        self.eventos = []
        self.log = log

    @staticmethod
    def _faixa_a_frente(ego, dist):
        """(faixa, s) do ponto `dist` m à frente do ego na mesma faixa (passa para a faixa seguinte da rota)."""
        lane = ego.lane
        s, _ = lane.local_coordinates(ego.position)
        s += dist
        if s > lane.length:
            idx = ego.lane_index[-1]
            nxt = ego.navigation.next_ref_lanes
            if nxt:
                s -= lane.length
                lane = nxt[min(idx, len(nxt) - 1)]
        return lane, s

    def _spawn(self, env, pos, direcao, v, k, tipo):
        from metadrive.component.traffic_participants.pedestrian import Pedestrian
        hd = float(np.arctan2(direcao[1], direcao[0]))
        obj = env.engine.spawn_object(Pedestrian, position=[float(pos[0]), float(pos[1])], heading_theta=hd)
        obj.set_velocity(list(direcao), v)
        self.ativos.append(dict(obj=obj, dir=direcao, v=v, k0=k, tipo=tipo))
        self.eventos.append((k, tipo))
        self.log(f"  step {k}: pedestre inserido ({tipo})")

    def __call__(self, env, ag, k):
        ego = env.agent
        W = ego.lane.width
        if k in self.travessias:
            lane, s = self._faixa_a_frente(ego, self.dist)
            # lateral do MetaDrive: + = direita. Surge 0,6 m à direita da linha direita da faixa do ego
            p0 = np.asarray(lane.position(s, W / 2 + 0.6))
            p1 = np.asarray(lane.position(s, -W / 2 - 3.0))
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            self._spawn(env, p0, d, self.v_trav, k, "travessia na frente do ego")
        if k in self.acostamento:
            lane, s = self._faixa_a_frente(ego, self.dist + 10)
            n = len(ego.navigation.current_ref_lanes)
            lat = (n - 1 - ego.lane_index[-1]) * W + W / 2 + 1.5      # 1,5 m além da borda direita da pista
            p0 = np.asarray(lane.position(s, lat))
            d = np.asarray(lane.position(s + 1.0, lat)) - p0
            d /= np.linalg.norm(d)
            self._spawn(env, p0, d, self.v_acost, k, "andando no acostamento")
        for a in list(self.ativos):                 # mantém a velocidade; remove depois de 30 s
            if k - a["k0"] > 300:
                env.engine.clear_objects([a["obj"].id])
                self.ativos.remove(a)
            else:
                a["obj"].set_velocity(list(a["dir"]), a["v"])


def resumo(rows, info, eventos):
    a = {k: np.array([r[k] for r in rows], float) for k in rows[0] if k not in ("estado",)}
    est = [r["estado"] for r in rows]
    trans = info["lista_transicoes"]
    n_ultra = sum(1 for _, de, para, _m in trans if para == ULTRAPASSAR)
    n_frear = sum(1 for _, de, para, _m in trans if para == FREAR)
    n_parado = sum(1 for _, de, para, _m in trans if para == PARADO)
    fora_manobra = np.array([e not in (ULTRAPASSAR,) for e in est])
    return dict(
        ep=info["ep"], seed=info["seed"], steps=info["steps"], fim=info["fim"],
        fps_pipeline=1000 / a["ms_pipeline"].mean(), lat_med=a["ms_pipeline"].mean(),
        lat_p95=np.percentile(a["ms_pipeline"], 95), colisoes=info["colisoes"], distancia=info["distancia"],
        v_media=a["v_odom"].mean() * 3.6,
        na_faixa=100 * a["dentro_faixa_corpo"].mean(),
        na_faixa_sem_manobra=100 * a["dentro_faixa_corpo"][fora_manobra].mean() if fora_manobra.any() else np.nan,
        centro_na_faixa=100 * a["dentro_faixa_centro"].mean(), erro_lat=np.nanmean(np.abs(a["desvio_gt"])),
        ultrapassagens=n_ultra, frenagens=n_frear, paradas=n_parado, transicoes=len(trans),
        steps_com_pedestre=int((a["n_ped"] > 0).sum()), pedestres_inseridos=len(eventos),
        **{f"pct_{s}": 100 * np.mean([e == s for e in est]) for s in ESTADOS},
        **{f"ms_{m}": a[f"ms_{m}"].mean() for m in MODULOS})


def plot_gantt_eps(hist_eps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from fsm import CORES
    fig, ax = plt.subplots(figsize=(14, 0.75 * len(hist_eps) + 1.4))
    for i, (ep, hist, peds) in enumerate(hist_eps):
        y = len(hist_eps) - 1 - i
        plot_gantt(ax, hist, 0.1, y=y, label_estados=False, uma_linha=True)
        for k, tipo in peds:
            ax.plot(k * 0.1, y + 0.4, marker="v" if "travessia" in tipo else "^", color="k", ms=7)
    ax.set_yticks(range(len(hist_eps)))
    ax.set_yticklabels([f"ep. {ep}" for ep, _, _ in hist_eps][::-1])
    ax.set_xlabel("tempo (s)  -  ▼ pedestre atravessando à frente, ▲ pedestre no acostamento")
    ax.legend(handles=[Patch(color=CORES[s], label=s) for s in ESTADOS], ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.22), frameon=False, fontsize=9)
    ax.set_title("Ex. 4A - estados da FSM do agente final nos 5 episódios", fontsize=10, pad=28)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sem-janela", action="store_true")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--steps", type=int, default=STEPS)
    args = ap.parse_args()
    tee = Tee("ex4a")
    from ultralytics import YOLO
    yolo = YOLO("yolov8n.pt")
    yolo.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, verbose=False)
    print("Exercício 4A - agente autônomo final (YOLOv8n + faixas TP1 + FSM Ex. 1 + PID) no MetaDrive")
    print(f"{args.episodes} episódios x {args.steps} steps, mapa 'SCSSCSSCSS', sementes {SEMENTES[:args.episodes]}, "
          f"tráfego {TRAFEGO}, pedestres inseridos (travessias nos steps 120 e 330, acostamento no step 230)")
    res, rows_all, hist_eps = [], [], []
    for i in range(args.episodes):
        ep, seed = i + 1, SEMENTES[i]
        ped = Pedestres()
        tela = ep == 1 and not args.sem_janela
        rows, info = rodar_episodio(ep, seed, args.steps, yolo, render=tela, show=tela, prefixo="ex4a",
                                    gravar=(ep == 1), extra_cb=ped, traffic=TRAFEGO, tela=tela,
                                    quadros=(100, 140, 160, 250, 350, 380, 450))
        for r in rows:
            r["seed"] = seed
        rows_all += rows
        r_ = resumo(rows, info, ped.eventos)
        res.append(r_)
        hist_eps.append((ep, info["historico"], ped.eventos))
        print(f"  -> ep. {ep}: {r_['steps']} steps ({r_['fim']}), {r_['distancia']:.0f} m, {r_['colisoes']} colisões, "
              f"{r_['fps_pipeline']:.1f} FPS, {r_['na_faixa']:.1f} % na faixa, {r_['ultrapassagens']} ultrapassagens, "
              f"{r_['frenagens']} frenagens de emergência, {r_['paradas']} paradas")
    cv2.destroyAllWindows()

    cols = ["episódio", "semente", "steps", "fim", "FPS médio do pipeline", "latência P95 (ms)", "colisões",
            "distância (m)", "v média (km/h)", "% tempo na faixa", "% na faixa fora de manobra", "erro lateral (m)",
            "ultrapassagens", "frenagens emerg.", "paradas"]
    fm = [None, "{}", "{}", None, "{:.1f}", "{:.0f}", "{}", "{:.0f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.2f}",
          "{}", "{}", "{}"]
    lin = [[r["ep"], r["seed"], r["steps"], r["fim"], r["fps_pipeline"], r["lat_p95"], r["colisoes"], r["distancia"],
            r["v_media"], r["na_faixa"], r["na_faixa_sem_manobra"], r["erro_lat"], r["ultrapassagens"],
            r["frenagens"], r["paradas"]] for r in res]
    ms = np.array([r["ms_pipeline"] for r in rows_all])
    tot = ["média/total", "-", sum(r["steps"] for r in res),
           f"{sum(r['steps'] == args.steps for r in res)}/{len(res)} completos", 1000 / ms.mean(),
           np.percentile(ms, 95), sum(r["colisoes"] for r in res), np.mean([r["distancia"] for r in res]),
           np.mean([r["v_media"] for r in res]), np.mean([r["na_faixa"] for r in res]),
           np.nanmean([r["na_faixa_sem_manobra"] for r in res]), np.mean([r["erro_lat"] for r in res]),
           sum(r["ultrapassagens"] for r in res), sum(r["frenagens"] for r in res), sum(r["paradas"] for r in res)]
    print("\nTABELA FINAL - agente autônomo no MetaDrive (5 episódios)")
    table(cols, lin + [tot], fm)
    print("\nTempo em cada estado da FSM (% dos steps): " + ", ".join(
        f"{s} {np.mean([r[f'pct_{s}'] for r in res]):.1f} %" for s in ESTADOS))
    print("Latência média por módulo (ms): " + ", ".join(
        f"{m} {np.mean([r[f'ms_{m}'] for r in rows_all]):.1f}" for m in MODULOS) +
          f" | pipeline {ms.mean():.1f} ms")

    with open(os.path.join(OUT, "ex4a_metricas.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["episodio", "semente", "steps", "fim", "fps_medio_pipeline", "latencia_p95_ms", "colisoes",
                    "distancia_m", "v_media_kmh", "pct_tempo_na_faixa", "pct_na_faixa_fora_de_manobra",
                    "erro_lateral_m", "ultrapassagens", "frenagens_emergencia", "paradas", "pct_SEGUIR_FAIXA",
                    "pct_ULTRAPASSAR", "pct_FREAR_EMERGENCIA", "pct_PARADO"])
        for r, l_ in zip(res + [None], lin + [tot]):
            extra = ([round(r[f"pct_{s}"], 2) for s in ESTADOS] if r is not None else
                     [round(np.mean([x[f"pct_{s}"] for x in res]), 2) for s in ESTADOS])
            w.writerow([c if not isinstance(c, float) else round(c, 3) for c in l_] + extra)
    with open(os.path.join(OUT, "ex4a_steps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_all[0].keys()))
        w.writeheader()
        w.writerows(rows_all)
    json.dump(res, open(os.path.join(OUT, "ex4a_resumo.json"), "w", encoding="utf-8"), indent=1, default=float,
              ensure_ascii=False)
    plot_gantt_eps(hist_eps, os.path.join(OUT, "ex4a_gantt.png"))
    print("\nsaídas: outputs/ex4a_metricas.csv, outputs/ex4a_steps.csv, outputs/ex4a_gantt.png, "
          f"outputs/ex4a_{'tela' if not args.sem_janela else 'feed'}_ep1.mp4")
    tee.close()
