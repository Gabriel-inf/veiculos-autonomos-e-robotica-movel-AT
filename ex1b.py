"""Exercício 1B - Arquitetura modular percepção -> planejamento -> execução no MetaDrive.

Integra os componentes dos TPs (ver agente_md.py):
  (1) PERCEPÇÃO: detector de faixas do TP1 Q3 + YOLOv8n do TP2 Q4 (com distância por homografia do solo) +
      fluxo óptico Shi-Tomasi/Lucas-Kanade na BEV para estimar a velocidade do ego (TP2 Q3b);
  (2) PLANEJAMENTO: FSM do Ex. 1A + trajetória spline quíntica de mudança de faixa (TP3 Q4b);
  (3) EXECUÇÃO: controladores PID (TP3 Q4a) lateral e longitudinal (ACC).
Executa 3 episódios de 300 steps (mapas diferentes: sementes 0, 1, 2; tráfego 0,15) e registra por step a
latência de cada módulo e do pipeline completo (ms), colisões, distância percorrida, desvio lateral real
(ground truth, só para avaliação) e o erro da velocidade estimada por fluxo óptico.

Saídas: outputs/ex1b_steps.csv (um registro por step), outputs/ex1b_episodios.csv (tabela de métricas),
outputs/ex1b_resumo.json (lido pelo notebook ex1b.ipynb), outputs/ex1b_latencia.png,
outputs/ex1b_feed_ep*.mp4 e quadros .jpg, logs/ex1b.txt.
Uso:
  python ex1b.py               # headless (latência medida sem a janela 3D)
  python ex1b.py --render      # com a janela 3D do MetaDrive e a janela OpenCV
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

from agente_md import DT, AgenteModular
from common import OUT, Tee, VideoWriter, imwrite, table
from fsm import ESTADOS, Params
from md_utils import body_inside_lane, camera_image, lane_truth, main_window_shot, make_env

MODULOS = ["faixas", "yolo", "fluxo", "planejamento", "controle"]
MAPA = "SCSSCSSCSS"


def params_md():
    # MetaDrive: 3 faixas de 3,5 m, curvas -> cruzeiro de 45 km/h; faixa adjacente livre com 20 m à frente
    return Params(v_set=12.5, nivel="L3", v_min_frac=0.8, t_lento=2.0, adj_front_min=20.0, adj_front_extra=8.0,
                  adj_rear_min=8.0, adj_rear_ttc=3.0, retorno_front_min=25.0, gap_parado_max=12.0,
                  abortar_manobra=True)


def rodar_episodio(ep, seed, steps, yolo, render=False, show=False, prefixo="ex1b", gravar=True, extra_cb=None,
                   log=print, traffic=0.15, tela=False, quadros=(60, 150, 240)):
    """tela=True (com render=True): o vídeo é a "gravação de tela" - janela 3D do MetaDrive (terceira
    pessoa) lado a lado com a visão da câmera frontal + HUD do agente (1920x540)."""
    env = make_env(use_render=render, traffic_density=traffic, map_str=MAPA, seed=seed,
                   crash_vehicle_done=False, crash_object_done=False, crash_human_done=False,
                   out_of_road_done=True, window_size=(960, 540))
    obs, _ = env.reset()
    ag = AgenteModular(env, yolo, params_md(), log=log)
    tam = (1920, 540) if tela else (1280, 720)
    vw = VideoWriter(os.path.join(OUT, f"{prefixo}_{'tela' if tela else 'feed'}_ep{ep}.mp4"), 10, tam) if gravar else None
    rows, crashes, prev_crash, dist, fim = [], 0, False, 0.0, "steps completos"
    log(f"\n=== Episódio {ep} (mapa '{MAPA}', semente {seed}, {steps} steps)")
    t_ep = time.perf_counter()
    for k in range(steps):
        frame = camera_image(obs)
        if extra_cb is not None:
            extra_cb(env, ag, k)
        a, tm = ag.passo(frame)
        t0 = time.perf_counter()
        obs, r, term, trunc, info = env.step(a)
        t_sim = (time.perf_counter() - t0) * 1e3
        v_odo = float(env.agent.speed)
        dist += v_odo * DT
        lat, _ = lane_truth(env.agent)
        corpo, centro = body_inside_lane(env.agent)
        crash = bool(info.get("crash_vehicle") or info.get("crash_object") or info.get("crash_human"))
        if crash and not prev_crash:
            crashes += 1
            log(f"  step {k}: COLISÃO ({'veículo' if info.get('crash_vehicle') else 'objeto/pedestre'})")
        prev_crash = crash
        u = ag.ultimo
        rows.append(dict(ep=ep, step=k, estado=u["estado"], **{f"ms_{m}": tm[m] for m in MODULOS},
                         ms_pipeline=tm["total"], ms_simulador=t_sim, v_odom=v_odo,
                         v_fluxo=u["v_inst"] if u["v_inst"] is not None else np.nan,
                         v_fluxo_filtrado=u["v_flow"] if u["v_flow"] is not None else np.nan, v_controle=u["v"],
                         fonte_v=int(u["fonte_v"] == "fluxo"), desvio_det=u["res"]["offset"], desvio_gt=lat,
                         faixa_ok=int(bool(u["res"]["ok"])),
                         gap=u["e"].gap if np.isfinite(u["e"].gap) else np.nan, v_rel=u["e"].v_rel,
                         n_veic=sum(not o["pedestre"] for o in u["objs"]), n_ped=sum(o["pedestre"] for o in u["objs"]),
                         dentro_faixa_corpo=int(corpo), dentro_faixa_centro=int(centro), colisao=int(crash),
                         steer=float(a[0]), acel=float(a[1]), dist=dist))
        if gravar or show:
            view = ag.hud(frame, f"ep {ep} step {k}")
            if tela:
                shot = main_window_shot(env)
                shot = cv2.resize(shot, (960, 540)) if shot is not None else np.zeros((540, 960, 3), np.uint8)
                view = np.hstack([shot, cv2.resize(view, (960, 540))])
            if gravar:
                vw.write(view)
                if k in quadros:
                    imwrite(os.path.join(OUT, f"{prefixo}_ep{ep}_step{k:03d}.jpg"), view)
            if show:
                cv2.imshow(f"{prefixo} - agente modular", view if tela else cv2.resize(view, (960, 540)))
                cv2.waitKey(1)
        if term or trunc:
            fim = ("saiu da pista" if info.get("out_of_road") else "chegou ao destino" if info.get("arrive_dest")
                   else "encerrado pelo ambiente")
            log(f"  step {k}: episódio encerrado ({fim})")
            break
    wall = time.perf_counter() - t_ep
    if vw is not None:
        vw.release()
    env.close()
    if show:   # fecha a janela OpenCV: aberta sem waitKey nos episódios seguintes, o GNOME a dá como "não
        cv2.destroyAllWindows()   # respondendo" e o "Forçar saída" mata o processo (SIGKILL)
        cv2.waitKey(1)
    return rows, dict(ep=ep, seed=seed, steps=len(rows), colisoes=crashes, distancia=dist, fim=fim, wall=wall,
                      transicoes=len(ag.plan.fsm.transicoes), historico=list(ag.plan.fsm.historico),
                      lista_transicoes=list(ag.plan.fsm.transicoes))


def resumo_ep(rows, info):
    info = {k: v for k, v in info.items() if k not in ("historico", "lista_transicoes")}
    a = {k: np.array([r[k] for r in rows], float) for k in rows[0] if k not in ("estado",)}
    vf = a["v_fluxo"]
    okf = np.isfinite(vf) & (a["v_odom"] > 1.0)
    return dict(**info, lat_med=a["ms_pipeline"].mean(), lat_p50=np.median(a["ms_pipeline"]),
                lat_p95=np.percentile(a["ms_pipeline"], 95), lat_max=a["ms_pipeline"].max(),
                fps_pipeline=1000 / a["ms_pipeline"].mean(), ms_sim=a["ms_simulador"].mean(),
                **{f"ms_{m}": a[f"ms_{m}"].mean() for m in MODULOS},
                dentro_corpo=100 * a["dentro_faixa_corpo"].mean(), dentro_centro=100 * a["dentro_faixa_centro"].mean(),
                erro_lat_med=np.nanmean(np.abs(a["desvio_gt"])),
                erro_desvio_det=np.nanmean(np.abs(a["desvio_det"] - a["desvio_gt"])),   # erro do detector (m)
                pct_faixa_ok=100 * a["faixa_ok"].mean(), pct_v_fluxo=100 * a["fonte_v"].mean(),
                erro_fluxo=np.mean(np.abs(vf[okf] - a["v_odom"][okf])) * 3.6 if okf.any() else np.nan,
                erro_fluxo_pct=100 * np.mean(np.abs(vf[okf] - a["v_odom"][okf]) / a["v_odom"][okf]) if okf.any() else np.nan,
                v_media=a["v_odom"].mean() * 3.6,
                estados={s: float(np.mean([r["estado"] == s for r in rows]) * 100) for s in ESTADOS})


def plot_latencia(eps_res, rows_all, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1, 1.6]))
    med = [np.mean([r[f"ms_{m}"] for r in rows_all]) for m in MODULOS]
    p95 = [np.percentile([r[f"ms_{m}"] for r in rows_all], 95) for m in MODULOS]
    cores = ["#2ca02c", "#d62728", "#1f77b4", "#9467bd", "#8c564b"]
    axs[0].barh(MODULOS, med, color=cores, label="média")
    axs[0].scatter(p95, MODULOS, color="k", marker="|", s=200, label="P95")
    for i, v in enumerate(med):
        axs[0].text(v + 1, i, f"{v:.1f} ms ({100 * v / sum(med):.0f} %)", va="center", fontsize=9)
    axs[0].set_xlabel("latência por step (ms)")
    axs[0].set_title("Latência média por módulo (3 episódios)", fontsize=10)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    axs[0].invert_yaxis()
    axs[0].set_xlim(0, max(p95) * 1.35)
    x = np.arange(len(rows_all))
    base = np.zeros(len(rows_all))
    for m, c in zip(MODULOS, cores):
        y = np.array([r[f"ms_{m}"] for r in rows_all])
        axs[1].fill_between(x, base, base + y, color=c, alpha=0.8, lw=0, label=m)
        base += y
    for e in np.cumsum([r["steps"] for r in eps_res])[:-1]:
        axs[1].axvline(e, color="k", lw=0.8, ls="--")
    axs[1].set_xlabel("step (3 episódios concatenados)")
    axs[1].set_ylabel("latência empilhada (ms)")
    axs[1].set_title("Latência do pipeline por step (empilhada por módulo)", fontsize=10)
    axs[1].legend(frameon=False, fontsize=8, ncol=5, loc="upper right")
    axs[1].set_ylim(0, np.percentile(base, 99.5) * 1.25)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    tee = Tee("ex1b")
    from ultralytics import YOLO
    yolo = YOLO("yolov8n.pt")
    yolo.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, verbose=False, device=args.device)   # aquece
    print("Exercício 1B - agente modular percepção -> planejamento -> execução no MetaDrive "
          f"({'janela 3D' if args.render else 'headless'}, YOLO em {args.device})")
    rows_all, eps = [], []
    for ep in range(args.episodes):
        rows, info = rodar_episodio(ep + 1, ep, args.steps, yolo, render=args.render, show=args.render)
        rows_all += rows
        eps.append(resumo_ep(rows, info))
    cv2.destroyAllWindows()

    print("\nMétricas por episódio")
    cols = ["episódio", "steps", "fim", "latência média (ms)", "P95 (ms)", "FPS do pipeline", "colisões",
            "distância (m)", "v média (km/h)", "% corpo na faixa", "erro v fluxo (km/h)"]
    fm = [None, "{}", None, "{:.1f}", "{:.1f}", "{:.1f}", "{}", "{:.0f}", "{:.1f}", "{:.1f}", "{:.2f}"]
    linhas = [[e["ep"], e["steps"], e["fim"], e["lat_med"], e["lat_p95"], e["fps_pipeline"], e["colisoes"],
               e["distancia"], e["v_media"], e["dentro_corpo"], e["erro_fluxo"]] for e in eps]
    tot_steps = sum(e["steps"] for e in eps)
    lat = np.array([r["ms_pipeline"] for r in rows_all])
    tot = ["média/total", tot_steps, f"{sum(e['steps'] == args.steps for e in eps)}/{len(eps)} completos", lat.mean(),
           np.percentile(lat, 95), 1000 / lat.mean(), sum(e["colisoes"] for e in eps),
           np.mean([e["distancia"] for e in eps]), np.mean([e["v_media"] for e in eps]),
           np.mean([e["dentro_corpo"] for e in eps]), np.nanmean([e["erro_fluxo"] for e in eps])]
    table(cols, linhas + [tot], fm)
    n_col = sum(e["colisoes"] for e in eps)
    km = sum(e["distancia"] for e in eps) / 1000
    print(f"\nTaxa de colisões: {n_col} colisões em {len(eps)} episódios "
          f"({100 * np.mean([e['colisoes'] > 0 for e in eps]):.0f} % dos episódios com colisão; "
          f"{n_col / km:.2f} colisões/km) | distância média por episódio "
          f"{np.mean([e['distancia'] for e in eps]):.0f} m")

    print("\nLatência por módulo (todos os steps)")
    lm = []
    for m in MODULOS:
        x = np.array([r[f"ms_{m}"] for r in rows_all])
        lm.append([m, x.mean(), np.median(x), np.percentile(x, 95), x.max(), 100 * x.mean() / lat.mean()])
    lm.append(["PIPELINE (soma + overhead)", lat.mean(), np.median(lat), np.percentile(lat, 95), lat.max(), 100.0])
    sim = np.array([r["ms_simulador"] for r in rows_all])
    lm.append(["(simulador MetaDrive: física + render da câmera)", sim.mean(), np.median(sim),
               np.percentile(sim, 95), sim.max(), np.nan])
    table(["módulo", "média (ms)", "mediana", "P95", "máx", "% do pipeline"], lm,
          [None, "{:.2f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.1f}"])
    gargalo = max(MODULOS, key=lambda m: np.mean([r[f"ms_{m}"] for r in rows_all]))
    print(f"\nGargalo de latência: módulo '{gargalo}' "
          f"({np.mean([r[f'ms_{gargalo}'] for r in rows_all]):.1f} ms de {lat.mean():.1f} ms por step)")

    with open(os.path.join(OUT, "ex1b_steps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_all[0].keys()))
        w.writeheader()
        w.writerows(rows_all)
    with open(os.path.join(OUT, "ex1b_episodios.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows([[c if not isinstance(c, float) else round(c, 3) for c in l_] for l_ in linhas + [tot]])
    json.dump(dict(episodios=eps, modulos={l_[0]: l_[1:] for l_ in lm}, gargalo=gargalo,
                   latencia_media=float(lat.mean()), colisoes=n_col, colisoes_km=n_col / km,
                   render=args.render), open(os.path.join(OUT, "ex1b_resumo.json"), "w", encoding="utf-8"),
              indent=1, default=float, ensure_ascii=False)
    plot_latencia(eps, rows_all, os.path.join(OUT, "ex1b_latencia.png"))
    print("\nsaídas: outputs/ex1b_steps.csv, outputs/ex1b_episodios.csv, outputs/ex1b_resumo.json, "
          "outputs/ex1b_latencia.png, outputs/ex1b_feed_ep*.mp4 (notebook: ex1b.ipynb)")
    tee.close()
