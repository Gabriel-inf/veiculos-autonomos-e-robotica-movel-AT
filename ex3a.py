"""Exercício 3A - PPO x DQN (Stable Baselines3) no highway-v0.

  * Ambiente (hw_config.py): highway-v0, observação cinemática dos 5 veículos mais próximos (25 valores),
    5 ações discretas (LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER).
  * PPO: 100 000 steps, 8 ambientes em paralelo (SubprocVecEnv), n_steps 96/amb. (768 por rollout),
    lote 64, 10 épocas, lr 5e-4, γ = 0,8, redes 256x256 (ator e crítico separados, Tanh) - hiperparâmetros
    do exemplo oficial do highway-env para SB3.
  * DQN: 100 000 steps, 8 ambientes em paralelo, replay 15 000, lote 32, lr 5e-4, γ = 0,8,
    alvo a cada 50 steps, ε-greedy decaindo em 70 % do treino, rede 256x256, 1 passo de gradiente por
    transição (gradient_steps = -1 -> mesma razão atualização/dado do exemplo oficial com 1 ambiente).
  * EvalCallback (logging): a cada 5 000 steps, 10 episódios determinísticos num ambiente separado;
    salva o melhor modelo (models/ex3a_<alg>/best_model.zip) e as avaliações (evaluations.npz).
    Monitor em cada ambiente de treino -> recompensa de cada episódio de treino (curva de aprendizado).
  * Avaliação final: 20 episódios (mesmas sementes para todos os agentes): recompensa média, velocidade
    média e taxa de colisões.

Saídas: outputs/ex3a_curvas_recompensa.png, outputs/ex3a_metricas.csv, models/ex3a_ppo|dqn/, logs/ex3a.txt.
Uso:
  python ex3a.py              # treina PPO e DQN (~25 min nesta máquina) e avalia
  python ex3a.py --so-avaliar # só avalia os modelos já treinados e refaz o gráfico
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

import hw_config as H
from common import MODELS, OUT, Tee, table

N_ENVS = 8
TOTAL = 100_000
EVAL_FREQ = 5_000


def treinar(alg, seed=0):
    import torch
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv
    torch.set_num_threads(2)
    d = os.path.join(MODELS, f"ex3a_{alg}")
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "*.monitor.csv")):
        os.remove(f)
    venv = make_vec_env(H.make_env, n_envs=N_ENVS, seed=seed, vec_env_cls=SubprocVecEnv, monitor_dir=d)
    eval_env = Monitor(H.make_env())
    cb = EvalCallback(eval_env, n_eval_episodes=10, eval_freq=max(EVAL_FREQ // N_ENVS, 1), deterministic=True,
                      best_model_save_path=d, log_path=d, verbose=1)
    if alg == "ppo":
        model = PPO("MlpPolicy", venv, n_steps=96, batch_size=64, n_epochs=10, learning_rate=5e-4, gamma=0.8,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])), verbose=0, seed=seed,
                    device="cpu")
    else:
        model = DQN("MlpPolicy", venv, policy_kwargs=dict(net_arch=[256, 256]), learning_rate=5e-4,
                    buffer_size=15_000, learning_starts=200, batch_size=32, gamma=0.8, train_freq=1,
                    gradient_steps=-1, target_update_interval=50, exploration_fraction=0.7, verbose=0,
                    seed=seed, device="cpu")
    t0 = time.perf_counter()
    model.learn(total_timesteps=TOTAL, callback=cb, progress_bar=False)
    dt = time.perf_counter() - t0
    model.save(os.path.join(d, "final_model"))
    venv.close()
    with open(os.path.join(d, "tempo_treino.json"), "w") as fh:
        json.dump({"segundos": dt, "steps": TOTAL, "n_envs": N_ENVS}, fh)
    print(f"[{alg.upper()}] treino de {TOTAL} steps em {dt / 60:.1f} min ({TOTAL / dt:.0f} steps/s)")
    return dt


def curva_treino(alg):
    """Recompensa por episódio de treino (Monitor dos 8 ambientes, ordenada por tempo) x timesteps."""
    from stable_baselines3.common.monitor import load_results
    df = load_results(os.path.join(MODELS, f"ex3a_{alg}")).sort_values("t")
    return np.cumsum(df["l"].values), df["r"].values


def curva_eval(alg, sub="ex3a"):
    ev = np.load(os.path.join(MODELS, f"{sub}_{alg}", "evaluations.npz"))
    return ev["timesteps"], ev["results"].mean(1), ev["results"].std(1)


def passos_para(x, y, frac=0.9):
    """1º timestep em que a recompensa de avaliação atinge frac x (máximo da própria curva)."""
    alvo = frac * np.max(y)
    i = int(np.argmax(y >= alvo))
    return int(x[i]), alvo


def media_movel(y, w=50):
    if len(y) < w:
        return y
    c = np.convolve(y, np.ones(w) / w, mode="valid")
    return np.r_[np.full(w - 1, np.nan), c]


def plot(path, ref_especialista=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    for alg, c in (("ppo", "#1f77b4"), ("dqn", "#d62728")):
        x, y = curva_treino(alg)
        axs[0].plot(x, y, ".", ms=1.5, color=c, alpha=0.15)
        axs[0].plot(x, media_movel(y), color=c, lw=2, label=f"{alg.upper()} (média móvel de 50 episódios)")
        xe, ye, se = curva_eval(alg)
        axs[1].plot(xe, ye, "-o", ms=3, color=c, label=f"{alg.upper()} (EvalCallback, 10 ep. determinísticos)")
        axs[1].fill_between(xe, ye - se, ye + se, color=c, alpha=0.15)
    for ax in axs:
        if ref_especialista is not None:
            ax.axhline(ref_especialista, color="k", ls=":", lw=1, label="especialista por regras (ref.)")
        ax.set_xlabel("timesteps de treino")
        ax.set_ylabel("recompensa por episódio")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axs[0].set_title("Episódios de treino (política exploratória)", fontsize=10)
    axs[1].set_title("Avaliação periódica (política determinística)", fontsize=10)
    fig.suptitle("Ex. 3A - curvas de recompensa média por episódio: PPO x DQN no highway-v0 (100 000 steps)")
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def agente_sb3(model):
    return lambda obs, env: int(model.predict(obs, deterministic=True)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so-avaliar", action="store_true")
    args = ap.parse_args()
    tee = Tee("ex3a" if not args.so_avaliar else "ex3a_avaliacao")
    from stable_baselines3 import DQN, PPO
    print(f"Ambiente {H.ENV_ID}: obs cinemática {H.CONFIG['observation']['vehicles_count']} veículos x "
          f"{len(H.CONFIG['observation']['features'])} features, ações {H.ACOES}")
    if not args.so_avaliar:
        for alg in ("ppo", "dqn"):
            treinar(alg)
    print("\nAvaliação em 20 episódios (sementes 1000-1019, política determinística)")
    esp = H.avaliar(H.especialista)
    linhas, res = [], {}
    for alg, cls in (("ppo", PPO), ("dqn", DQN)):
        d = os.path.join(MODELS, f"ex3a_{alg}")
        t_tr = json.load(open(os.path.join(d, "tempo_treino.json")))["segundos"]
        for qual in ("best_model", "final_model"):
            m = cls.load(os.path.join(d, qual), device="cpu")
            r = H.avaliar(agente_sb3(m))
            res[(alg, qual)] = r
            linhas.append([f"{alg.upper()} ({'melhor checkpoint' if qual == 'best_model' else 'final 100k'})",
                           r["rew_mean"], r["rew_std"], r["speed"], r["col_rate"], r["len"], t_tr / 60])
    linhas.append(["especialista por regras (referência)", esp["rew_mean"], esp["rew_std"], esp["speed"],
                   esp["col_rate"], esp["len"], 0.0])
    table(["agente", "recompensa média", "desvio", "velocidade média (km/h)", "taxa de colisões (%)",
           "duração média (steps)", "tempo de treino (min)"], linhas,
          [None, "{:.2f}", "{:.2f}", "{:.1f}", "{:.0f}", "{:.1f}", "{:.1f}"])
    with open(os.path.join(OUT, "ex3a_metricas.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["agente", "recompensa_media", "recompensa_desvio", "velocidade_media_kmh", "taxa_colisoes_pct",
                    "duracao_media_steps", "tempo_treino_min"])
        w.writerows([[l_[0]] + [round(v, 3) for v in l_[1:]] for l_ in linhas])

    print("\nConvergência (curva do EvalCallback)")
    conv = []
    for alg in ("ppo", "dqn"):
        xe, ye, _ = curva_eval(alg)
        s90, alvo = passos_para(xe, ye, 0.9)
        x, y = curva_treino(alg)
        conv.append([alg.upper(), ye.max(), int(xe[np.argmax(ye)]), s90, ye[-1], np.nanmean(y[-50:])])
    table(["algoritmo", "melhor recompensa de avaliação", "no step", "steps p/ 90 % do melhor",
           "recompensa avaliação final", "recompensa treino (últimos 50 ep.)"], conv,
          [None, "{:.2f}", "{}", "{}", "{:.2f}", "{:.2f}"])
    plot(os.path.join(OUT, "ex3a_curvas_recompensa.png"), esp["rew_mean"])
    print("\ngráfico: outputs/ex3a_curvas_recompensa.png | tabela: outputs/ex3a_metricas.csv")
    tee.close()

# =====================================================================================================
# CONCLUSÃO - QUAL CONVERGE MAIS RÁPIDO (números desta execução: logs/ex3a.txt, outputs/ex3a_metricas.csv)
#
# * PPO CONVERGE MAIS RÁPIDO. Já na 1ª avaliação (5 000 steps) tem recompensa 21,7 - 90 % do seu melhor
#   valor (23,5) - e a média móvel dos episódios de treino chega a ~19-20 antes de 10 000 steps. Depois
#   disso fica num platô de 19-23,5 (avaliação) até 100 000 steps, sem melhorar: os últimos 5 pontos têm
#   média 20,8 ± 1,5. É também mais rápido no relógio: 18,8 min (89 steps/s) contra 24,4 min do DQN.
# * DQN CONVERGE DEVAGAR, MAS PARA UMA POLÍTICA MELHOR. Os episódios de treino ficam em ~10 até 40 000
#   steps (o ε-greedy decai linearmente durante 70 % do treino, então até ~70 000 steps grande parte das
#   ações é aleatória), só alcança o platô do PPO (≥ 23) em 60 000 steps e chega a 27,2 no último ponto.
#   Na avaliação final (20 episódios, sementes 1000-1019): DQN 27,5 ± 1,5, 0 % de colisões, 100 km/h;
#   PPO (melhor checkpoint) 22,7 ± 3,4 com 15 % de colisões e 81 km/h (o modelo final: 20,3 e 30 %).
#   O DQN supera até o especialista por regras (23,2, 0 %, 80 km/h): aprendeu a andar na faixa mais
#   rápida e a trocar de faixa para manter 100 km/h, que é o que a recompensa do highway-env paga.
# * POR QUÊ: o PPO é on-policy - cada amostra é usada em 10 épocas e descartada, e o recorte (clip) limita
#   o tamanho de cada atualização; isso dá melhora rápida e estável no início, mas com γ = 0,8 e só 100k
#   amostras ele para num ótimo local conservador ("ficar na faixa a ~80 km/h"), e uma colisão rara não
#   gera gradiente suficiente para ser eliminada. O DQN é off-policy com replay: cada transição é
#   reutilizada em muitas atualizações (gradient_steps = -1), o que dá mais eficiência amostral no longo
#   prazo para ações discretas, mas o começo é lento pela exploração ε-greedy e pelo alvo do Q ainda ruim.
# * CONCLUSÃO: em número de steps até estabilizar, o PPO converge MAIS RÁPIDO (~5-10k steps contra
#   ~60-90k do DQN); com o orçamento de 100k steps, o DQN é o MELHOR agente (maior recompensa, nenhuma
#   colisão) e é ele o "melhor RL" comparado ao Behavioral Cloning no Ex. 3B.
# =====================================================================================================
