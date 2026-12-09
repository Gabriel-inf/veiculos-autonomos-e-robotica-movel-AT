"""Exercício 3B - Behavioral Cloning x RL no highway-v0 e fine-tuning BC -> RL (PPO).

  (1) Dados de demonstração: o especialista por regras (hw_config.especialista - a mesma lógica de decisão
      da FSM do Ex. 1, traduzida para as 5 meta-ações) dirige 300 episódios (sementes 0-299, diferentes das
      sementes de avaliação 1000-1019); registra-se (observação cinemática 5x5, ação). Coleta paralela em 6
      processos. Dados em data/demos_especialista.npz.
  (2) Modelo BC (tp3_componentes.make_bc_net - o MLP do TP3 Q3): 25 -> 256 -> 256 -> 5, Tanh, entropia
      cruzada, Adam 1e-3, 40 épocas, validação 20 %. A arquitetura é IDÊNTICA ao ator do PPO do Ex. 3A.
  (3) BC e o melhor agente RL do Ex. 3A avaliados com as MESMAS métricas e as mesmas 20 sementes.
  (4) Fine-tuning BC -> RL: um PPO com os mesmos hiperparâmetros do Ex. 3A tem o ator inicializado com os
      pesos do BC (tp3_componentes.bc_to_ppo). Antes do PPO, o crítico é pré-treinado por regressão nos
      retornos Monte Carlo (γ = 0,8) de 4 000 steps da própria política BC - sem isso as primeiras
      vantagens são ruído puro e o PPO "desaprende" o BC. Depois, 50 000 steps de PPO (lr 1e-4, menor que o
      do treino do zero, para não destruir a inicialização) com EvalCallback a cada 2 500 steps.

Saídas: outputs/ex3b_comparacao.csv, outputs/ex3b_finetuning.png, models/ex3b_bc.pt, models/ex3b_bcppo/,
logs/ex3b.txt.   Uso: python ex3b.py   (precisa dos modelos do ex3a.py)
"""
import csv
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import hw_config as H
from common import DATA, MODELS, OUT, Tee, table
from tp3_componentes import bc_to_ppo, make_bc_net

N_EPIS_DEMO = 300
FT_STEPS = 50_000
N_ENVS = 8


# ========================================================================================= demos
def _coleta(seeds):
    env = H.make_env()
    O, A = [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        done = False
        while not done:
            a = H.especialista(obs, env)
            O.append(obs.reshape(-1).astype(np.float32))
            A.append(a)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
    env.close()
    return np.array(O), np.array(A)


def coletar(n=N_EPIS_DEMO, workers=6):
    t0 = time.perf_counter()
    lotes = np.array_split(np.arange(n), workers)
    with Pool(workers) as p:
        res = p.map(_coleta, lotes)
    O = np.concatenate([r[0] for r in res])
    A = np.concatenate([r[1] for r in res])
    dt = time.perf_counter() - t0
    np.savez_compressed(os.path.join(DATA, "demos_especialista.npz"), obs=O, act=A)
    return O, A, dt


# ============================================================================================ BC
def treinar_bc(O, A, epochs=40, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(O))
    nv = len(O) // 5
    va, tr = idx[:nv], idx[nv:]
    X = torch.tensor(O)
    Y = torch.tensor(A, dtype=torch.long)
    net = make_bc_net(O.shape[1], 5)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    hist = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        net.train()
        perm = torch.tensor(rng.permutation(tr))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(net(X[b]), Y[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc_tr = (net(X[tr]).argmax(1) == Y[tr]).float().mean().item()
            acc_va = (net(X[va]).argmax(1) == Y[va]).float().mean().item()
            l_va = lossf(net(X[va]), Y[va]).item()
        hist.append((ep + 1, acc_tr, acc_va, l_va))
    dt = time.perf_counter() - t0
    torch.save(net.state_dict(), os.path.join(MODELS, "ex3b_bc.pt"))
    return net, hist, dt


def agente_bc(net):
    import torch

    def f(obs, env):
        with torch.no_grad():
            return int(net(torch.tensor(obs.reshape(1, -1), dtype=torch.float32)).argmax(1).item())
    return f


# ================================================================================ fine-tuning BC->RL
def pretreinar_critico(model, n_steps=4000, gamma=0.8, epochs=60):
    """Retornos Monte Carlo da política BC -> regressão do crítico (value net) do PPO."""
    import torch
    env = H.make_env()
    O, G = [], []
    obs, _ = env.reset(seed=500)
    ep_o, ep_r, k = [], [], 0
    while k < n_steps:
        a, _ = model.predict(obs, deterministic=False)
        ep_o.append(obs.reshape(-1))
        obs, r, term, trunc, _ = env.step(int(a))
        ep_r.append(r)
        k += 1
        if term or trunc:
            g, ret = 0.0, []
            for r_ in ep_r[::-1]:
                g = r_ + gamma * g
                ret.append(g)
            O += ep_o
            G += ret[::-1]
            ep_o, ep_r = [], []
            obs, _ = env.reset(seed=500 + k)
    env.close()
    X = torch.tensor(np.array(O), dtype=torch.float32)
    Y = torch.tensor(np.array(G), dtype=torch.float32)
    pol = model.policy
    params = list(pol.mlp_extractor.value_net.parameters()) + list(pol.value_net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            b = perm[i:i + 256]
            v = pol.value_net(pol.mlp_extractor.forward_critic(X[b])).squeeze(-1)
            loss = ((v - Y[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        v = pol.value_net(pol.mlp_extractor.forward_critic(X)).squeeze(-1)
        r2 = 1 - ((v - Y) ** 2).mean().item() / Y.var().item()
    return len(X), r2


def fine_tuning(bc_net):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv
    torch.set_num_threads(2)
    d = os.path.join(MODELS, "ex3b_bcppo")
    os.makedirs(d, exist_ok=True)
    venv = make_vec_env(H.make_env, n_envs=N_ENVS, seed=1, vec_env_cls=SubprocVecEnv, monitor_dir=d)
    model = PPO("MlpPolicy", venv, n_steps=96, batch_size=64, n_epochs=10, learning_rate=1e-4, gamma=0.8,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])), verbose=0, seed=1, device="cpu")
    bc_to_ppo(bc_net, model)
    eval_env = Monitor(H.make_env())
    r0, s0 = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
    n_v, r2 = pretreinar_critico(model)
    print(f"  ator do PPO inicializado com os pesos do BC: recompensa de avaliação no step 0 = {r0:.2f} ± {s0:.2f}")
    print(f"  crítico pré-treinado em {n_v} estados da política BC (R² dos retornos MC = {r2:.2f})")
    cb = EvalCallback(eval_env, n_eval_episodes=10, eval_freq=max(2500 // N_ENVS, 1), deterministic=True,
                      best_model_save_path=d, log_path=d, verbose=0)
    t0 = time.perf_counter()
    model.learn(total_timesteps=FT_STEPS, callback=cb)
    dt = time.perf_counter() - t0
    model.save(os.path.join(d, "final_model"))
    venv.close()
    json.dump({"segundos": dt, "r0": r0, "s0": s0}, open(os.path.join(d, "tempo_treino.json"), "w"))
    print(f"  fine-tuning de {FT_STEPS} steps em {dt / 60:.1f} min")
    return model, r0, s0, dt


def plot_ft(path, r0, s0, bc_r, esp_r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ex3a import curva_eval
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x, y, s = curva_eval("bcppo", "ex3b")
    x, y, s = np.r_[0, x], np.r_[r0, y], np.r_[s0, s]
    ax.plot(x, y, "-o", ms=3, color="#2ca02c", label="PPO inicializado com BC (fine-tuning BC -> RL)")
    ax.fill_between(x, y - s, y + s, color="#2ca02c", alpha=0.15)
    xp, yp, sp = curva_eval("ppo", "ex3a")
    m = xp <= FT_STEPS + 1
    ax.plot(xp[m], yp[m], "-o", ms=3, color="#1f77b4", label="PPO do zero (Ex. 3A, primeiros 50 000 steps)")
    ax.fill_between(xp[m], (yp - sp)[m], (yp + sp)[m], color="#1f77b4", alpha=0.12)
    ax.axhline(bc_r, color="#ff7f0e", ls="--", lw=1.2, label="BC puro (20 episódios)")
    ax.axhline(esp_r, color="k", ls=":", lw=1, label="especialista (demonstrador)")
    ax.set_xlabel("timesteps de treino com RL")
    ax.set_ylabel("recompensa média por episódio (avaliação, 10 ep.)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Ex. 3B - curva de recompensa do fine-tuning BC -> RL (PPO, 50 000 steps)")
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    tee = Tee("ex3b")
    import torch
    from stable_baselines3 import DQN, PPO
    from ex3a import agente_sb3
    torch.set_num_threads(4)

    print(f"(1) Coleta de demonstrações do especialista por regras: {N_EPIS_DEMO} episódios")
    O, A, t_col = coletar()
    cont = np.bincount(A, minlength=5)
    print(f"    {len(O)} pares (obs, ação) em {t_col:.1f} s | distribuição das ações: " +
          ", ".join(f"{H.ACOES[i]} {100 * c / len(A):.1f} %" for i, c in enumerate(cont)))

    print("\n(2) Treino do Behavioral Cloning (MLP 25-256-256-5)")
    net, hist, t_bc = treinar_bc(O, A)
    for ep, a_tr, a_va, l_va in hist[::10] + [hist[-1]]:
        print(f"    época {ep:2d}: acurácia treino {100 * a_tr:.1f} %, validação {100 * a_va:.1f} % (loss {l_va:.3f})")
    print(f"    treino em {t_bc:.1f} s")

    print("\n(3) Avaliação com as mesmas métricas (20 episódios, sementes 1000-1019)")
    r_esp = H.avaliar(H.especialista)
    r_bc = H.avaliar(agente_bc(net))
    # melhor agente RL do Ex. 3A = maior recompensa média de avaliação entre os checkpoints de PPO e DQN
    cand = {}
    for alg, cls in (("ppo", PPO), ("dqn", DQN)):
        for qual in ("best_model", "final_model"):
            m = cls.load(os.path.join(MODELS, f"ex3a_{alg}", qual), device="cpu")
            cand[(alg, qual)] = (H.avaliar(agente_sb3(m)), m)
    (alg_b, qual_b), (r_rl, m_rl) = max(cand.items(), key=lambda kv: kv[1][0]["rew_mean"])
    t_rl = json.load(open(os.path.join(MODELS, f"ex3a_{alg_b}", "tempo_treino.json")))["segundos"]
    print(f"    melhor agente RL do Ex. 3A: {alg_b.upper()} ({qual_b})")

    print("\n(4) Fine-tuning BC -> RL (PPO com ator inicializado pelo BC)")
    ft, r0, s0, t_ft = fine_tuning(net)
    r_ft = H.avaliar(agente_sb3(PPO.load(os.path.join(MODELS, "ex3b_bcppo", "final_model"), device="cpu")))
    r_ftb = H.avaliar(agente_sb3(PPO.load(os.path.join(MODELS, "ex3b_bcppo", "best_model"), device="cpu")))

    cx = {"BC": "baixa: aprendizado supervisionado (~60 linhas), 3 hiperparâmetros; exige especialista + dados rotulados",
          "RL": "alta: simulador + recompensa bem projetada, ~10 hiperparâmetros sensíveis, 100k interações",
          "FT": "alta: BC + RL + transferência de pesos + pré-treino do crítico",
          "ES": "média: regras escritas à mão (FSM), precisa do estado privilegiado do simulador"}
    linhas = [
        ["Behavioral Cloning (TP3 Q3, reimplementado)", r_bc, t_col + t_bc, f"{len(O)} demos", cx["BC"]],
        [f"RL - {alg_b.upper()} ({'melhor checkpoint' if qual_b == 'best_model' else 'final'}, Ex. 3A)", r_rl, t_rl,
         "100 000 steps", cx["RL"]],
        ["BC -> RL (PPO fine-tuning, final)", r_ft, t_col + t_bc + t_ft, f"{len(O)} demos + {FT_STEPS} steps", cx["FT"]],
        ["BC -> RL (PPO fine-tuning, melhor checkpoint)", r_ftb, t_col + t_bc + t_ft, "idem", cx["FT"]],
        ["Especialista por regras (demonstrador)", r_esp, 0.0, "-", cx["ES"]],
    ]
    print("\nTabela comparativa BC x RL (20 episódios, mesmas sementes)")
    table(["agente", "recompensa média", "colisões (%)", "velocidade média (km/h)", "tempo de treino (min)",
           "dados", "complexidade de implementação"],
          [[l_[0], l_[1]["rew_mean"], l_[1]["col_rate"], l_[1]["speed"], l_[2] / 60, l_[3], l_[4]] for l_ in linhas],
          [None, "{:.2f}", "{:.0f}", "{:.1f}", "{:.1f}", None, None])
    with open(os.path.join(OUT, "ex3b_comparacao.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["agente", "recompensa_media", "recompensa_desvio", "taxa_colisoes_pct", "velocidade_media_kmh",
                    "tempo_treino_min", "dados", "complexidade"])
        for l_ in linhas:
            w.writerow([l_[0], round(l_[1]["rew_mean"], 3), round(l_[1]["rew_std"], 3), l_[1]["col_rate"],
                        round(l_[1]["speed"], 2), round(l_[2] / 60, 2), l_[3], l_[4]])
    melhora = r_ft["rew_mean"] - r_bc["rew_mean"]
    print(f"\nFine-tuning BC -> RL: recompensa {r_bc['rew_mean']:.2f} (BC) -> {r_ft['rew_mean']:.2f} (BC+PPO final) / "
          f"{r_ftb['rew_mean']:.2f} (melhor checkpoint); colisões {r_bc['col_rate']:.0f} % -> {r_ft['col_rate']:.0f} %"
          f" -> {'HOUVE melhora' if melhora > 0 else 'NÃO houve melhora'} ({melhora:+.2f})")
    plot_ft(os.path.join(OUT, "ex3b_finetuning.png"), r0, s0, r_bc["rew_mean"], r_esp["rew_mean"])
    print("gráfico: outputs/ex3b_finetuning.png | tabela: outputs/ex3b_comparacao.csv")
    tee.close()

# =====================================================================================================
# EM QUAIS CENÁRIOS CADA ABORDAGEM É PREFERÍVEL EM SISTEMAS AUTÔNOMOS REAIS
# * Behavioral Cloning: quando há MUITOS dados de motoristas humanos (frotas, como Tesla/Wayve/comma.ai)
#   e a tarefa é "dirigir como um humano" em condições cobertas pelos dados (rodovia, faixa, distância de
#   seguimento). É barato, estável (aprendizado supervisionado, sem simulador e sem projetar recompensa) e
#   seguro de treinar (nenhuma exploração no mundo real). Falha fora da distribuição: pequenos erros
#   levam o carro a estados que o especialista nunca visitou (erro composto ~ O(εT²)); por isso precisa de
#   aumento de dados (câmeras laterais / perturbações, DAgger) e de uma camada de segurança por regras.
# * RL: quando existe um SIMULADOR fiel e o objetivo pode ser escrito como recompensa - otimizar
#   estratégia em interações (merge, rotatórias, negociação com outros agentes), superar o demonstrador
#   ou treinar em cenários raros/perigosos impossíveis de coletar no mundo real. Custa muitas interações,
#   é sensível a hiperparâmetros e à recompensa (pode aprender atalhos indesejados) e a transferência
#   sim-real é um problema; no carro real só com política fixa + verificação formal/monitor de segurança.
# * BC -> RL (o mais usado na prática, ex. AlphaStar, CIMRL, Waymo "imitation + RL"): o BC dá uma política
#   inicial razoável e segura e o RL corrige os casos fora da distribuição e otimiza o objetivo, com muito
#   menos interações do que do zero. Exige cuidado (crítico pré-treinado, lr baixo, regularização KL para
#   a política BC) para o RL não destruir a inicialização no começo.
# * Em produção, nenhuma das políticas aprendidas age sozinha: a decisão passa por um planejador/controle
#   clássico (como a FSM + PID dos Ex. 1 e 4) e por um envelope de segurança (RSS, AEB) com regras
#   verificáveis - exigência da ISO 21448 (SOTIF) e da UNECE R157.
# =====================================================================================================
