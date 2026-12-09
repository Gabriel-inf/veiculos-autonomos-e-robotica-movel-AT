"""Configuração do highway-v0 para o Ex. 3 (RL x BC) + avaliação padronizada + especialista por regras.

Ambiente: "highway-v0" com
  * observação CINEMÁTICA dos 5 veículos mais próximos (o ego + 4 vizinhos), features presence/x/y/vx/vy
    normalizadas e relativas ao ego -> vetor de 25 valores;
  * ação DISCRETA de 5 meta-ações: 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER;
  * recompensa padrão do highway-env (velocidade alta 0,4, faixa da direita 0,1, colisão -1, normalizada).
Parâmetros de simulação iguais aos do highway-fast-v0 (3 faixas, 20 veículos, 30 s, simulação a 5 Hz):
com a configuração padrão (4 faixas, 50 veículos, 15 Hz) o highway-v0 roda a ~1 step/s nesta máquina
(medido), o que daria ~28 h por algoritmo para 100 000 steps; com esta configuração são ~28 steps/s por
processo. A avaliação (20 episódios) usa SEMPRE as mesmas 20 sementes para todos os agentes.
"""
import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np

ENV_ID = "highway-v0"
ACOES = ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"]
CONFIG = {
    "observation": {"type": "Kinematics", "vehicles_count": 5, "features": ["presence", "x", "y", "vx", "vy"],
                    "normalize": True, "absolute": False, "order": "sorted"},
    "action": {"type": "DiscreteMetaAction"},
    "lanes_count": 3, "vehicles_count": 20, "duration": 30, "simulation_frequency": 5, "policy_frequency": 1,
    "ego_spacing": 1.5, "collision_reward": -1, "right_lane_reward": 0.1, "high_speed_reward": 0.4,
    "reward_speed_range": [20, 30], "normalize_reward": True,
}
SEEDS_AVAL = list(range(1000, 1020))      # 20 episódios de avaliação, iguais para todos


def make_env(render_mode=None):
    return gym.make(ENV_ID, config=CONFIG, render_mode=render_mode)


def avaliar(agente, n=20, seeds=SEEDS_AVAL, render_mode=None, on_frame=None):
    """agente(obs, env) -> ação. Devolve dict com recompensa média, velocidade média, taxa de colisão etc."""
    env = make_env(render_mode)
    R, V, C, Lens = [], [], [], []
    for ep in range(n):
        obs, info = env.reset(seed=seeds[ep])
        done, tot, vs, k = False, 0.0, [], 0
        crashed = False
        while not done:
            a = agente(obs, env)
            obs, r, term, trunc, info = env.step(a)
            tot += r
            vs.append(info["speed"])
            crashed |= bool(info.get("crashed", False))
            k += 1
            done = term or trunc
            if on_frame is not None:
                on_frame(env, ep, k, info)
        R.append(tot)
        V.append(np.mean(vs))
        C.append(crashed)
        Lens.append(k)
    env.close()
    return dict(rew_mean=float(np.mean(R)), rew_std=float(np.std(R)), speed=float(np.mean(V)) * 3.6,
                col_rate=100 * float(np.mean(C)), len=float(np.mean(Lens)), rewards=R)


# ===================================================================================== especialista
def especialista(obs, env):
    """Motorista por REGRAS (mesma lógica de decisão da FSM do Ex. 1, traduzida para as meta-ações):
    usa o estado do simulador (radar/câmera ideais), como um especialista "privilegiado".
      * veículo à frente perto e se aproximando -> muda de faixa se a adjacente estiver livre, senão SLOWER;
      * faixa da direita livre e sem ninguém lento à frente nela -> LANE_RIGHT (regra de manter a direita);
      * pista livre -> FASTER até a velocidade máxima; senão IDLE.
    """
    e = env.unwrapped
    ego, road = e.vehicle, e.road
    _f, _t, i = ego.lane_index
    n_l = len(road.network.graph[_f][_t])
    v = ego.speed

    def viz(idx):
        lane = road.network.get_lane(idx)
        s = lane.local_coordinates(ego.position)[0]
        fr, rr = road.neighbour_vehicles(ego, idx)
        fg = lane.local_coordinates(fr.position)[0] - s - 5 if fr else np.inf
        rg = s - lane.local_coordinates(rr.position)[0] - 5 if rr else np.inf
        fv = fr.speed - v if fr else 0.0
        rv = rr.speed - v if rr else 0.0
        return fg, fv, rg, rv

    fg, fv, _, _ = viz((_f, _t, i))
    seguro = 8 + 1.2 * v                       # distância de segurança (s) ~ time gap 1,2 s
    ttc = fg / -fv if fv < -0.1 else np.inf

    def livre(d, need_front):
        j = i + d
        if not 0 <= j < n_l:
            return False, -np.inf
        f2, fv2, r2, rv2 = viz((_f, _t, j))
        rttc = r2 / rv2 if rv2 > 0.1 else np.inf
        return (f2 > need_front and r2 > 8 and rttc > 3.0), f2

    if fg < seguro or ttc < 4.0:
        opts = [(f, d) for d in (-1, 1) for ok, f in [livre(d, max(fg + 10, 20))] if ok]
        if opts:
            return 0 if max(opts)[1] < 0 else 2
        return 4                                # SLOWER
    ok_r, f_r = livre(1, 50)
    if ok_r and fg > seguro:
        return 2
    if fg > 1.5 * seguro and v < 29:
        return 3                                # FASTER
    return 1                                    # IDLE
