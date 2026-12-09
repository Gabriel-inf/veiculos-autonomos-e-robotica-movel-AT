"""Componentes do TP3 reutilizados no AT: controlador PID (Q4a), trajetória spline de mudança de faixa (Q4b)
e política de Behavioral Cloning (Q3).

OBSERVAÇÃO DE PROVENIÊNCIA: a pasta do TP3 do DR4 não estava disponível na máquina em que o AT foi
desenvolvido. Os três componentes foram reescritos aqui com a mesma interface conceitual pedida no TP3
(PID com anti-windup e derivada filtrada; spline quíntica de mudança de faixa; MLP de BC sobre a observação
cinemática do highway-env). O modelo BC é treinado no Ex. 3B a partir de demonstrações coletadas pelo
próprio pipeline do aluno (ver coleta_demos.py / ex3b.py).
"""
import math

import numpy as np


# ======================================================================================= TP3 Q4a: PID
class PID:
    """PID discreto de posição com:
      * anti-windup por integração condicional (o integrador só acumula quando a saída NÃO está saturada,
        ou quando o erro tira a saída da saturação) + limite explícito do termo integral;
      * derivada sobre a MEDIÇÃO quando `measurement` é passado (sem "derivative kick" quando a referência
        muda em degrau, p.ex. ao trocar a faixa-alvo) e filtro passa-baixa de 1ª ordem (tau_d);
      * derivada EXTERNA opcional (d_error): no ACC o termo D é a velocidade relativa medida pelo radar,
        mais limpa do que derivar numericamente a distância.
    """

    def __init__(self, kp, ki=0.0, kd=0.0, dt=0.1, out_min=-math.inf, out_max=math.inf, i_limit=math.inf,
                 tau_d=0.0):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.out_min, self.out_max, self.i_limit, self.tau_d = out_min, out_max, i_limit, tau_d
        self.reset()

    def reset(self):
        self.i = 0.0
        self.prev = None     # erro (ou medição) anterior
        self.d = 0.0

    def step(self, error, measurement=None, d_error=None):
        # termo derivativo
        if d_error is not None:
            d_raw = d_error
        else:
            x = -measurement if measurement is not None else error   # d(e)/dt = -d(y)/dt se ref constante
            d_raw = 0.0 if self.prev is None else (x - self.prev) / self.dt
            self.prev = x
        a = self.dt / (self.tau_d + self.dt) if self.tau_d > 0 else 1.0
        self.d += a * (d_raw - self.d)
        # saída sem o novo incremento integral
        u_pi = self.kp * error + self.ki * self.i + self.kd * self.d
        # integração condicional (anti-windup)
        sat_hi, sat_lo = u_pi >= self.out_max, u_pi <= self.out_min
        if not ((sat_hi and error > 0) or (sat_lo and error < 0)):
            self.i = float(np.clip(self.i + error * self.dt, -self.i_limit, self.i_limit))
        u = self.kp * error + self.ki * self.i + self.kd * self.d
        return float(np.clip(u, self.out_min, self.out_max))


# =========================================================================== TP3 Q4b: spline de troca
class LaneChangeSpline:
    """Trajetória lateral y(s) de mudança de faixa por polinômio QUÍNTICO (spline de 1 segmento, classe C2)
    entre o estado inicial (y0, y0', y0'') e o final (y1, 0, 0) num comprimento longitudinal L.

    O quíntico com essas 6 condições de contorno é a curva de MÍNIMO JERK lateral; a curvatura começa e
    termina contínua (sem degrau de esterçamento), ao contrário de uma reta/rampa ou de uma cúbica com
    curvatura livre nas pontas. L = v * T_lc (T_lc ~ 4-6 s em rodovia, ISO 11270/ R157 >= 3 s).
    s é a distância longitudinal percorrida desde o início da manobra (m).
    """

    def __init__(self, y0, y1, L, dy0=0.0, ddy0=0.0):
        self.y0, self.y1, self.L = float(y0), float(y1), max(float(L), 1.0)
        L = self.L
        A = np.array([[L ** 3, L ** 4, L ** 5],
                      [3 * L ** 2, 4 * L ** 3, 5 * L ** 4],
                      [6 * L, 12 * L ** 2, 20 * L ** 3]])
        b = np.array([y1 - (y0 + dy0 * L + ddy0 * L ** 2 / 2), -(dy0 + ddy0 * L), -ddy0])
        a3, a4, a5 = np.linalg.solve(A, b)
        self.c = np.array([y0, dy0, ddy0 / 2, a3, a4, a5])   # y = sum c_k s^k

    def _s(self, s):
        return np.clip(s, 0.0, self.L)

    def y(self, s):
        s = self._s(s)
        return float(sum(c * s ** k for k, c in enumerate(self.c)))

    def dy(self, s):
        s = self._s(s)
        return float(sum(k * c * s ** (k - 1) for k, c in enumerate(self.c) if k >= 1))

    def ddy(self, s):
        s = self._s(s)
        return float(sum(k * (k - 1) * c * s ** (k - 2) for k, c in enumerate(self.c) if k >= 2))

    def done(self, s):
        return s >= self.L

    def points(self, n=50):
        s = np.linspace(0, self.L, n)
        return s, np.array([self.y(v) for v in s])


# =============================================================================== TP3 Q3: BC (MLP)
def make_bc_net(n_in=25, n_out=5, hidden=(256, 256)):
    """MLP da política de Behavioral Cloning. Arquitetura IDÊNTICA ao ator do PPO do SB3 com
    net_arch=dict(pi=[256, 256]) e ativação Tanh: assim os pesos do BC podem ser copiados camada a camada
    para a política do PPO (fine-tuning BC->RL, Ex. 3B)."""
    import torch.nn as nn
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def bc_to_ppo(bc_net, ppo_model):
    """Copia os pesos do MLP de BC para o ator do PPO (mlp_extractor.policy_net + action_net)."""
    import torch
    lin_bc = [m for m in bc_net if isinstance(m, torch.nn.Linear)]
    lin_pi = [m for m in ppo_model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    assert len(lin_bc) == len(lin_pi) + 1, "arquiteturas incompatíveis"
    with torch.no_grad():
        for src, dst in zip(lin_bc[:-1], lin_pi):
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
        ppo_model.policy.action_net.weight.copy_(lin_bc[-1].weight)
        ppo_model.policy.action_net.bias.copy_(lin_bc[-1].bias)
