# AT – Veículos Autônomos e Robótica Móvel (DR4): níveis SAE, agente modular, SLAM, RL × BC e arquitetura L4

Autor: Gabriel Cruz. Todos os números deste relatório foram copiados dos logs em `logs/` e dos CSV/JSON em `outputs/`. Cada script grava em `logs/<script>.txt` tudo o que imprime no terminal (classe `Tee` de `common.py`), e esses arquivos são as evidências de terminal.

## 0. Ambiente, instalação e execução

### 0.1 Máquinas usadas

O AT foi feito em duas máquinas, ambas com **PyTorch em CPU** (as GPUs não foram usadas, para os tempos serem comparáveis com os TPs):

| Máquina | Hardware | Exercícios executados |
|---|---|---|
| Notebook (Windows 11) | Intel Core i5-12450HX, RTX 3050 6 GB (não usada) | 1A, 2A, 2B, 3A |
| Desktop (Ubuntu 26.04) | AMD Ryzen 5 3600XT (6 núcleos/12 threads), 15 GB, GTX 1660 (não usada) | 1B, 3B, 4A |

Os resultados de **lógica** (transições da FSM, drift, erro do SLAM, recompensas, colisões) não dependem da máquina. Os resultados de **tempo** (latência, FPS, minutos de treino) dependem dela, por isso cada tabela de tempo diz onde foi medida. O treino do Ex. 3A (notebook) gerou os modelos em `models/ex3a_*`, que o Ex. 3B (desktop) carregou sem retreinar.

### 0.2 Instalação

O MetaDrive 0.4.x só publica *wheels* até o Python 3.11, então todo o AT roda num ambiente Python 3.11 (o mesmo para os três simuladores):

```bash
# 1) uv (gerenciador de ambientes/pacotes) e Python 3.11
pip install uv                      # ou: curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 ~/.venvs/dr4at
source ~/.venvs/dr4at/bin/activate  # Windows: ~\.venvs\dr4at\Scripts\activate

# 2) PyTorch em CPU (antes do resto, para o ultralytics não puxar a versão CUDA)
uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

# 3) highway-env, MetaDrive, Stable Baselines3 e o resto
uv pip install -r requirements.txt

# 4) testes rápidos dos três ambientes
python -c "import gymnasium as gym, highway_env; e=gym.make('highway-v0'); e.reset(); print('highway-env ok')"
python -c "from metadrive.envs.metadrive_env import MetaDriveEnv; e=MetaDriveEnv(); e.reset(); e.close(); print('MetaDrive ok')"   # baixa os assets na 1ª vez
python -c "import stable_baselines3; print('SB3', stable_baselines3.__version__)"
```

Versões testadas: Python 3.11.18, highway-env 1.12.2, gymnasium 1.4.0, metadrive-simulator 0.4.3 (panda3d 1.10.13), stable-baselines3 2.9.2, torch 2.15.0+cpu, ultralytics 8.4.231, open3d 0.20.0, OpenCV 5.1, numpy 2.4.6. No Windows, use `set PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8 = "1"`) para os acentos do terminal.

### 0.3 Execução (sempre de dentro da pasta `at/`)

| Script | O que faz | Tempo |
|---|---|---|
| `python ex1a.py` | FSM L2 × L3 no highway-env, 500 steps cada + 5 sementes extras; Gantt, vídeos e log de transições (`--show` abre a janela) | ~1 min |
| `python ex1b.py` | agente modular no MetaDrive, 3 episódios × 300 steps, latência por módulo (`--render` abre a janela 3D) | ~2,5 min |
| `python gerar_ex1b_notebook.py` | gera e executa o `ex1b.ipynb` (diagrama de blocos, tabelas, gargalo) a partir das saídas do `ex1b.py` | ~30 s |
| `python ex2a.py` | LiDAR 2D simulado + ICP (numpy e open3d), mapa acumulado e drift | ~10 s |
| `python ex2b.py` | EKF-SLAM com cantos sobre os scans do `ex2a.py` | ~10 s |
| `python ex3a.py` | treina PPO e DQN (100 000 steps cada) e avalia em 20 episódios (`--so-avaliar` reaproveita os modelos) | ~45 min |
| `python ex3b.py` | coleta demonstrações, treina o BC, compara com o melhor RL e faz o fine-tuning BC → PPO (50 000 steps) | ~13 min |
| `python ex4a.py` | agente final, 5 episódios × 500 steps com pedestres; ep. 1 com janela 3D e vídeo de tela (`--sem-janela` roda tudo sem janela) | ~6 min |

Organização: `ex*.py` (um por item), módulos compartilhados (`fsm.py`, `agente_md.py`, `md_utils.py`, `tp1_lane.py`, `tp3_componentes.py`, `lidar_sim.py`, `hw_config.py`, `common.py`), `outputs/` (figuras, vídeos, CSV), `logs/` (terminal), `models/` (modelos SB3 e BC), `data/` (demonstrações do especialista), `ex1b.ipynb` e `ex4b_arquitetura_L4.md`.

**Leitura sem instalar nada:** `relatorio.html`, `ex4b_arquitetura_L4.html` e `ex1b.html` abrem no navegador com todas as figuras (gerados por `python gerar_relatorio_html.py`). Por causa do limite de 20 MB do Moodle, alguns arquivos do ZIP foram recomprimidos ou ficaram só no GitHub (ver o fim do relatório); o ZIP é gerado a partir desta pasta por `python gerar_zip_moodle.py`.

### 0.4 Observações que valem para todo o AT

- **Componentes do TP3.** A pasta do TP3 não estava disponível nas máquinas usadas. O PID (Q4a), a spline de mudança de faixa (Q4b) e o MLP de Behavioral Cloning (Q3) foram reescritos em `tp3_componentes.py`, com a mesma interface pedida no TP3: PID com anti-windup e derivada filtrada, spline quíntica de mínimo jerk e MLP 25-256-256-5. O detector de faixas é o do TP1 (`tp1_lane.py`), e o YOLOv8n e o fluxo óptico vêm do TP2.
- **highway-env "rápido".** Com a configuração padrão (4 faixas, 50 veículos, 15 Hz) o `highway-v0` rodava a ~1 step/s no notebook, ou seja, ~28 h por algoritmo no Ex. 3. Os Ex. 3A/3B usam o `highway-v0` com os parâmetros do `highway-fast-v0` (3 faixas, 20 veículos, 5 Hz), o que mantém o ambiente e a observação pedidos e roda a ~28 steps/s por processo.
- **BEV do MetaDrive recalibrada.** No TP2 a BEV cobria ±3,2 m × 8–38 m. Em malha fechada, nas curvas de R ≈ 25–60 m do MetaDrive, a linha sai da janela antes de 15 m e o ajuste degenera. A janela passou para ±4 m × 8–24 m, calibrada pela geometria real da câmera simulada (`md_utils.bev_src`). O algoritmo do TP1 é o mesmo; só a calibração muda.

---

## Exercício 1 — Níveis SAE e arquitetura percepção → planejamento → execução

### 1A – FSM de condução L2 × L3 no highway-env (`ex1a.py`, `fsm.py`)

**O que foi implementado.**

- **L2 = LKA + ACC com o PID do TP3.** O LKA é um PID sobre o erro lateral. A saída é uma aceleração lateral desejada, convertida em esterçamento pelo modelo de bicicleta (equivale a escalonar o ganho com 1/v², então a mesma sintonia vale de 10 a 35 m/s). O ACC tem dois PIDs arbitrados por mínimo: um de velocidade e outro de distância com intervalo de tempo constante (d = 5 m + 1,5 s·v). O termo D do PID de distância é a velocidade relativa do "radar". A saída é limitada a [−3,5; +2] m/s² (ISO 15622).
- **L3 = L2 + troca de faixa automática por velocidade mínima.** Se o ego fica abaixo de 85 % da velocidade de cruzeiro por 2 s atrás de um veículo mais lento, e a faixa adjacente está livre à frente e atrás (com TTC do veículo que vem por trás ≥ 3 s), a FSM entra em ULTRAPASSAR. A referência lateral vira a spline quíntica do TP3, com L = 4 s·v. Depois, quando a faixa de origem fica livre, a FSM faz o retorno.
- **FSM com 4 estados** (`fsm.py`, compartilhada com o Ex. 1B/4A):
  - `SEGUIR_FAIXA → FREAR_EMERGENCIA` se TTC < 2 s, se a desaceleração necessária v_rel²/2(gap − 2 m) passar de 3,5 m/s² ou se gap < 3 m;
  - `FREAR → PARADO` quando v < 0,3 m/s;
  - `PARADO → SEGUIR` quando o líder se afasta;
  - `SEGUIR → ULTRAPASSAR` só em L3;
  - histerese e tempos mínimos em todas as transições, para evitar oscilação.
- **Cenário reprodutível.** highway-v0, 3 faixas, 40 veículos IDM/MOBIL, 10 Hz, 500 steps. Para exercitar FREAR_EMERGENCIA e PARADO, há um incidente programado: em t = 35 s o veículo da frente freia a 6 m/s² até parar, fica parado 6 s e volta a andar. L2 e L3 rodam com a mesma semente e o mesmo incidente.

**Resultados** (notebook; `logs/ex1a.txt`):

| nível | v média (km/h) | distância (m) | mudanças de faixa | frenagens de emergência | TTC mín (s) | colisão | % SEGUIR | % ULTRAPASSAR | % FREAR | % PARADO |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 | 62,5 | 867 | 0 | 1 | 1,88 | não | 84,6 | 0,0 | 3,2 | 12,2 |
| L3 | 63,7 | 885 | 1 | 1 | 1,97 | não | 77,2 | 7,8 | 3,0 | 12,0 |
| L2, 5 sementes extras | 51,1 | 710 (média) | 0 | 4 | 1,93 | 0/5 | 87,7 | 0,0 | 2,1 | 10,2 |
| L3, 5 sementes extras | 50,7 | 704 (média) | 5 | 6 | 1,93 | 0/5 | 80,7 | 8,4 | 2,2 | 8,8 |

Log de transições do L3 (terminal):

```
t=  21.3s      SEGUIR_FAIXA -> ULTRAPASSAR      | v=18.6 < v_min=25.5 m/s por 2s atrás de veículo a 36 m (v_rel -1.2); faixa esquerda livre: frente 60m (mín 46), trás 12m
t=  25.2s       ULTRAPASSAR -> SEGUIR_FAIXA     | mudança de faixa concluída
t=  35.0s  [INCIDENTE] veículo à frente (gap 32.6 m, 16.9 m/s) freia a 6 m/s² até parar e fica parado 6 s
t=  37.8s      SEGUIR_FAIXA -> FREAR_EMERGENCIA | ameaça frontal: TTC=1.97s<2.0s (gap 17.8 m, v_rel -9.0 m/s)
t=  39.3s  FREAR_EMERGENCIA -> PARADO           | v=0.16 m/s < 0.3 (gap 10.6 m)
t=  45.3s            PARADO -> SEGUIR_FAIXA     | veículo da frente saiu (gap 13.8 m, v_rel +4.5 m/s)
```

A spline foi seguida com erro lateral médio de 0,075 m (máximo 0,139 m) nos 39 steps de ULTRAPASSAR.

**Evidências:** Gantt dos estados L2 × L3 em `outputs/ex1a_gantt.png`; feed do highway-env com a FSM ativa em `outputs/ex1a_feed_L2.mp4` e `outputs/ex1a_feed_L3.mp4`; um quadro de cada estado em `outputs/ex1a_estado_<nível>_<estado>.jpg`; registro por step em `outputs/ex1a_registro_L2.csv` e `_L3.csv`.

![Gantt L2 x L3](outputs/ex1a_gantt.png)

![Estados da FSM no L3](outputs/ex1a_estados_L3.jpg)

*Um quadro de cada estado no episódio L3, com o estado da FSM no HUD: SEGUIR_FAIXA, ULTRAPASSAR (spline), FREAR_EMERGENCIA e PARADO.*

**L2 × L3: por que a diferença é crítica.** O comentário completo está no início do `ex1a.py`. Em resumo:

- **Quem dirige.** Em L2 o motorista continua executando a tarefa de condução e supervisiona o tempo todo. Em L3 o sistema executa toda a tarefa dentro do ODD, inclusive decidir a ultrapassagem.
- **Responsabilidade.** Em L2, um acidente é responsabilidade do motorista. Em L3, com o sistema ativo, ela passa ao fabricante (UNECE R157, StVG alemão §1a/1b). Por isso o log de transições funciona como o registrador DSSAD exigido.
- **Segurança.** Em L2 o humano é a redundância, e o sistema pode simplesmente desligar (*fail-silent*). Em L3 o sistema precisa ser *fail-operational* durante os ~10 s de retomada, com sensores redundantes e manobra de risco mínimo.
- **No experimento.** O L2 fica atrás do veículo lento até o humano agir. O L3 ultrapassa sozinho, e a checagem da faixa adjacente passa a ser uma decisão crítica sem ninguém para vetá-la.

### 1B – Arquitetura modular percepção → planejamento → execução no MetaDrive (`ex1b.py`, `agente_md.py`, `md_utils.py`, `ex1b.ipynb`)

**Diagrama de blocos** (gerado no `ex1b.ipynb`, com a latência média medida de cada módulo):

![Diagrama de blocos](outputs/ex1b_diagrama_blocos.png)

O agente dirige só com a câmera frontal (1280×720). Nenhuma posição de veículo do simulador entra na decisão, exceto o radar de ponto cego e o mapa descritos abaixo.

| Camada | Componente | Origem |
|---|---|---|
| Percepção | detector de faixas: BEV + HLS/Sobel + janelas deslizantes + polinômio, com rastreamento entre quadros e modelo de faixa paralela (`md_utils.LaneTracker`) | TP1 Q3 |
| Percepção | YOLOv8n (COCO) → veículos e pedestres. A distância vem da homografia do solo (base da caixa levada à BEV métrica), e a faixa de cada objeto vem dos polinômios das linhas. Gap e velocidade relativa do líder passam por um filtro α-β | TP2 Q4 |
| Percepção | velocidade do ego por fluxo óptico (Shi-Tomasi + Lucas-Kanade ida e volta na BEV, ignorando cantos sobre veículos), validada por voto contra o hodômetro | TP2 Q3b |
| Planejamento | FSM do Ex. 1A (SEGUIR / ULTRAPASSAR / FREAR / PARADO) + spline quíntica de mudança de faixa | Ex. 1A + TP3 Q4b |
| Planejamento | HD map: existência de faixa vizinha, nenhuma troca de faixa se houver curva dentro do comprimento da manobra, velocidade de curva (a_lat ≤ 3 m/s²) planejada antes de a curva aparecer na câmera; curvatura de reserva quando a câmera perde a faixa; radar de ponto cego simulado (a câmera frontal não vê quem vem por trás) | sensores de série de carros com troca de faixa automática |
| Execução | PID lateral sobre o erro a 12 m + feedforward da curvatura na posição do carro; PID longitudinal (ACC de velocidade e de distância, arbitrados por mínimo) | TP3 Q4a |

**Execução:** `python ex1b.py`, com 3 episódios × 300 steps (mapa `SCSSCSSCSS` com 3 retas e curvas de R = 20–60 m, sementes 0, 1 e 2, tráfego 0,15). Roda *headless*, e a latência de cada módulo é medida com `time.perf_counter()` em todo step (desktop Ryzen 5 3600XT, PyTorch CPU, sem outros processos pesados; ~2 min no total).

**Métricas dos episódios** (`logs/ex1b.txt`, `outputs/ex1b_episodios.csv`):

| episódio | steps | fim | latência média (ms) | P95 (ms) | FPS do pipeline | colisões | distância (m) | v média (km/h) | % do tempo com o corpo na faixa | erro lateral real (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (semente 0) | 300 | completo | 59,0 | 64,5 | 16,9 | 0 | 298 | 35,7 | 100,0 | 0,09 |
| 2 (semente 1) | 300 | completo | 54,6 | 58,7 | 18,3 | 0 | 201 | 24,1 | 85,7 (100 fora de manobra) | 0,34* |
| 3 (semente 2) | 300 | completo | 56,4 | 61,7 | 17,7 | 0 | 190 | 22,8 | 100,0 | 0,05 |
| **média/total** | 900 | **3/3** | **56,7** | 62,3 | **17,6** | **0 (0 colisões/km)** | **230** | 27,5 | 95,2 (100 fora de manobra) | 0,16 |

\* inclui as mudanças de faixa, durante as quais o carro está, por definição, entre duas faixas. Fora das manobras, o erro lateral médio dos 3 episódios é de 0,08 m.

- **Taxa de colisões: 0 em 3 episódios.**
- **Ultrapassagem no episódio 2.** Preso atrás de um veículo lento (4,6 m/s < v_min = 10 m/s), o carro ultrapassou pela esquerda (t = 5,4–10,4 s) e fez a curva mais fechada (R ≈ 20 m) na faixa interna.
- **Retorno abortado e refeito.** Em t = 22,1 s o carro iniciou o retorno à faixa de origem, e 0,1 s depois o radar de ponto cego viu um carro emparelhando: a manobra foi **abortada** antes de cruzar a linha (item 9 abaixo). O retorno foi refeito em t = 23,6–29,0 s, com 20 m livres atrás.
- **Fluxo óptico.** Estimou a velocidade com erro médio de 3,5 km/h (11–20 %) e foi a fonte usada em 74–92 % dos steps; no restante, o voto de plausibilidade caiu para o hodômetro.
- **Detector de faixas.** Deu faixa válida em 94 % dos quadros.

**Latência por módulo** (900 steps):

| módulo | média (ms) | mediana | P95 | máx | % do pipeline |
|---|---|---|---|---|---|
| **YOLOv8n** | **26,0** | 25,5 | 28,7 | 109,0 | **45,9** |
| faixas | 21,2 | 21,1 | 24,1 | 29,0 | 37,3 |
| fluxo óptico | 9,0 | 8,9 | 10,9 | 14,5 | 15,9 |
| planejamento (FSM + spline + mapa) | 0,40 | 0,39 | 0,44 | 0,65 | 0,7 |
| controle (PID) | 0,03 | 0,04 | 0,04 | 0,06 | 0,1 |
| **pipeline completo** | **56,7** | 56,3 | 62,3 | 147,4 | 100 |
| (simulador: física + render, fora do pipeline) | 42,0 | 41,8 | 60,1 | 85,1 | – |

![Latência por módulo](outputs/ex1b_latencia.png)

**Gargalo de latência: a percepção, e dentro dela o YOLOv8n (46 % do pipeline).** A discussão completa está na seção 5 do `ex1b.ipynb`.

- **Planejamento e controle somam menos de 0,5 ms (< 1 %).** A FSM avalia meia dúzia de desigualdades, e o PID é aritmética escalar.
- **Toda a latência está em processar pixels.**
  - YOLO: CNN de 8,7 GFLOPs em CPU.
  - Faixas: `warpPerspective`, HLS, Sobel e morfologia em 1280×720.
  - Fluxo: LK piramidal em 640×360.
- **Consequência.** A 17,6 FPS a decisão usa um quadro de 57 ms atrás, ou seja, 0,7 m a 45 km/h. No simulador isso não aparece, porque o MetaDrive espera o agente, mas num carro real em CPU o orçamento de 100 ms (10 Hz) ficaria apertado no P99.
- **Como reduzir:**
  - YOLO em GPU com TensorRT FP16 (poucos ms);
  - rodar os três ramos da percepção em paralelo, para a latência ser a do ramo mais lento e não a soma;
  - YOLO a cada 2–3 quadros, com as caixas propagadas pelo α-β;
  - BEV em meia resolução.

**Robustez do agente: o que foi preciso mudar.** O detector de faixas quadro a quadro do TP1 não basta em malha fechada. Os problemas abaixo foram diagnosticados passo a passo (`dev/trace_episodio.py`) e corrigidos, cada um com a justificativa no código:

1. **Rastreamento e modelo de faixa paralela.** Busca ao redor do polinômio anterior, predito pelo movimento do ego (modelo de bicicleta). As duas linhas são ajustadas em conjunto com forma comum. Portas de plausibilidade: largura, curvatura e continuidade.
2. **Largura perpendicular.** Em curva fechada as linhas cruzam a BEV inclinadas, e a distância horizontal entre elas é 3,5 m/cos θ ≈ 4 m. Com uma só linha visível, a outra era posta a 3,5 m na horizontal; o ajuste era reprovado na porta de continuidade, e após 6 quadros o reinício pelas janelas deslizantes pegava o par de linhas errado. Era a falha da semente 2 na curva de R = 28 m.
3. **Re-ancoragem só durante manobra.** O desvio na posição do carro é extrapolado 8 m para trás da BEV, e na entrada de uma curva essa extrapolação erra 1,5–2 m. Fora de manobra, isso fazia o rastreador "pular" para a faixa vizinha (semente 1: o carro mirou na faixa do caminhão ao lado).
4. **Curvatura com *preview*.** A curvatura medida na BEV (8–24 m à frente) entra num buffer indexado pela distância percorrida (hodômetro).
   - O feedforward usa a curvatura do ponto onde o carro está, e não a de 14 m à frente.
   - O buffer dá o perfil κ(s) dos próximos 12 m. A referência lateral desconta o arco ∫₀¹² (12 − s)·κ(s) ds, que em curva constante vale 12²/2R.
   - Antes, o desconto usava só a curvatura na posição do carro. Na entrada da curva o ponto a 12 m já estava deslocado para dentro e o carro ainda na reta, então ele virava cedo e cortava a curva por dentro: ~1 m em R = 24 m, e saída de pista quando estava na faixa da esquerda. Com a integral, o desvio máximo na curva mais fechada (R ≈ 20 m) caiu para ~0,45 m.
5. **HD map no planejamento.** Na faixa interna da curva mais fechada (R ≈ 20 m), a linha interna sai da BEV e a curvatura vista pela câmera cai para ~1/3 da real. A velocidade de curva passou a vir do mapa (como no *curve speed assist* de série), e trocas de faixa são proibidas quando uma curva começa antes do fim da manobra.
6. **Pedestres também apagados da máscara de faixas** (achado no Ex. 4A). Na BEV, o corpo de um pedestre atravessando vira um traço longo e quase vertical, que passa no Sobel-X como se fosse linha de faixa. O rastreador "agarrou" o pedestre, e o carro seguiu uma faixa falsa cruzando a pista. As caixas de pedestres do YOLO agora são apagadas junto com as de veículos.
7. **Degradação graciosa quando a câmera perde a faixa** (achado no Ex. 4A, semente 8). Com a faixa perdida, a referência vem do polinômio predito pelo movimento do carro, e numa curva essa previsão se desfaz em poucos quadros. Com o pedestre na entrada da curva, o rastreador se perdeu, reiniciou com a curvatura errada (0,017 contra 0,040 real) e se perdeu de novo. O PID passou a anular o feedforward, e o carro saiu reto da curva. Agora, com a faixa perdida por ≥ 2 quadros, o carro segue a curvatura do HD map em malha aberta (erro lateral 0 para o PID) até a câmera readquirir a faixa.
8. **Referência lateral saturada fora de manobra (±1,2 m).** Quando o rastreador readquire a faixa "pulando" uma faixa inteira, a referência a 12 m saltava para 5–6 m e comandava uma guinada. Nos testes, o normal ficou abaixo de 0,9 m. A saturação limita o efeito de um salto espúrio e ainda corrige um desvio real.
9. **Troca de faixa abortável.** A FSM só inicia a manobra com a faixa-alvo livre atrás (≥ 8 m e TTC ≥ 3 s pelo radar de ponto cego). Mas a ~5 m/s a troca dura ~6 s, e numa execução da semente 1 um carro que vinha devagar atrás acelerou e bateu na lateral do ego. Agora, se a condição deixa de valer antes de o carro cruzar a linha (1ª metade da spline), a manobra é abortada e o carro volta para a faixa de origem, como fazem os sistemas de troca de faixa automática de série. Essa transição é uma opção da FSM ligada só no MetaDrive; o Ex. 1A não muda.

Com essas mudanças, as sementes 0–4 completaram 300/300 steps sem colisão nos testes (as sementes 5–9 ficaram reservadas para o Ex. 4A). Os itens 4, 7, 8 e 9 vieram de falhas que só apareciam em algumas execuções (o MetaDrive não é determinístico entre execuções; ver Limitações). Por isso a execução final registrada foi feita depois de todas as correções.

**Evidências:** `ex1b.ipynb` (já executado, com diagrama, tabelas, gráficos e discussão); feed com HUD em `outputs/ex1b_feed_ep1.mp4`, `ep2`, `ep3` (estado da FSM, caixas do YOLO com distância e faixa, faixa detectada, latências); quadros em `outputs/ex1b_ep*_step*.jpg`; registro por step em `outputs/ex1b_steps.csv`.

![Quadro do agente](outputs/ex1b_ep1_step150.jpg)

---

## Exercício 2 — Mapeamento e localização com LiDAR e SLAM

### 2A – Odometria por ICP com LiDAR 2D simulado (`ex2a.py`, `lidar_sim.py`)

**Decisões.**

- **LiDAR simulado em numpy** (ray casting, 0,4 ms/scan): anel horizontal de um VLP-16 com 360 raios (1°), alcance 100 m e ruído gaussiano σ = 0,05 m. O cenário é um estacionamento subterrâneo de 60 × 40 m com pilares e carros (116 segmentos), justamente o caso sem GPS, num circuito de 119 m com 50 poses. O MetaDrive não foi usado aqui porque o ground truth exato e o controle do ruído são mais simples numa cena sintética.
- **ICP implementado em numpy** em duas variantes:
  - ponto-a-ponto: vizinho mais próximo + SVD (Kabsch);
  - ponto-a-linha: Gauss-Newton sobre a distância à reta tangente, com normal por PCA de 6 vizinhos.
  Os pares são rejeitados com limiar decrescente (2 m → max(0,25 m, 3 × mediana)), e o chute inicial vem de um modelo de velocidade constante. As duas variantes foram conferidas contra o `open3d.pipelines.registration` com os mesmos dados.
- As transformações relativas são acumuladas (T_{k+1} = T_k · T_{k,k+1}), e todos os pontos são levados ao referencial do 1º scan para formar o mapa.

**Erro de drift acumulado** (comparação com o ground truth do simulador; `logs/ex2a.txt`):

| método | erro final (m) | drift (% da distância) | erro θ final (°) | ATE RMSE (m) | RPE (cm/par) | ms/par |
|---|---|---|---|---|---|---|
| **ICP ponto-a-linha (numpy)** | **0,162** | **0,14** | 0,13 | 0,110 | 0,90 | 4,1 |
| ICP ponto-a-ponto (numpy) | 1,345 | 1,14 | 2,60 | 0,532 | 1,62 | 4,9 |
| open3d ponto-a-plano | 0,235 | 0,20 | 0,29 | 0,132 | 0,91 | 1,8 |
| open3d ponto-a-ponto | 5,593 | 4,76 | 51,01 | 17,348 | 42,23 | 2,8 |

O ponto-a-linha erra 8× menos que o ponto-a-ponto porque não exige que o mesmo ponto físico seja amostrado nos dois scans (com 1° de resolução, a 20 m os pontos ficam a 35 cm uns dos outros). Ele "desliza" ao longo da parede e só penaliza o erro na direção da normal. O open3d ponto-a-ponto, sem a rejeição de pares nem o chute por velocidade constante, diverge em um trecho com oclusão (erro de 51° na orientação).

**Evidências:** mapa acumulado + trajeto estimado × ground truth em `outputs/ex2a_mapa_icp.png`; registro de um par de scans antes/depois em `outputs/ex2a_registro_par.png`; erro de posição/orientação por scan em `outputs/ex2a_drift.png`.

![Mapa ICP](outputs/ex2a_mapa_icp.png)

![Drift do ICP](outputs/ex2a_drift.png)

### 2B – EKF-SLAM com landmarks (`ex2b.py`)

**Decisões.**

1. **Landmarks = cantos.** Cada scan é segmentado em agrupamentos contínuos, que são divididos em retas por *split-and-merge*. Um canto é o vértice entre duas retas consecutivas com ângulo de 55–125° (pico de curvatura). A posição é a interseção das duas retas ajustadas, mais precisa que um ponto isolado. Média de 3,7 cantos por scan (2 a 6).
2. **Associação por distância mínima** de Mahalanobis, com porta χ²(2) de 99 %. Uma observação com d² > 25 cria um landmark novo, a faixa intermediária é descartada como ambígua, e a associação é um-para-um por scan.
3. **EKF-SLAM com estado conjunto** [x, y, θ, m₁ … m_n]:
   - predição pelo incremento do ICP do Ex. 2A (só o bloco da pose e as covariâncias cruzadas mudam);
   - atualização distância-azimute com Jacobiano esparso e forma de Joseph;
   - inicialização de landmarks pelos Jacobianos da observação inversa.
4. **Ruídos Q e R calibrados** numa sequência separada (outra semente), não nos dados avaliados: σ_r = 6,5 cm, σ_b = 0,59°.

**Redução do erro de posição com e sem SLAM** (50 scans, 117 m; `logs/ex2b.txt`):

| trajeto | ATE RMSE (m) | erro final (m) | erro máx (m) | erro θ final (°) | landmarks | GT dentro da elipse 95 % |
|---|---|---|---|---|---|---|
| odometria pura (ICP ponto-a-ponto) | 0,532 | 1,345 | 1,345 | 2,60 | – | – |
| **EKF-SLAM (ICP ponto-a-ponto)** | **0,403 (−24 %)** | **0,017 (−98,7 %)** | 0,965 | 0,11 | 61 (RMSE 6,3 cm) | 100 % |
| odometria pura (ICP ponto-a-linha) | 0,110 | 0,162 | 0,162 | 0,13 | – | – |
| EKF-SLAM (ICP ponto-a-linha) | 0,105 (−5 %) | 0,013 (−92 %) | 0,178 | 0,12 | 62 (RMSE 10,7 cm) | 100 % |

O ganho grande aparece no erro final: ao rever os primeiros landmarks no fim do circuito, o EKF fecha o laço e corrige a pose acumulada. O ATE cai menos porque, no meio do circuito, o filtro ainda não tem como corrigir o drift. Com o ICP ponto-a-linha, a odometria já é tão boa que sobra pouco para o SLAM melhorar.

**Evidências:** mapa de landmarks com elipses de 95 % em `outputs/ex2b_mapa_landmarks.png` (e `_p2l.png`); trajetos EKF × odometria × ground truth em `outputs/ex2b_trajetorias.png`; cantos detectados num scan em `outputs/ex2b_cantos_scan.png`.

![Landmarks EKF-SLAM](outputs/ex2b_mapa_landmarks.png)
![Trajetórias](outputs/ex2b_trajetorias.png)

**Limitações do EKF-SLAM com muitos landmarks e o Graph-SLAM** (comentário completo no fim do `ex2b.py`):

- **Custo.** O estado tem 3 + 2n variáveis, e a covariância é densa: O(n²) de memória e de tempo por atualização. Com 10⁴ landmarks são 2·10⁸ números, inviável a 10 Hz. O log já mostra o tempo por scan subindo de 4 para 9–10 ms só com 61 landmarks.
- **Linearização única.** Os erros de linearização, sobretudo de orientação, ficam congelados no mapa, e a covariância fica otimista.
- **Associação irreversível.** Uma associação errada, por exemplo entre pilares iguais, entra no filtro e não sai mais.
- **Graph-SLAM** (g2o, GTSAM/iSAM2, Cartographer) guarda as poses como nós e as medições como fatores esparsos, e resolve por mínimos quadrados não lineares, relinearizando a cada iteração. A matriz de informação esparsa permite Cholesky esparso em ~O(n) a O(n^1,5). Associações e fechamentos de laço podem ser revistos com kernels robustos. Por isso os sistemas atuais usam grafo + *keyframes*, e o EKF fica para a fusão local de baixa dimensão (pose + IMU).

---

## Exercício 3 — Aprendizado por reforço com Stable Baselines3 no highway-env

### 3A – PPO × DQN (`ex3a.py`, `hw_config.py`)

**Configuração.**

- **Ambiente:** `highway-v0`, observação cinemática dos 5 veículos mais próximos (presence, x, y, vx, vy normalizados e relativos ao ego, 25 valores) e as 5 ações discretas (`LANE_LEFT`, `IDLE`, `LANE_RIGHT`, `FASTER`, `SLOWER`).
- **PPO e DQN** com os hiperparâmetros do exemplo oficial do highway-env para SB3: γ = 0,8, redes 256×256, lr 5e-4, 8 ambientes em paralelo.
- **EvalCallback** a cada 5 000 steps (10 episódios determinísticos, salva o melhor modelo) e **Monitor** em cada ambiente de treino.
- **Avaliação final:** 20 episódios com as mesmas sementes (1000–1019) para todos os agentes.

**Resultados** (notebook; `logs/ex3a.txt`, `outputs/ex3a_metricas.csv`):

| agente | recompensa média | desvio | velocidade média (km/h) | colisões (%) | tempo de treino (min) |
|---|---|---|---|---|---|
| PPO (melhor checkpoint) | 22,66 | 3,40 | 80,7 | 15 | 18,8 |
| PPO (final 100k) | 20,31 | 6,46 | 83,8 | 30 | 18,8 |
| **DQN (melhor checkpoint)** | **27,51** | 1,57 | 100,1 | **0** | 24,4 |
| DQN (final 100k) | 27,53 | 1,52 | 100,2 | 0 | 24,4 |
| especialista por regras (referência) | 23,19 | 1,20 | 80,2 | 0 | – |

![Curvas PPO x DQN](outputs/ex3a_curvas_recompensa.png)

**Conclusão: qual converge mais rápido.** O comentário completo está no fim do `ex3a.py`.

- **O PPO converge mais rápido.** Na 1ª avaliação (5 000 steps) já tem 21,7, ou seja, 90 % do seu melhor valor. Depois fica num platô de 19–23,5 até 100 000 steps.
- **O DQN converge devagar, mas chega mais longe.** O ε-greedy decai durante 70 % do treino, então ele só alcança o platô do PPO em ~60 000 steps e termina em 27,2.
- **Por quê.** O PPO é on-policy e usa o recorte (*clip*): melhora rápido e de forma estável, mas para num ótimo local conservador (~80 km/h, 15 % de colisões). O DQN reaproveita cada transição do *replay* muitas vezes e, com 100k steps, encontra a política melhor (100 km/h, 0 % de colisões), que supera até o especialista por regras.
- **Resultado:** o PPO converge mais rápido em steps, e o DQN é o melhor agente, usado como "melhor RL" no Ex. 3B.

### 3B – RL × Behavioral Cloning e fine-tuning BC → RL (`ex3b.py`, `tp3_componentes.py`)

**Decisões.**

1. **Demonstrações.** O especialista por regras (`hw_config.especialista`, a mesma lógica de decisão da FSM do Ex. 1 traduzida para as 5 meta-ações) dirigiu 300 episódios, com sementes 0–299, diferentes das de avaliação. Foram gravados 8 812 pares (observação 5×5, ação) em `data/demos_especialista.npz`. A distribuição das ações é desbalanceada: IDLE 47,8 %, SLOWER 43,3 %, FASTER 4,5 %, trocas de faixa 2,2 % cada.
2. **BC = MLP do TP3 Q3** (25-256-256-5, Tanh, entropia cruzada, Adam 1e-3, 40 épocas, 20 % de validação). Acurácia de validação de 82,1 %. A arquitetura foi escolhida igual ao ator do PPO do Ex. 3A, para os pesos poderem ser copiados camada a camada.
3. **Avaliação** com as mesmas métricas e sementes do Ex. 3A. O melhor RL é o DQN (final), escolhido automaticamente pela maior recompensa entre os checkpoints de PPO e DQN.
4. **Fine-tuning BC → PPO.** O ator do PPO é inicializado com os pesos do BC (`bc_to_ppo`). Antes do PPO, o crítico é pré-treinado por regressão nos retornos Monte Carlo de 4 000 steps da própria política BC. Sem isso, as primeiras vantagens são ruído puro e o PPO "desaprende" o BC nas primeiras atualizações. Depois vêm 50 000 steps de PPO com lr 1e-4 (5× menor que no treino do zero, para preservar a inicialização) e EvalCallback a cada 2 500 steps.

**Tabela comparativa** (20 episódios, sementes 1000–1019; `logs/ex3b.txt`, `outputs/ex3b_comparacao.csv`):

| agente | recompensa média | colisões (%) | velocidade média (km/h) | tempo de treino (min) | dados | complexidade de implementação |
|---|---|---|---|---|---|---|
| Behavioral Cloning (TP3 Q3) | 16,46 | 40 | 85,1 | 0,8 (coleta 50 s + treino 3 s) | 8 812 demonstrações | baixa: aprendizado supervisionado (~60 linhas), 3 hiperparâmetros; exige especialista e dados rotulados |
| **RL – DQN (Ex. 3A)** | **27,53** | **0** | 100,2 | 24,4 (notebook) | 100 000 interações | alta: simulador + recompensa bem projetada, ~10 hiperparâmetros sensíveis |
| BC → RL (PPO fine-tuning, final) | 20,52 | 30 | 86,1 | 8,5 (0,8 + 7,7) | demonstrações + 50 000 interações | alta: BC + RL + transferência de pesos + pré-treino do crítico |
| BC → RL (melhor checkpoint) | 19,28 | 35 | 86,0 | 8,5 | idem | idem |
| especialista por regras (demonstrador) | 23,19 | 0 | 80,2 | – | – | média: regras à mão, usa o estado privilegiado do simulador |

Os tempos de BC e fine-tuning foram medidos no desktop; o do DQN, no notebook (o Ex. 3B carregou o modelo pronto). A ordem de grandeza da comparação não muda: o BC treina em segundos, e o RL em dezenas de minutos.

**O BC é pior que o especialista que ele imita** (16,5 × 23,2 de recompensa, 40 % × 0 % de colisões), mesmo com 82 % de acurácia. Esse é o problema clássico de distribuição do BC:

- os 18 % de erros não são uniformes, eles se concentram nas ações raras e decisivas (trocar de faixa ou frear quando o líder se aproxima, só ~4 % dos dados);
- cada erro leva o carro a um estado que o especialista nunca visitou (gap curto, faixa errada), onde o BC erra ainda mais. É o erro composto, que cresce com o horizonte;
- o BC também anda mais rápido que o especialista (85 × 80 km/h) porque não reproduz bem o SLOWER preventivo.

**Fine-tuning BC → RL: houve melhora.** A recompensa subiu de 16,46 para 20,52 (+4,06), e as colisões caíram de 40 % para 30 %. O RL corrigiu parte dos estados fora da distribuição, pois agora o agente recebe a penalidade de colisão que o BC nunca viu. A melhora tem três ressalvas:

- **A curva de avaliação tem muito ruído** (10 episódios por ponto, desvio de ±5–8). O "melhor checkpoint" escolhido nela foi pior que o modelo final na avaliação de 20 episódios.
- **Com 50 000 steps, o fine-tuning não alcançou o DQN** (27,5), nem o PPO do zero no mesmo orçamento.
- **A inicialização pelo BC herdou a política "acelerar e não trocar de faixa"**, que é um ótimo local difícil de abandonar com lr baixo.

Neste ambiente simples, a inicialização pelo BC **não acelerou** o RL. O PPO do zero já tinha 21,7 na 1ª avaliação (5 000 steps), e o PPO inicializado pelo BC partiu de 18,7 e ficou abaixo do PPO do zero na maior parte do treino. Ou seja, o fine-tuning melhora o BC, mas aqui seria mais barato treinar o RL direto. O BC → RL compensa quando a exploração do zero é cara ou perigosa, o que não é o caso do highway-env com recompensa densa.

![Fine-tuning BC -> RL](outputs/ex3b_finetuning.png)

**Em quais cenários cada abordagem é preferível em sistemas reais** (comentário completo no fim do `ex3b.py`):

- **Behavioral Cloning:** quando há muitos dados de motoristas humanos (frotas) e a tarefa é "dirigir como humano" em condições cobertas pelos dados. É barato, estável e seguro de treinar (nenhuma exploração no mundo real), mas falha fora da distribuição. Precisa de aumento de dados ou DAgger e de uma camada de segurança por regras.
- **RL:** quando existe um simulador fiel e o objetivo pode ser escrito como recompensa, para negociação com outros agentes, cenários raros ou perigosos e superar o demonstrador (o DQN superou o especialista). Custa muitas interações, é sensível à recompensa e sofre com a transferência sim → real.
- **BC → RL:** é o mais usado na prática. O BC dá uma política inicial razoável, e o RL corrige os casos fora da distribuição com menos interações. Exige cuidados como crítico pré-treinado, lr baixo e regularização KL.
- **Em produção**, nenhuma política aprendida age sozinha: a decisão passa por um planejador e um envelope de segurança verificáveis (como a FSM + PID dos Ex. 1 e 4), exigência da ISO 21448 e da UNECE R157.

---

## Exercício 4 — Agente final e arquitetura L4

### 4A – Agente autônomo final no MetaDrive (`ex4a.py`, mesmo `agente_md.py` do 1B)

**O que integra:**

- percepção: YOLOv8n para veículos **e pedestres**, faixas do TP1 com rastreamento, fluxo óptico;
- decisão: FSM do Ex. 1, com SEGUIR_FAIXA, ULTRAPASSAR, FREAR_EMERGENCIA e PARADO. O pedestre no corredor do ego entra como "obstáculo parado" no critério de TTC;
- controle: PID lateral/ACC + spline quíntica.

**Cenário.**

- Mapa `SCSSCSSCSS` com sementes 5–9, diferentes das usadas no ajuste e no 1B. Tráfego 0,2, 5 episódios × 500 steps (50 s cada).
- O mapa do MetaDrive não tem pedestres, então eles são **inseridos** (modelo 3D animado do próprio MetaDrive):
  - duas travessias por episódio (steps 120 e 330), surgindo 42 m à frente e cruzando a 0,8 m/s;
  - um pedestre andando no acostamento (step 230), que deve ser detectado **sem** frear.
- O episódio 1 roda com a janela 3D, e a tela é gravada.

**Execução:** `python ex4a.py` (desktop Ryzen 5 3600XT, CPU, ~8 min com a janela 3D do ep. 1).

**Tabela final** (`outputs/ex4a_metricas.csv`, `logs/ex4a.txt`):

| episódio | semente | steps | fim | FPS médio do pipeline | latência P95 (ms) | colisões | distância (m) | v média (km/h) | % do tempo na faixa | % na faixa fora de manobra | ultrapassagens | frenagens de emergência | paradas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 5 | 500 | completo | 17,4 | 60 | 0 | 317 | 22,8 | 100,0 | 100,0 | 0 | 1 | 2 |
| 2 | 6 | 500 | completo | 17,5 | 60 | 0 | 341 | 24,5 | 83,4 | 94,9 | 3 (1 abortada) | 0 | 1 |
| 3 | 7 | 500 | completo | 17,9 | 60 | 0 | 327 | 23,5 | 92,2 | 100,0 | 2 | 2 | 2 |
| 4 | 8 | 500 | completo | 18,0 | 59 | 0 | 306 | 22,1 | 90,8 | 95,8 | 1 | 1 | 1 |
| 5 | 9 | 500 | completo | 17,6 | 60 | 0 | 341 | 24,5 | 91,4 | 100,0 | 3 | 0 | 1 |
| **total/média** | – | 2500 | **5/5** | **17,7** | 60 | **0** | **326** | 23,5 | **91,6** | **98,2** | 9 | 4 | 7 |

- "% do tempo na faixa" é a fração dos steps com o corpo inteiro do carro dentro de uma faixa, medida pela verdade do simulador.
- Durante uma mudança de faixa o carro está, por definição, sobre a linha; por isso a coluna "fora de manobra" é a medida justa da manutenção de faixa. O erro lateral médio fora de manobra foi de 0,18 m.
- Tempo em cada estado: SEGUIR_FAIXA 77,2 %, ULTRAPASSAR 15,8 %, FREAR_EMERGENCIA 0,5 %, PARADO 6,5 %.
- O detector de faixas deu faixa válida em 90 % dos quadros. O valor é menor que no 1B porque os pedestres e o tráfego mais denso escondem as linhas.

**Latência** (2500 steps):

| módulo | média (ms) |
|---|---|
| YOLOv8n | 25,7 (gargalo) |
| faixas | 20,9 |
| fluxo | 9,3 |
| planejamento | 0,5 |
| PID | 0,04 |
| **pipeline** | **56,5 (P95 60 ms, ~17,7 FPS)** |

Os números ficaram iguais aos do 1B, o que mostra que o custo dos pedestres extras é zero: o YOLO já roda no quadro todo.

**Pedestres:**

- 0 atropelamentos.
- Nas 10 travessias, o carro chegou a ≤ 1 km/h em 6, em até 11 s depois do surgimento do pedestre. Em algumas, a parada coincidiu com a fila de carros à frente (o log mostra a causa de cada transição).
- Nas outras 4, o carro não chegou a parar (velocidade mínima de 9–20 km/h nessa janela), e não houve atropelamento.
- O pedestre no acostamento foi detectado em 4 dos 5 episódios (caixa verde no vídeo). Por estar fora do corredor do ego, ele não entra no critério de frenagem.

**O que o vídeo de tela mostra** (`outputs/ex4a_tela_ep1.mp4`, só o episódio 1, que não teve ultrapassagem):

- parada atrás da fila com o pedestre cruzando à frente (t ≈ 17 s);
- o pedestre no acostamento detectado (caixa verde) sem o carro frear (a partir de t ≈ 23 s);
- frenagem de emergência por TTC < 2 s seguida de PARADO e retomada automática quando o líder sai (t = 40,7–42,9 s).

**Nos outros episódios** (sem vídeo; registrados em `logs/ex4a.txt`, no Gantt abaixo e em `outputs/ex4a_steps.csv`):

- ultrapassagens e retornos (ep. 2, 3 e 5);
- no ep. 2, um **retorno abortado** porque um carro emparelhou na faixa-alvo (t = 36,1 s), refeito 1,8 s depois.

**Gantt dos 5 episódios** (▼ travessia de pedestre, ▲ pedestre no acostamento):

![Gantt Ex. 4A](outputs/ex4a_gantt.png)

![Ex. 4A - pedestre atravessando, episódio 1](outputs/ex4a_ep1_step160.jpg)

*Janela 3D (esq.) e câmera do agente com o HUD (dir.), ep. 1, step 160. O pedestre atravessando foi detectado pelo YOLO (caixa verde), e a faixa detectada (verde) segue a curva e não o pedestre: era isso que falhava antes da correção 6 do 1B.*

**Vídeo de tela:** `outputs/ex4a_tela_ep1.mp4` (50 s, 1920×540, 10 FPS, episódio 1 completo: janela 3D do MetaDrive + câmera com HUD de estado, caixas, faixa e latências). Mais evidências: `outputs/ex4a_steps.csv` (cada step dos 5 episódios: estado, latências, velocidades, desvio detectado × real, gap, pedestres, ação), quadros em `outputs/ex4a_ep1_step*.jpg`.


### 4B – Projeto de arquitetura SAE L4 (`ex4b_arquitetura_L4.md`)

Documento completo em [`ex4b_arquitetura_L4.md`](ex4b_arquitetura_L4.md) (≈ 3 600 palavras, 6 seções). ODD: micro-ônibus elétrico sem motorista num campus universitário georreferenciado, a 25 km/h, com muitos pedestres, de dia, à noite e com chuva leve.

| Seção | Conteúdo |
|---|---|
| 1. Sensores | 1 LiDAR 32 canais no teto + 2 LiDARs curtos nos cantos, 6 câmeras (60°, 3 × 120°, 2 *fisheye*), radares 77 GHz, GNSS-RTK + IMU, encoders; posições, custo (≈ US$ 20–22 mil) e justificativa de cada um com dados do AT (drift de 0,14 % do ICP, −98,7 % de erro com EKF-SLAM, 32 ms do YOLO em CPU, alcance do pedestre em pixels) |
| 2. Software | diagrama de blocos percepção → localização → predição → planejamento (missão / comportamento / movimento) → controle, com o canal de segurança independente e os pontos onde entram os módulos do AT |
| 3. Técnicas de DR2/DR4 | tabela com as técnicas usadas (YOLO, faixas do TP1, fluxo óptico, ICP, EKF-SLAM, FSM, PID, spline, DQN/PPO, BC), o número real medido em cada uma e o papel delas no L4 |
| 4. Hardware | Jetson AGX Orin + MCU de segurança ASIL-D; orçamento de latência ≈ 135 ms < 150 ms no P99, ≈ 170 W no total; justificado pela latência medida do pipeline do Ex. 1B em CPU |
| 5. Falhas | câmera frontal cegada, degradação da localização, falha do computador principal: como detectar, como degradar e quando executar a condição de risco mínimo |
| 6. Roteiro | 4 fases (simulação/gêmeo digital → área fechada → campus com operador → sem operador), cada uma com marcos numéricos (latência P99, recall de pedestres, km sem intervenção) |

Os números do AT citados no 4B (latência do YOLO, FPS do agente, acerto das faixas, erro do fluxo, resultado do BC) são os desta execução final (seções 1B, 3B e 4A).

---

## Observações finais e limitações

- **Tudo em simulação.** highway-env (Ex. 1A e 3), LiDAR 2D sintético (Ex. 2) e MetaDrive (Ex. 1B e 4A). Os números de latência e de acerto não transferem diretamente para um carro real: luz, chuva, desgaste da pintura e sensores reais degradam a percepção, e o MetaDrive espera o agente (num carro, um quadro atrasado é distância percorrida).
- **Duas "ajudas" vindas do simulador, declaradas como tal.** O agente do MetaDrive usa (a) o *HD map* (faixas vizinhas, curvas à frente) e (b) um radar de ponto cego simulado (veículos atrás, nas faixas vizinhas). Os dois são sensores/mapas que carros com troca de faixa automática têm de série, mas aqui vêm da verdade do simulador. A posição dos veículos à frente, a faixa e a velocidade do ego vêm só da câmera (e do hodômetro, para validar o fluxo óptico).
- **O MetaDrive não é determinístico entre execuções.** A mesma semente às vezes dispara uma ultrapassagem alguns segundos antes ou depois, e o episódio segue outro caminho. Os números deste relatório são os da execução final registrada em `logs/`. Uma nova execução pode dar valores um pouco diferentes; durante o desenvolvimento, a semente 1 do Ex. 1B ora completava, ora saía da pista ou batia, o que levou às correções 4, 7, 8 e 9 da seção 1B.
- **Máquinas diferentes.** Os tempos do 1A/2A/2B/3A são do notebook (i5-12450HX) e os do 1B/3B/4A do desktop (Ryzen 5 3600XT), ambos em CPU (seção 0.1). Latência e FPS do 1B/4A só são comparáveis entre si.
- **Componentes do TP3 reescritos.** O PID, a spline e o MLP do BC foram reimplementados em `tp3_componentes.py` (seção 0.4), porque a pasta do TP3 não estava nas máquinas.
- **highway-env "rápido" no Ex. 3.** Os parâmetros do `highway-fast-v0` (3 faixas, 5 Hz) foram usados para treinar 100 000 steps em tempo viável. As recompensas não são comparáveis às de artigos que usam o `highway-v0` padrão.
- **Avaliação curta.** 20 episódios (Ex. 3), 3 episódios (1B) e 5 episódios (4A) mostram a ordem de grandeza, mas não dão intervalos de confiança apertados. A taxa de colisões de 0 % em 5 episódios do 4A não prova que o agente é seguro: o 4B (seção 6) pede milhões de km simulados antes de qualquer piloto.
- **Limitações do agente de visão que ficaram:**
  - nas curvas fechadas a linha interna sai da BEV e a curvatura medida fica abaixo da real (por isso a velocidade de curva vem do mapa);
  - a estimativa do desvio na posição do carro é extrapolada e erra ~1–2 m na entrada das curvas (por isso o controle usa o ponto a 12 m, e não esse desvio);
  - o fluxo óptico tem erro de 10–20 % e às vezes é recusado pelo voto (o hodômetro assume);
  - depois de perder a faixa, o rastreador às vezes readquire a faixa **vizinha** (reinício pelas janelas deslizantes). Com a saturação e o mapa, isso não vira guinada, mas o carro pode derivar devagar para a faixa ao lado (no trace da semente 8, uma "troca de faixa" não planejada depois do pedestre). Um sistema real cruzaria a faixa da câmera com a localização no mapa (LiDAR/GNSS), o que aqui não foi feito;
  - a distância pela homografia do solo supõe pista plana.

---

## Entrega no Moodle (limite de 20 MB) e repositório completo

O Moodle aceita no máximo 20 MB, e só os vídeos somavam 90 MB. Para caber, o ZIP entregue tem:

- **vídeos recomprimidos em H.264**, com qualidade menor que a original (os do 1B também reduzidos para 960×540);
- **quadros JPG com qualidade 80**;
- **sem o `yolov8n.pt`**, que o ultralytics baixa sozinho;
- **sem os pesos do PPO (3A) e do BC → PPO (3B)** e sem as cópias `best_model`. Ficaram o DQN final, o BC e os registros de treino. Para rodar `ex3a.py --so-avaliar` ou `ex3b.py`, use a pasta `models/` do repositório.

**Tudo completo** (vídeos na qualidade original, todos os modelos, o mesmo código e este relatório) está no GitHub: **https://github.com/Gabriel-inf/veiculos-autonomos-e-robotica-movel-AT**
