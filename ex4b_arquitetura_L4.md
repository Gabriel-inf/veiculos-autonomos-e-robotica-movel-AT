# Ex. 4B — Arquitetura de um veículo autônomo SAE Nível 4 para operação em campus universitário

**Autor:** Gabriel Cruz — Veículos Autônomos e Robótica Móvel (DR4, AT)

**Domínio de operação (ODD).** Este documento propõe a arquitetura de um veículo autônomo SAE L4, como um micro-ônibus elétrico de 8 a 12 lugares ou um carro de serviço. O veículo opera sem motorista apenas dentro de um campus universitário georreferenciado (*geofence*):

- **Vias:** ruas internas de 2 faixas com velocidade máxima de 30 km/h; a velocidade de operação é 25 km/h.
- **Tráfego:** misto, com carros, bicicletas, patinetes e muitos pedestres, inclusive em faixas de pedestres sem semáforo.
- **Condições:** dia, noite com iluminação pública e chuva leve; neblina densa e alagamentos ficam fora do ODD.
- **Supervisão:** remota (teleassistência), sem controle remoto direto.

Ser L4 significa que, dentro do ODD, o sistema é o responsável pela condução *e* pelo *fallback*. Ele precisa atingir sozinho uma **condição de risco mínimo** (*minimal risk condition*, MRC), sem contar com um humano a bordo. Isso é o oposto do L2 do Ex. 1A, em que o motorista é o *fallback*. Essa exigência orienta todas as escolhas abaixo: redundância de sensores, computação com canal de segurança independente e degradação graciosa.

---

## 1. Sensores: quantidade, posicionamento, custo e justificativa

| # | Sensor | Qtd. | Posição | Custo unit. estimado (US$) | Função principal |
|---|---|---|---|---|---|
| 1 | LiDAR 3D de 32 canais (360° × 45°, 120 m) | 1 | centro do teto, 2,3 m de altura | 6.000 | localização por *map matching* (ICP/NDT), detecção 3D de obstáculos 360° |
| 2 | LiDAR de curto alcance (FOV 90°–180°, 30 m) | 2 | cantos dianteiros do para-choque, 0,6 m | 1.200 | ponto cego próximo ao veículo: criança, cadeirante, meio-fio |
| 3 | Câmera 2 MP 30 FPS, HDR 120 dB, lente 60° | 1 | atrás do para-brisa, centro | 250 | faixas, semáforos e placas a distância; detecção de pedestres a 40–60 m |
| 4 | Câmera 2 MP 30 FPS, lente 120° | 3 | frontal larga + 2 laterais (retrovisores) | 200 | pedestres saindo entre carros, cruzamentos, ciclistas laterais |
| 5 | Câmera *fisheye* 190° | 2 | traseira + teto traseiro | 150 | manobra em ré, embarque e desembarque |
| 6 | Radar 77 GHz frontal (200 m, medição Doppler) | 1 | grade frontal | 300 | velocidade relativa direta (ACC/AEB), robusto a chuva e escuro |
| 7 | Radar 77 GHz de canto (BSM/RCTA) | 4 | 4 cantos do veículo | 150 | ponto cego e tráfego cruzado (o "radar BSM" simulado nos Ex. 1B/4A) |
| 8 | GNSS RTK dupla antena + IMU de grau automotivo | 1 | teto (antenas) e centro de massa (IMU) | 3.000 | posição global (2 cm com RTK em céu aberto), atitude e taxa de guinada |
| 9 | Encoders de roda + ângulo de direção (CAN) | 4 + 1 | rodas / coluna | — (veículo) | odometria e validação de plausibilidade da velocidade |
| 10 | Sensores ultrassônicos | 12 | para-choques | 20 | atracação junto ao meio-fio, < 3 m |
| 11 | Microfone de sirene + sensor de chuva/luz | 1 + 1 | teto / para-brisa | 150 | veículos de emergência e detecção da saída do ODD |

**Custo total de sensores:** ≈ US$ 20.000 a 22.000 (em torno de R$ 110 mil), somando LiDARs, câmeras, radares e GNSS/IMU. É um valor compatível com um veículo de frota de campus, mas não com um carro de passeio.

**Justificativas com base no que foi medido nos TPs e neste AT.**

- **LiDAR no teto como sensor primário de localização.** No Ex. 2A, o ICP ponto-a-linha sobre um LiDAR 2D simulado (360 raios, σ = 5 cm) teve drift de apenas **0,14 % da distância percorrida** (0,162 m em 117,5 m) a 4,1 ms por par de scans. Com EKF-SLAM sobre landmarks (Ex. 2B), o erro final caiu de 1,345 m para 0,017 m (**−98,7 %**). Em campus, prédios, postes e árvores dão estrutura geométrica abundante, e o GNSS sofre *multipath* entre prédios. Por isso o LiDAR com mapa prévio localiza onde o GNSS falha.
- **Câmeras: semântica, mas com alcance limitado em CPU.** A câmera é o único sensor que lê semáforo, faixa pintada e placa. No TP2, o YOLOv8n a 640 px custou 32 ms por quadro em CPU *headless*, e um pedestre a 40 m ocupa apenas 10–20 px de altura, perdido a 320 px. Isso justifica a câmera de 60° de maior resolução angular para a frente. Também justifica as câmeras de 120° para pedestres que surgem perto e de lado, o caso típico de campus.
- **Radar: velocidade relativa medida diretamente.** No Ex. 1B, a velocidade relativa ao líder vinha da derivada da distância estimada pela homografia do solo, filtrada por um α-β. O sinal é ruidoso e atrasado. O radar mede a velocidade Doppler diretamente e funciona com chuva e no escuro, quando a câmera degrada.
- **Redundância de modalidades.** Toda função crítica tem pelo menos dois sensores de física diferente: obstáculo frontal (LiDAR + câmera + radar), localização (LiDAR/mapa + GNSS + odometria) e velocidade (encoders + IMU + fluxo óptico visual). No Ex. 1B, o fluxo óptico na BEV estimou a velocidade com erro de 11–20 % (3,5 km/h; 12,7 % no TP2). Ele falha em guinadas fortes, e o agente usa a **votação de plausibilidade contra o hodômetro**, o mesmo padrão 2-de-2 que este projeto adota em todos os canais.

---

## 2. Diagrama de blocos do software

```
                 ┌────────────────────────────── SENSORES ─────────────────────────────────┐
                 │ LiDAR 3D + 2 LiDAR curtos │ 6 câmeras │ 5 radares │ GNSS/IMU │ rodas/CAN │
                 └──────────────┬─────────────────────────────────────────────────────────┘
                   drivers + sincronização de tempo (PTP/gPTP, timestamp em hardware)
                                │  Ethernet automotiva 10 GbE (câmeras: UDP/RTP — TP1 Ex. 2B)
        ┌───────────────────────┼──────────────────────────────┐
        ▼                       ▼                              ▼
 ┌──────────────┐     ┌─────────────────────┐        ┌─────────────────────────────┐
 │ LOCALIZAÇÃO  │     │     PERCEPÇÃO       │        │  MAPA (HD map do campus)    │
 │ ICP/NDT LiDAR│◄───►│ câmeras: YOLO (veíc.│        │ grafo de faixas, faixas de  │
 │ × mapa (Ex2A)│     │ pedestres, ciclistas│        │ pedestre, pontos de parada, │
 │ EKF: LiDAR + │     │ semáforo) + faixas  │        │ limites de velocidade,      │
 │ GNSS + IMU + │     │ (TP1) + seg. leve   │        │ geofence (ODD)              │
 │ odometria    │     │ LiDAR: clusters 3D  │        └──────────────┬──────────────┘
 │ (EKF Ex. 2B) │     │ radar: alvos Doppler│                       │
 └──────┬───────┘     │ FUSÃO + RASTREAMENTO│                       │
        │ pose ± Σ    │ (Kalman/IoU, TP2/DR2)│                      │
        │             └─────────┬───────────┘                       │
        │                       │ objetos com classe, pose, v, Σ    │
        │                       ▼                                   │
        │             ┌─────────────────────┐                       │
        │             │ PREDIÇÃO de agentes │                       │
        │             │ (vel. const./CTRV + │                       │
        │             │ intenção de pedestre│                       │
        │             │ em faixa de pedestre│                       │
        │             └─────────┬───────────┘                       │
        ▼                       ▼                                   ▼
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ PLANEJAMENTO GLOBAL: A*/Dijkstra no grafo de faixas (rota ponto de embarque → │
 │ destino), replanejamento em bloqueio de via                                   │
 └──────────────────────────────────┬───────────────────────────────────────────┘
                                    ▼
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ PLANEJAMENTO LOCAL                                                           │
 │  (a) decisão comportamental: FSM do Ex. 1 estendida (SEGUIR_FAIXA,           │
 │      ULTRAPASSAR, FREAR_EMERGÊNCIA, PARADO, + CEDER_PEDESTRE, PARADA_PONTO,  │
 │      MRC) com critérios TTC / a_req (ISO 15622)                              │
 │  (b) trajetória: splines quínticas (TP3/Ex. 1) / lattice + checagem de       │
 │      colisão com as predições; perfil de velocidade com a_lat ≤ 2 m/s²       │
 └──────────────────────────────────┬───────────────────────────────────────────┘
                                    ▼
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ CONTROLE (100 Hz): lateral = PID/Stanley com feedforward de curvatura        │
 │ (Ex. 1B/4A) ou MPC; longitudinal = PID de velocidade + ACC                   │
 └──────────────────────────────────┬───────────────────────────────────────────┘
                                    ▼   CAN-FD (TP1 Ex. 2A)
                       drive-by-wire: direção, freio, tração
 ┌─────────────────────────── CANAL DE SEGURANÇA (independente) ────────────────┐
 │ MCU ASIL-D: watchdog do computador principal, monitor de envelope (RSS),      │
 │ AEB por radar + LiDAR curto, execução da MRC (parada controlada)              │
 └──────────────────────────────────────────────────────────────────────────────┘
```

A *middleware* é ROS 2/DDS no computador principal. Todo tópico carrega *timestamp* de hardware, para que a fusão compense a latência de cada sensor. O registro contínuo (*data recorder*, equivalente ao DSSAD citado no Ex. 1A) grava sensores, decisões e transições da FSM para auditoria e reprodução em simulação.

---

## 3. Técnicas de DR2 e DR4 implementadas e seu papel na arquitetura (dados reais)

| Módulo L4 | Técnica implementada (origem) | Resultado medido | Custo medido | Papel na arquitetura e lição |
|---|---|---|---|---|
| Calibração de câmera | `calibrateCamera` + `solvePnP` (DR2 AT ex1a/ex1b) | erro de reprojeção 0,0202 px; erro de `fx` 0,078 %; pose com 0,31 mm / 0,028° | offline; `solvePnP` 0,27 ms | calibração intrínseca de fábrica e extrínseca LiDAR-câmera; sem ela a homografia do solo (distância dos objetos) não vale |
| Detecção de objetos | YOLOv4-tiny / SSD-MobileNetV2 (DR2 AT ex3a) e YOLOv8n (DR4 TP2 Q4 e Ex. 1B/4A) | YOLOv4-tiny 416: 24,6 FPS; YOLOv8n 640: 32 ms/quadro *headless* (TP2); no laço fechado do AT, 26 ms com CPU compartilhada | 32–130 ms em CPU | detector principal das câmeras, obrigatoriamente em GPU/NPU (TensorRT FP16/INT8) — em CPU ele domina a latência (gargalo do Ex. 1B) |
| Rastreamento | IoU + ID persistente (DR2 AT ex3b); filtro α-β do líder (Ex. 1B) | 27,6 FPS, 10,19 trocas de ID/min | 36 ms | trocas de ID mostram que a associação deve ser pela PREDIÇÃO (Kalman), não pela caixa anterior |
| Faixas | BEV + HLS/Sobel + janelas deslizantes + polinômio (DR4 TP1 Q3) com rastreamento e modelo de faixa paralela (este AT) | TP1: erro de 3 mm no vídeo sintético; TP2 (MetaDrive, sem rastreio): mediana 2,1 cm mas só 63 % dos quadros aceitos; AT, laço fechado: faixa válida em 94 % dos quadros e erro lateral real de 8 cm fora de manobra (Ex. 1B) | 21 ms | redundância para o mapa: mantém o veículo na faixa se a localização degradar; a lição foi que detector quadro a quadro não basta em curva — precisa de rastreamento e modelo |
| Velocidade por visão | Shi-Tomasi + Lucas-Kanade na BEV (DR4 TP2 Q3b, Ex. 1B) | erro de 12,7 % (TP2) e 11–20 % (3,5 km/h) no AT; falhou (72 %) no vídeo real | ~20 ms | só como sensor de plausibilidade da odometria de roda, nunca como fonte única |
| Localização | ICP ponto-a-linha (Ex. 2A) | drift 0,14 % (0,16 m em 117 m), RPE 0,9 cm/par; ponto-a-ponto: 1,14 % | 4,1 ms/par | odometria LiDAR entre atualizações do *map matching* e na perda de GNSS |
| SLAM | EKF-SLAM com cantos (Ex. 2B) | erro final 1,345 → 0,017 m (−98,7 %); 100 % das poses dentro da elipse de 95 % (consistente) | 4–10 ms/scan, Σ 125×125 | construção do mapa do campus offline (na escala real: Graph-SLAM), e a covariância é o gatilho de degradação (seção 5) |
| Decisão | FSM L2/L3 com TTC e a_req (Ex. 1A) | 0 colisões em 6 sementes × 500 steps com frenagem brusca do líder (6 m/s²); TTC mínimo 1,88–1,97 s; erro de rastreio da spline 7,5 cm | < 1 ms | camada de decisão auditável — regras verificáveis exigidas pela ISO 21448 e pela UNECE R157 |
| Agente integrado | percepção → FSM → PID no MetaDrive (Ex. 1B/4A) | 5/5 episódios de 500 steps com pedestres inseridos, 0 colisões, 326 m por episódio, 98 % do tempo na faixa fora de manobra, 9 ultrapassagens (1 abortada pelo radar de ponto cego) | 17,7 FPS | demonstra o pipeline completo em CPU; a latência medida define o hardware da seção 4 |
| Comunicação | CAN 10 Hz; streaming de câmera UDP × TCP (DR4 TP1 Ex. 2) | UDP 3,1 ms (jitter 1,1 ms); TCP com 3 % de perda: p99 203,7 ms (*head-of-line blocking*) | — | câmeras por UDP/RTP com *timestamp*; TCP só para configuração/log |
| Aprendizado | DQN/PPO (Ex. 3A) e BC (Ex. 3B) no highway-env | DQN: recompensa 27,5, 0 % de colisões; PPO: 22,7 e 15 % de colisões; BC: 16,5 e 40 % de colisões (BC → PPO com 50 000 steps: 20,5 e 30 %) | treino 19–24 min | políticas aprendidas apenas como sugestão para o planejador, sob o envelope de segurança — 15 % de colisões do PPO seriam inaceitáveis |
| Segmentação | DeepLabV3-ResNet50 / FCN (DR2 AT ex4a) | 951 ms e 777 ms por quadro em CPU | — | inviável no laço rápido: segmentação de área navegável em versão leve (SegFormer-B0/BiSeNet) e assíncrona |

---

## 4. Hardware embarcado: GPU, CPU, consumo e latência máxima

**Orçamento de latência (requisito).** A 25 km/h (6,94 m/s), uma frenagem de conforto de 3 m/s² para em 8,0 m, e uma de emergência de 6 m/s² em 4,0 m. Cada 100 ms de latência ponta a ponta (do fóton ao atuador) acrescentam 0,69 m sem informação nova. Fixo:

- **latência máxima ponta a ponta de 150 ms no P99** (1,04 m percorridos), com o ciclo de percepção a 10 Hz (taxa do LiDAR) e o controle a 100 Hz;
- **distância mínima de detecção de pedestres de 30 m** (8,0 + 1,04 m + margem de 3× para a incerteza de predição de pedestres).

**O que foi medido.** O pipeline do Ex. 1B, só em CPU num desktop com AMD Ryzen 5 3600XT (6 núcleos, ~95 W; a GTX 1660 não foi usada), levou 56,7 ms por step (P95 62 ms, máx 147 ms) para **uma** câmera, com o YOLOv8n como gargalo (26 ms, 46 %). Isso equivale a ~17,6 FPS. Passa dos 10 Hz, mas:

- é uma câmera, não seis;
- não inclui LiDAR, predição nem planejamento de trajetória;
- usa uma CPU de desktop, não embarcada;
- o pico de 147 ms estoura o orçamento.

Escalado para 6 câmeras em CPU, daria ~350 ms. O DR2 já mostrou que, em 5 W, um detector profundo só cabe quantizado ou em um acelerador.

**Proposta.**

| Componente | Escolha | Justificativa | Consumo |
|---|---|---|---|
| Computador principal | NVIDIA Jetson AGX Orin 64 GB (GPU Ampere 2048 núcleos + 2 DLA, até 275 TOPS INT8; CPU 12× Cortex-A78AE) | YOLO e segmentação leve em TensorRT FP16/INT8 nas 6 câmeras; ICP/NDT na CPU (4 ms/par medido em Python/numpy no x86 — em C++ cabe com folga); FSM e controle < 1 ms | 40–60 W |
| Computador redundante | segundo Orin em modo reduzido (*hot standby*) | *fail-operational*: assume percepção mínima + MRC se o principal cair | 15–30 W |
| Canal de segurança | MCU automotivo ASIL-D (ex.: Infineon AURIX TC3xx, *lockstep*) | watchdog, AEB por radar/LiDAR curto, execução da MRC; código simples e certificável | ~2 W |
| Rede | switch Ethernet automotivo 10 GbE com TSN + 2 barramentos CAN-FD | tráfego determinístico (TSN) para câmeras/LiDAR; CAN para atuadores (TP1 Ex. 2A) | ~10 W |
| Armazenamento | SSD NVMe 2 TB industrial | gravador de dados (~1 TB por dia de operação com câmeras comprimidas) | ~5 W |

**Distribuição estimada da latência (P99):**

| Etapa | Tempo |
|---|---|
| exposição + transmissão da câmera | 33 ms |
| YOLO TensorRT nas 6 câmeras em lote (*batch*) | ≈ 15 ms |
| faixas + clusters LiDAR em paralelo | ≈ 20 ms |
| fusão e rastreamento | 5 ms |
| predição e planejamento | 20 ms |
| controle | 1 ms |
| atuador, CAN e resposta hidráulica do freio | 40 ms |
| **Total** | **≈ 135 ms < 150 ms** |

**Consumo total do sistema autônomo.** Somando computação (~85 W), LiDARs (~30 W), câmeras (~12 W), radares (~25 W) e rede/sensores (~15 W), o total fica em **≈ 170 W**. Num micro-ônibus elétrico que consome ~3 kW em média a 25 km/h, isso representa ~6 % da autonomia, um custo aceitável. O resfriamento é passivo com dissipador no teto. Acima de 45 °C ambiente, o Orin reduz o *clock*; esse é um gatilho de degradação monitorado.

---

## 5. Três cenários críticos de falha e degradação graciosa

**(1) Câmera frontal cegada** (sol baixo de frente, lente suja ou chuva forte).

- **Detecção:**
  - monitor de saúde da imagem (saturação, contraste, bloqueio da lente);
  - queda da taxa de aceitação do detector de faixas — no AT, o `LaneTracker` expõe `ok` e `lost`, e 94 % dos quadros tiveram faixa válida;
  - queda da confiança do YOLO e discordância com LiDAR e radar.
- **Degradação:**
  1. A detecção de obstáculos passa a depender de LiDAR + radar (sem classificação fina) e a manutenção de faixa passa para o mapa + localização LiDAR.
  2. A velocidade cai para 15 km/h, e ultrapassagens e mudanças de faixa são desabilitadas (a FSM volta ao comportamento "L2" do Ex. 1A, só seguir faixa).
  3. Semáforos não podem ser lidos: o veículo para em todo semáforo e pede teleassistência.
  4. Se a câmera lateral também falhar, executa a MRC: parada no próximo ponto seguro mapeado, com pisca-alerta.

**(2) Degradação da localização** (*multipath* do GNSS entre prédios combinado com degeneração do ICP num trecho sem estrutura, como estacionamento aberto ou alameda de árvores iguais).

- **Detecção:**
  - covariância do EKF acima do limite (σ lateral > 0,20 m) — as elipses do Ex. 2B são exatamente esse indicador;
  - teste de consistência NEES/χ² das inovações, em que o *gating* de Mahalanobis do Ex. 2B rejeita associações;
  - divergência entre o *map matching* e o GNSS.
- **Degradação:**
  1. Segue por odometria LiDAR + rodas + IMU. Com o drift medido de 0,14 %, o erro após 100 m é ~14 cm, e o veículo percorre no máximo 100 m nesse modo.
  2. A referência lateral passa a vir do detector de faixas (câmera), e não do mapa.
  3. A velocidade cai para 10 km/h.
  4. Se a covariância não voltar ao normal em 100 m, o veículo para no acostamento (MRC) e aciona a teleassistência.

**(3) Falha ou sobrecarga do computador principal** (travamento de software, estrangulamento térmico, latência acima do orçamento).

- **Detecção:**
  - *heartbeat* a 100 Hz monitorado pela MCU de segurança;
  - latência medida por *timestamp* em cada mensagem. No AT, o primeiro step de cada episódio levou 4–9 s (carga do modelo), e a P95 com CPU disputada chegou a 355 ms. Esse é o tipo de pico que o monitor precisa pegar, e o motivo de nunca inicializar modelos com o veículo em movimento.
- **Degradação:**
  1. Se a latência passar de 150 ms em 3 ciclos, o sistema reduz carga: YOLO a 320 px e inferência 1 em 3 com rastreador entre inferências (TP2: queda de FPS de 22 % para 3 %).
  2. Se o *heartbeat* sumir por mais de 50 ms, o Orin redundante assume a percepção mínima e a MCU executa a última trajetória válida por até 1 s.
  3. Em seguida, a MCU comanda parada controlada a 3 m/s² com AEB independente por radar e LiDAR curto. Freio e direção têm alimentação redundante.

Em todos os casos, o evento é gravado (DSSAD) e reportado à central. O veículo só volta a operar após diagnóstico, e nunca reinicia sozinho em modo autônomo pleno.

---

## 6. Roteiro de implementação em 4 fases, com marcos mensuráveis

**Fase 1 — Simulação e gêmeo digital (meses 0–6).**

- Mapa HD do campus construído com LiDAR por Graph-SLAM: erro de fechamento de laço < 10 cm em 5 km de vias.
- Gêmeo digital em CARLA/MetaDrive com os cenários de campus: pedestre surgindo entre carros, ciclista na contramão, ônibus parado.
- Pipeline completo em *software-in-the-loop* e *hardware-in-the-loop* no Orin.

*Marcos:*
- latência ponta a ponta P99 ≤ 150 ms medida no Orin;
- recall de pedestres ≥ 98 % a 30 m no conjunto de validação do campus (anotado);
- 10.000 km simulados com 0 colisões atribuíveis ao veículo em 500 cenários críticos parametrizados (como o incidente de frenagem do Ex. 1A).

**Fase 2 — Integração no veículo, área fechada (meses 6–12).**

- Drive-by-wire, calibração de sensores (reprojeção < 0,5 px, extrínseca LiDAR-câmera < 2 cm/0,1°) e testes em estacionamento fechado com alvos de pedestre (*dummies* padrão Euro NCAP).

*Marcos:*
- erro de localização ≤ 10 cm (95 %);
- erro lateral de controle ≤ 15 cm (o agente do AT teve 8 cm de erro lateral médio fora de manobra (Ex. 1B) em simulação);
- 100 % de paradas sem contato em 50 testes AEB de pedestre a 25 km/h;
- 100 % de sucesso da MRC em 100 injeções de falha (seção 5).

**Fase 3 — Piloto no campus com operador de segurança (meses 12–18).**

- Operação em rota fixa, primeiro em horários de baixo movimento e depois em horário normal, com operador a bordo.

*Marcos:*
- 5.000 km acumulados;
- taxa de desengajamento < 1 a cada 200 km, e depois < 1 a cada 1.000 km;
- 0 desengajamentos por falha de percepção de pedestre nos últimos 2.000 km;
- validação noturna e com chuva leve (expansão do ODD).

**Fase 4 — Operação L4 sem motorista, com teleassistência (meses 18–30).**

- *Safety case* completo: ISO 26262 (ASIL-D no canal de segurança), ISO 21448/SOTIF (cenários de limite de desempenho), ISO 34502 e UL 4600.
- Aprovação institucional e seguro.
- Início com operador remoto supervisionando no máximo 3 veículos.

*Marcos:*
- 20.000 km sem motorista sem evento crítico de segurança;
- disponibilidade ≥ 95 % das horas de serviço;
- tempo médio de resposta da teleassistência < 30 s;
- relatório público semestral de desengajamentos e incidentes.

**Visão geral.** A arquitetura reaproveita, em versão de produção, cada bloco exercitado nos TPs:

- calibração e detecção (DR2);
- faixas, fluxo e YOLO (TP1/TP2);
- FSM e PID (Ex. 1);
- ICP/EKF-SLAM (Ex. 2);
- aprendizado só como componente assessorado (Ex. 3);
- integração e medição de latência (Ex. 4A).

A principal lição deste AT é que nenhuma técnica isolada falha por si só: as falhas vieram da **composição** — latência somada, detector sem rastreamento em curva, sensor sem plausibilidade. Por isso o L4 depende de redundância, monitores e degradação graciosa projetados desde a fase 1.
