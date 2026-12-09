# AT — Veículos Autônomos e Robótica Móvel (DR4)

**Autor:** Gabriel Cruz

Assessment final (AT) da disciplina **Veículos Autônomos e Robótica Móvel**:

- **Ex. 1:** níveis SAE (FSM L2 × L3 no highway-env) e agente modular percepção → planejamento → execução no MetaDrive.
- **Ex. 2:** LiDAR + ICP e EKF-SLAM.
- **Ex. 3:** PPO × DQN e Behavioral Cloning → RL.
- **Ex. 4:** agente autônomo final com YOLOv8n e arquitetura SAE L4 para um campus.

## Por onde começar

- **[relatorio.md](relatorio.md)** — relatório técnico completo. Tem instalação, como rodar cada script, os resultados de cada exercício com figuras e a máquina em que cada número foi medido. Também há uma versão `relatorio.html`, para abrir no navegador.
- [ex1b.ipynb](ex1b.ipynb) — notebook do Ex. 1B, já executado: diagrama de blocos, latência por módulo e gargalo.
- [ex4b_arquitetura_L4.md](ex4b_arquitetura_L4.md) — projeto de arquitetura L4 do Ex. 4B.
- `outputs/` — figuras, CSVs e vídeos na qualidade original, incluindo o vídeo de tela do Ex. 4A, `outputs/ex4a_tela_ep1.mp4`.
- `models/` — todos os modelos treinados (PPO, DQN, BC, BC → PPO).

## Por que existe este repositório

O ZIP entregue no Moodle tem limite de 20 MB. Por isso, lá os vídeos foram recomprimidos, e parte dos modelos ficou de fora. Este repositório contém a versão completa.
