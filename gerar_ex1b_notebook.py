"""Gera e executa o notebook ex1b.ipynb (Ex. 1B) a partir dos resultados de ex1b.py.

O notebook traz o diagrama de blocos da arquitetura modular, as métricas por episódio (latência, colisões,
distância), os gráficos de latência por módulo e a discussão do gargalo - o texto da discussão é montado com
os números da execução (outputs/ex1b_resumo.json), então rode ex1b.py antes.
Uso: python gerar_ex1b_notebook.py
"""
import json
import os
import subprocess
import sys

import nbformat as nbf

from common import OUT, ROOT

R = json.load(open(os.path.join(OUT, "ex1b_resumo.json"), encoding="utf-8"))
mod = R["modulos"]
lat = R["latencia_media"]
ordem = sorted([m for m in ("faixas", "yolo", "fluxo", "planejamento", "controle")], key=lambda m: -mod[m][0])
g = R["gargalo"]
sim = mod.get("(simulador MetaDrive: física + render da câmera)", [float("nan")] * 5)
eps = R["episodios"]
fps = 1000 / lat

nb = nbf.v4.new_notebook()
c = []
c.append(nbf.v4.new_markdown_cell(f"""# Ex. 1B — Agente modular percepção → planejamento → execução no MetaDrive

Integração dos componentes dos TPs num agente que dirige no MetaDrive **só com a câmera frontal** (1280×720):

| Camada | Componente | Origem |
|---|---|---|
| Percepção | detector de faixas (BEV + HLS/Sobel + janelas deslizantes + polinômio) com rastreamento e modelo de faixa paralela | TP1 Q3 (+ `md_utils.LaneTracker`) |
| Percepção | YOLOv8n (COCO) + distância pela homografia do solo + faixa de cada objeto | TP2 Q4 |
| Percepção | velocidade do ego por fluxo óptico (Shi-Tomasi + Lucas-Kanade na BEV), com plausibilidade pelo hodômetro | TP2 Q3b |
| Planejamento | FSM do Ex. 1A (SEGUIR_FAIXA / ULTRAPASSAR / FREAR_EMERGÊNCIA / PARADO) + spline quíntica de mudança de faixa | Ex. 1A + TP3 Q4b |
| Execução | PID lateral (com feedforward de curvatura) e longitudinal (ACC) | TP3 Q4a |

Execução: `python ex1b.py` → 3 episódios × 300 steps (mapa `SCSSCSSCSS`, sementes 0, 1 e 2, tráfego 0,15), headless,
com a latência de cada módulo medida por `time.perf_counter()` em todo step. Este notebook lê os arquivos gerados
(`outputs/ex1b_*.csv|json|png|jpg`)."""))
c.append(nbf.v4.new_markdown_cell("## 1. Diagrama de blocos"))
c.append(nbf.v4.new_code_cell(r'''import json, os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = "outputs"
R = json.load(open(os.path.join(OUT, "ex1b_resumo.json"), encoding="utf-8"))
ms = {k: v[0] for k, v in R["modulos"].items()}

fig, ax = plt.subplots(figsize=(15, 7.4)); ax.axis("off"); ax.set_xlim(0, 15); ax.set_ylim(-0.9, 6.5)
def caixa(x, y, w, h, txt, cor, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=cor, ec="k", lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)
def seta(x0, y0, x1, y1, txt="", dx=0.0, dy=0.15):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.5))
    if txt: ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, txt, ha="center", fontsize=7.5, color="#333",
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
caixa(0.1, 2.6, 1.7, 1.0, "MetaDrive\ncâmera RGB\n1280×720", "#dddddd")
ax.add_patch(FancyBboxPatch((2.3, 0.25), 4.2, 5.7, boxstyle="round,pad=0.05", fc="#eef6ee", ec="#2ca02c", lw=1.5, ls="--"))
ax.text(4.4, 5.72, "PERCEPÇÃO", ha="center", fontweight="bold", color="#2ca02c")
caixa(2.5, 4.2, 3.8, 1.2, f"YOLOv8n (TP2 Q4)\nveículos e pedestres + distância\n(homografia do solo)  {ms['yolo']:.0f} ms", "#ffd6d6")
caixa(2.5, 2.4, 3.8, 1.3, f"Faixas TP1 Q3 + rastreamento\nBEV → máscara → ajuste paralelo\n(caixas YOLO apagadas)  {ms['faixas']:.0f} ms", "#d6f0d6")
caixa(2.5, 0.45, 3.8, 1.5, f"Fluxo óptico na BEV (TP2 Q3b)\nShi-Tomasi + LK → v do ego\nvoto c/ hodômetro  {ms['fluxo']:.0f} ms", "#d6e4f7")
seta(1.8, 3.1, 2.5, 4.8); seta(1.8, 3.1, 2.5, 3.05); seta(1.8, 3.1, 2.5, 1.2)
seta(4.4, 4.2, 4.4, 3.7, "caixas", dx=0.45, dy=-0.05)
ax.add_patch(FancyBboxPatch((7.0, 1.1), 3.6, 4.1, boxstyle="round,pad=0.05", fc="#f3eefa", ec="#9467bd", lw=1.5, ls="--"))
ax.text(8.8, 4.95, "PLANEJAMENTO", ha="center", fontweight="bold", color="#9467bd")
caixa(7.2, 3.0, 3.2, 1.6, "FSM do Ex. 1A\nSEGUIR / ULTRAPASSAR /\nFREAR / PARADO\n(TTC, a_req, gaps)", "#e6dcf5")
caixa(7.2, 1.3, 3.2, 1.3, f"Spline quíntica (TP3 Q4b)\nmudança de faixa, ref. a 12 m\nv de curva (HD map)\n{ms['planejamento']:.1f} ms (total)", "#e6dcf5")
seta(6.3, 4.8, 7.2, 4.2, "gap, v_rel, faixa", dy=0.25)
seta(6.3, 3.05, 7.2, 2.0, "centro, κ", dx=-0.05, dy=0.2)
seta(6.3, 1.2, 7.2, 3.35, "v", dx=0.25, dy=-0.35)
seta(8.8, 3.0, 8.8, 2.6)
caixa(11.0, 5.0, 3.9, 1.0, "HD map (faixas vizinhas, curvas à frente,\nκ de reserva se a câmera perde a faixa)\n+ radar de ponto cego (simulado)", "#eeeeee", fs=8)
seta(11.0, 5.5, 10.4, 4.3)
ax.add_patch(FancyBboxPatch((11.1, 1.6), 2.2, 3.0, boxstyle="round,pad=0.05", fc="#f7efe9", ec="#8c564b", lw=1.5, ls="--"))
ax.text(12.2, 4.35, "EXECUÇÃO", ha="center", fontweight="bold", color="#8c564b")
caixa(11.25, 1.8, 1.9, 2.3, f"PID (TP3 Q4a)\nlateral + FF κ\n(preview 14 m)\nACC longit.\n{ms['controle']:.2f} ms", "#ecdcd0")
seta(10.4, 2.4, 11.25, 2.9, "estado, alvo", dy=0.3)
caixa(13.6, 2.4, 1.3, 1.2, "ação\n[esterço,\nacel.]", "#dddddd")
seta(13.15, 2.95, 13.6, 2.95)
# laço fechado com o simulador, por baixo do diagrama
ax.plot([14.25, 14.25, 0.95, 0.95], [2.35, -0.45, -0.45, 2.0], ls=":", lw=1.3, color="#555")
ax.annotate("", (0.95, 2.55), (0.95, 2.0), arrowprops=dict(arrowstyle="->", lw=1.3, ls=":", color="#555"))
ax.text(7.6, -0.75, f"env.step(ação) → próximo quadro  —  simulador {ms.get('(simulador MetaDrive: física + render da câmera)', float('nan')):.0f} ms/step (fora do pipeline medido)", ha="center", fontsize=8.5, color="#444")
ax.set_title(f"Arquitetura modular do agente (latência média por step, total do pipeline = {R['latencia_media']:.0f} ms)", fontsize=11)
fig.savefig(os.path.join(OUT, "ex1b_diagrama_blocos.png"), dpi=110, bbox_inches="tight")
plt.show()'''))
c.append(nbf.v4.new_markdown_cell("## 2. Métricas por episódio (3 × 300 steps)"))
c.append(nbf.v4.new_code_cell(r'''ep = pd.read_csv(os.path.join(OUT, "ex1b_episodios.csv"))
ep'''))
c.append(nbf.v4.new_code_cell(r'''st = pd.read_csv(os.path.join(OUT, "ex1b_steps.csv"))
res = []
for e, d in st.groupby("ep"):
    res.append(dict(episodio=e, steps=len(d), colisoes=int((d.colisao.diff().fillna(d.colisao) > 0).sum()),
                    distancia_m=d.dist.iloc[-1], lat_media_ms=d.ms_pipeline.mean(), lat_p95_ms=d.ms_pipeline.quantile(.95),
                    fps=1000 / d.ms_pipeline.mean(), pct_corpo_na_faixa=100 * d.dentro_faixa_corpo.mean(),
                    erro_lateral_gt_m=d.desvio_gt.abs().mean(), erro_detector_m=(d.desvio_det - d.desvio_gt).abs().mean(),
                    erro_v_fluxo_pct=100 * ((d.v_fluxo - d.v_odom).abs() / d.v_odom)[d.v_odom > 1].mean()))
res = pd.DataFrame(res).set_index("episodio")
print(f"Taxa de colisões: {res.colisoes.sum()} colisões em {len(res)} episódios "
      f"({res.colisoes.sum() / (res.distancia_m.sum() / 1000):.2f} colisões/km) | distância média por episódio: "
      f"{res.distancia_m.mean():.0f} m")
res.round(3)'''))
c.append(nbf.v4.new_markdown_cell("## 3. Latência do pipeline por step e por módulo"))
c.append(nbf.v4.new_code_cell(r'''MOD = ["faixas", "yolo", "fluxo", "planejamento", "controle"]
tab = pd.DataFrame({m: st[f"ms_{m}"].describe(percentiles=[.5, .95])[["mean", "50%", "95%", "max"]] for m in MOD + ["pipeline"]}).T
tab["% do pipeline"] = 100 * tab["mean"] / st.ms_pipeline.mean()
tab.round(2)'''))
c.append(nbf.v4.new_code_cell(r'''from IPython.display import Image, display
display(Image(os.path.join(OUT, "ex1b_latencia.png")))
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.boxplot([st[f"ms_{m}"] for m in MOD], tick_labels=MOD, orientation="horizontal", showfliers=False)
ax.set_xlabel("latência por step (ms) — caixa = P25-P75, bigodes = 1,5 IQR")
ax.set_title("Distribuição da latência por módulo (todos os steps)"); plt.show()'''))
c.append(nbf.v4.new_markdown_cell("## 4. Quadros do agente (HUD: estado da FSM, detecções, faixas, latências)"))
c.append(nbf.v4.new_code_cell(r'''import glob
fs = sorted(glob.glob(os.path.join(OUT, "ex1b_ep*_step*.jpg")))[:6]
fig, axs = plt.subplots((len(fs) + 1) // 2, 2, figsize=(15, 4.4 * ((len(fs) + 1) // 2)))
for a, f in zip(axs.ravel(), fs):
    a.imshow(plt.imread(f)); a.set_title(os.path.basename(f), fontsize=9); a.axis("off")
for a in axs.ravel()[len(fs):]: a.axis("off")
plt.tight_layout()
# mostrado como JPEG (um PNG desse mosaico de fotos ocupava 2,7 MB dentro do notebook)
import io
from IPython.display import Image, display
buf = io.BytesIO(); fig.savefig(buf, format="jpg", dpi=80, pil_kwargs={"quality": 80}); plt.close(fig)
display(Image(buf.getvalue()))'''))

# ------------------------------------------------------------------------ discussão com os números reais
m_ = {k: mod[k][0] for k in ("faixas", "yolo", "fluxo", "planejamento", "controle")}
p95 = {k: mod[k][2] for k in m_}
soma = sum(m_.values())
c.append(nbf.v4.new_markdown_cell(f"""## 5. Discussão: onde está o gargalo de latência

**Números desta execução** (média de {sum(e['steps'] for e in eps)} steps; desktop Linux com AMD Ryzen 5 3600XT, 6 núcleos/12 threads, PyTorch em CPU):

- pipeline completo: **{lat:.0f} ms por step → {fps:.1f} FPS**;
- por módulo: YOLO {m_['yolo']:.0f} ms ({100 * m_['yolo'] / soma:.0f} %), faixas {m_['faixas']:.0f} ms ({100 * m_['faixas'] / soma:.0f} %), fluxo óptico {m_['fluxo']:.0f} ms ({100 * m_['fluxo'] / soma:.0f} %), planejamento (FSM + spline) {m_['planejamento']:.2f} ms e PID {m_['controle']:.3f} ms;
- o simulador (física + render da câmera, fora do pipeline) levou {sim[0]:.0f} ms por step.

**O gargalo é a percepção, e dentro dela o YOLOv8n ({g}).** Planejamento e controle somam menos de 1 ms (< 1 %): a FSM avalia meia
dúzia de desigualdades (TTC, a_req, gaps) e o PID é aritmética escalar. Toda a latência está em processar pixels:

1. **YOLOv8n ({m_['yolo']:.0f} ms, P95 {p95['yolo']:.0f} ms).** É uma CNN de 8,7 GFLOPs rodando em CPU (a GTX 1660 da máquina não foi usada:
   PyTorch CPU, a mesma configuração do notebook em que os TPs rodaram). No TP2 (notebook i5-12450HX), o mesmo modelo levava ~32 ms *headless*; aqui, no Ryzen, {m_['yolo']:.0f} ms em média.
   O máximo de {mod['yolo'][3]:.0f} ms vem da competição com o render do MetaDrive pelos mesmos núcleos.
2. **Faixas ({m_['faixas']:.0f} ms).** Dominado por operações de imagem inteira em 1280×720: `warpPerspective` para a BEV, HLS + Sobel
   + abertura morfológica, e a máscara das caixas do YOLO levada para a BEV. O ajuste (mínimos quadrados) é barato.
3. **Fluxo óptico ({m_['fluxo']:.0f} ms).** Já roda em BEV de meia resolução (640×360); são 200 cantos Shi-Tomasi + LK piramidal ida e volta.

**Consequência.** A {fps:.1f} FPS o agente decide com informação de até {lat:.0f} ms atrás. A 45 km/h (12,5 m/s) isso é
{12.5 * lat / 1000:.1f} m percorridos entre a captura e a ação. No simulador isso não aparece (o MetaDrive espera o agente: dt fixo de 0,1 s),
mas num carro real ou em *hardware-in-the-loop* a percepção em CPU seria inaceitável para 10 Hz (100 ms de orçamento).

**Como atacar o gargalo** (do maior ao menor ganho):

- **GPU/acelerador:** YOLOv8n em TensorRT FP16 numa GPU embarcada cai para poucos ms; com `--device 0` o código já usa CUDA.
- **Paralelismo:** os três ramos da percepção são independentes do quadro atual (o detector de faixas só precisa das caixas do YOLO para apagá-las da máscara; poderia usar as do quadro anterior). Em *threads* ou processos, a latência passaria a ser a do ramo mais lento, não a soma.
- **Inferência esparsa + rastreamento:** YOLO 1 a cada 2–3 quadros com as caixas movidas pelo α-β/fluxo nos quadros intermediários. O TP2 mediu queda de FPS de 22 % para 3 %.
- **Resolução e ROI:** YOLO a 320 px é 2,3× mais rápido (TP2), mas perde pedestres distantes. Melhor reduzir só fora da ROI da pista. Nas faixas, a BEV pode ser gerada já em 640×360 (metade dos pixels).

Planejamento e controle **não** precisam de otimização: mesmo a 100 Hz caberiam com folga. Isso confirma a divisão clássica de
arquitetura: laço rápido de controle barato, e a percepção como o recurso que dimensiona o hardware (Ex. 4B, seção 4).
"""))
nb["cells"] = c
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
path = os.path.join(ROOT, "ex1b.ipynb")
nbf.write(nb, path)
print("notebook escrito:", path)
r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=300", path], cwd=ROOT, capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
