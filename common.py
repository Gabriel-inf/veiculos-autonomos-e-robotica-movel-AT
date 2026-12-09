"""Utilitários compartilhados do AT (DR4 - Sistemas Robóticos).

* caminhos (outputs/, logs/, models/, data/);
* Tee: tudo o que o script imprime vai para o terminal E para logs/<script>.txt (evidência de execução);
* imwrite/imread que funcionam com caminhos não-ASCII no Windows (pasta "Robóticos");
* table(): tabela alinhada no terminal (mesmo formato dos TPs 1 e 2).
"""
import os
import sys
import time

import cv2
import numpy as np

try:  # evita erro de codepage no terminal Windows
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs")
LOGS = os.path.join(ROOT, "logs")
MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data")
for _d in (OUT, LOGS, MODELS, DATA):
    os.makedirs(_d, exist_ok=True)


class Tee:
    """Duplica stdout para um arquivo de log (logs/<nome>.txt)."""

    def __init__(self, name):
        self.f = open(os.path.join(LOGS, f"{name}.txt"), "w", encoding="utf-8")
        self.out = sys.stdout
        sys.stdout = self
        self.write(f"# {name} - executado em {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    def write(self, s):
        self.out.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.out.flush()
        self.f.flush()

    def close(self):
        sys.stdout = self.out
        self.f.close()


def imwrite(path, img, quality=92):
    ext = os.path.splitext(path)[1]
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    assert ok, path
    buf.tofile(path)


def imread(path, flags=cv2.IMREAD_COLOR):
    img = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    if img is None:
        raise FileNotFoundError(path)
    return img


class VideoWriter:
    """cv2.VideoWriter não aceita caminho não-ASCII no Windows: grava num nome ASCII temporário e move."""

    def __init__(self, path, fps, size):
        import tempfile
        self.path = path
        self.tmp = os.path.join(tempfile.gettempdir(), f"at_dr4_{os.getpid()}_{os.path.basename(path)}")
        self.vw = cv2.VideoWriter(self.tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.size = size

    def write(self, frame):
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)
        self.vw.write(frame)

    def release(self):
        import shutil
        self.vw.release()
        shutil.move(self.tmp, self.path)


def table(headers, rows, fmt=None):
    """Imprime tabela alinhada no terminal e devolve o texto."""
    srows = [[(f.format(v) if f else str(v)) for f, v in zip(fmt or [None] * len(r), r)] for r in rows]
    w = [max(len(str(h)), *(len(r[i]) for r in srows)) for i, h in enumerate(headers)]
    line = "-+-".join("-" * x for x in w)
    s = [" | ".join(str(h).ljust(w[i]) for i, h in enumerate(headers)), line]
    s += [" | ".join(c.rjust(w[i]) if i else c.ljust(w[i]) for i, c in enumerate(r)) for r in srows]
    txt = "\n".join(s)
    print(txt)
    return txt


def md_table(headers, rows, fmt=None):
    """Mesma tabela em Markdown (para colar no relatório/notebook)."""
    srows = [[(f.format(v) if f else str(v)) for f, v in zip(fmt or [None] * len(r), r)] for r in rows]
    s = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    s += ["| " + " | ".join(r) + " |" for r in srows]
    return "\n".join(s)


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), th=1, bg=(0, 0, 0)):
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 3, y - tht - 5), (x + tw + 3, y + 5), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
    return img
