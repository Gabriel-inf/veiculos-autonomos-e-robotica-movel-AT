"""Gera ../gabriel_cruz_DR4_AT.ZIP (entrega no Moodle, limite de 20 MB) a partir desta pasta.

O ZIP fica na pasta-mãe (ao lado de at/), não dentro do repositório.

O repositório guarda a versão completa (vídeos e JPGs na qualidade original, todos os modelos). Para caber
nos 20 MB, o ZIP leva:
  * vídeos recomprimidos em H.264 (x264 via GStreamer): os do Ex. 1B em 960x540, os demais na resolução
    original - o HUD continua legível;
  * JPGs regravados com qualidade 80;
  * sem yolov8n.pt (o ultralytics baixa sozinho) e sem os pesos do PPO (3A), do BC -> PPO (3B) e as cópias
    best_model (ficam o DQN final, o BC e os registros de treino).
Requer gst-launch-1.0 com x264enc (Ubuntu: gstreamer1.0-plugins-ugly). Uso: python gerar_zip_moodle.py
"""
import os
import shutil
import subprocess
import tempfile
import zipfile

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DESTINO = os.path.join(os.path.dirname(ROOT), "gabriel_cruz_DR4_AT.ZIP")
TOPO = "gabriel_cruz_DR4_AT"
LIMITE_MB = 20.0
FORA_DIRS = {".git", "__pycache__", ".ipynb_checkpoints"}
FORA_ARQS = {".gitignore", "ESTADO_AT.md", "yolov8n.pt",
             "models/ex3a_ppo/best_model.zip", "models/ex3a_ppo/final_model.zip", "models/ex3a_dqn/best_model.zip",
             "models/ex3b_bcppo/best_model.zip", "models/ex3b_bcppo/final_model.zip"}


def recomprimir_video(src, dst, largura, quantizer):
    """Lê com OpenCV e codifica em H.264 (perfil high, yuv420p) com o x264enc do GStreamer."""
    cap = cv2.VideoCapture(src)
    fps = int(round(cap.get(cv2.CAP_PROP_FPS) or 10))
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = min(largura, w0) // 2 * 2
    h = int(round(h0 * w / w0)) // 2 * 2
    pipe = (f"gst-launch-1.0 -q fdsrc fd=0 blocksize={w * h * 3} ! rawvideoparse width={w} height={h} format=bgr "
            f"framerate={fps}/1 ! videoconvert ! video/x-raw,format=I420 ! x264enc pass=qual quantizer={quantizer} "
            f"speed-preset=slow key-int-max=50 ! video/x-h264,profile=high ! mp4mux ! filesink location={dst}")
    p = subprocess.Popen(pipe, shell=True, stdin=subprocess.PIPE)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[1] != w:
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    if p.wait() != 0 or not os.path.exists(dst):
        raise RuntimeError(f"falha ao recomprimir {src} (gst-launch-1.0 com x264enc instalado?)")


def main():
    if shutil.which("gst-launch-1.0") is None:
        raise SystemExit("gst-launch-1.0 não encontrado (instale o GStreamer com x264enc)")
    tmp = tempfile.mkdtemp(prefix="zip_moodle_")
    try:
        parcial = os.path.join(tmp, "parcial.zip")  # só substitui o ZIP anterior quando o novo está pronto
        with zipfile.ZipFile(parcial, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for raiz, dirs, arqs in os.walk(ROOT):
                dirs[:] = sorted(d for d in dirs if d not in FORA_DIRS)
                for a in sorted(arqs):
                    p = os.path.join(raiz, a)
                    rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
                    if rel in FORA_ARQS or a.endswith((".ZIP", ".pyc")):
                        continue
                    arc = f"{TOPO}/{rel}"
                    if a.endswith(".mp4"):
                        v = os.path.join(tmp, a)
                        recomprimir_video(p, v, 960 if a.startswith("ex1b_feed") else 4096,
                                          32 if a.startswith("ex1b_feed") else 30)
                        print(f"  {rel}: {os.path.getsize(p) / 1e6:.1f} MB -> {os.path.getsize(v) / 1e6:.1f} MB")
                        z.write(v, arc)
                    elif a.endswith(".jpg"):
                        ok, buf = cv2.imencode(".jpg", cv2.imread(p), [cv2.IMWRITE_JPEG_QUALITY, 80,
                                                                      cv2.IMWRITE_JPEG_OPTIMIZE, 1])
                        if ok and len(buf) < os.path.getsize(p):
                            z.writestr(arc, buf.tobytes())
                        else:
                            z.write(p, arc)
                    else:
                        z.write(p, arc)
        with zipfile.ZipFile(parcial) as z:
            assert z.testzip() is None
            n = len(z.namelist())
        shutil.move(parcial, DESTINO)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    mb = os.path.getsize(DESTINO) / 1e6
    print(f"{os.path.basename(DESTINO)}: {n} arquivos, {mb:.1f} MB (limite {LIMITE_MB:.0f} MB)")
    if mb > LIMITE_MB:
        raise SystemExit("ACIMA DO LIMITE DO MOODLE")


if __name__ == "__main__":
    main()
