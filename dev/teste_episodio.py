import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, ex1b
from ultralytics import YOLO
y = YOLO("yolov8n.pt")
seed = int(sys.argv[1]); steps = int(sys.argv[2])
rows, info = ex1b.rodar_episodio(1, seed, steps, y, gravar=False)
r = ex1b.resumo_ep(rows, info)
print({k: (round(v,2) if isinstance(v,float) else v) for k,v in r.items()})
for row in rows[::15]:
    print(row["step"], row["estado"], "v_odo %.1f v_f %.1f" % (row["v_odom"]*3.6, row["v_fluxo_filtrado"]*3.6), "det %.2f gt %.2f" % (row["desvio_det"], row["desvio_gt"]), "gap %.1f vrel %.1f" % (row["gap"], row["v_rel"]), "steer %.2f acc %.2f" % (row["steer"], row["acel"]), "veh", row["n_veic"])
