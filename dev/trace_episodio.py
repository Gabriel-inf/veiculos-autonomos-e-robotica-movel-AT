import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, ex1b, md_utils as U, agente_md as AM
from common import imwrite
from ultralytics import YOLO
y = YOLO("yolov8n.pt")
seed = int(sys.argv[1]); k0 = int(sys.argv[2]); k1 = int(sys.argv[3]); every = int(sys.argv[4]) if len(sys.argv) > 4 else 3
env = U.make_env(traffic_density=0.15, map_str=ex1b.MAPA, seed=seed, crash_vehicle_done=False, crash_object_done=False, out_of_road_done=True)
obs,_ = env.reset(); ag = AM.AgenteModular(env, y, ex1b.params_md(), log=print)
for k in range(k1):
    frame = U.camera_image(obs)
    a, tm = ag.passo(frame)
    u = ag.ultimo
    if k >= k0 and k % every == 0:
        lane = env.agent.lane; s, lat = lane.local_coordinates(env.agent.position)
        hd = lane.heading_theta_at(s); he = (env.agent.heading_theta - hd + np.pi) % (2*np.pi) - np.pi
        R = getattr(lane, "radius", np.inf) if lane.__class__.__name__ == "CircularLane" else np.inf
        dirc = getattr(lane, "direction", 0)
        print(k, u["estado"][:5], u["res"].get("modo"), int(u["res"]["ok"]), "off %.2f gt %.2f" % (u["res"]["offset"], lat), "c %.2f alvo %.2f" % (ag.plan.c_orig, u["alvo"]),
              "k %.4f kgt %.4f" % (u["kappa"], (dirc/R if np.isfinite(R) else 0)), "st %.3f" % a[0], "psi %.3f" % he, "w %.2f" % u["res"]["lane_w"],
              "v %.1f/%.1f %s" % (u["v"]*3.6, u["v_odo"]*3.6, u["fonte_v"][:3]), "gap %.1f" % u["e"].gap, "idx", env.agent.lane_index[-1])
        if k % 10 == 0: imwrite(f"dev/dbg_{k}.jpg", ag.hud(frame))
    obs, r, te, tr, info = env.step(a)
    if te or tr: print("end", k, info.get("out_of_road"), info.get("arrive_dest")); break
env.close()
