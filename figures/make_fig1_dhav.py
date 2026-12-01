"""Fig. 1: DHAV-Hy render (MuJoCo, dhav1w.xml, 'stand' keyframe) with the hip / thigh / calf / wheel
joints of the front-left leg labelled, the trunk frame axes and the payload mounting area.

    MUJOCO_GL=glfw python make_fig1_dhav.py <path to dhav1w.xml> <out prefix>
Writes <out prefix>.png (300 dpi) and <out prefix>.pdf (vector labels over the raster render).
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

XML, OUT = sys.argv[1], sys.argv[2]
W, H = 1800, 1300
FOVY = 30.0

# ---- scene: the robot file plus a floor and soft lights (the robot model itself is unchanged)
spec = mujoco.MjSpec.from_file(XML)
tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                       rgb1=[0.93, 0.93, 0.93], rgb2=[0.86, 0.86, 0.86], width=512, height=512)
mat = spec.add_material(name="floor_mat", texrepeat=[8, 8], reflectance=0.05)
mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                 rgb1=[1, 1, 1], rgb2=[1, 1, 1], width=64, height=64)
spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], material="floor_mat",
                        contype=0, conaffinity=0)
spec.worldbody.add_light(pos=[1.5, 1.5, 3.0], dir=[-0.4, -0.4, -1.0], diffuse=[0.6, 0.6, 0.6], castshadow=True)
spec.worldbody.add_light(pos=[-1.5, 1.0, 2.5], dir=[0.5, -0.3, -1.0], diffuse=[0.35, 0.35, 0.35], castshadow=False)
spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
spec.visual.quality.shadowsize = 8192
spec.visual.global_.offwidth = W
spec.visual.global_.offheight = H

# camera: front-left, slightly above, looking at the trunk, so the FL leg faces the viewer
target = np.array([0.02, 0.0, 0.30])
cam_pos = np.array([1.45, 0.62, 0.80])
f = target - cam_pos
f /= np.linalg.norm(f)
r = np.cross(f, [0, 0, 1.0])
r /= np.linalg.norm(r)
u = np.cross(r, f)
spec.worldbody.add_camera(name="fig", pos=cam_pos, xyaxes=np.concatenate([r, u]), fovy=FOVY)

m = spec.compile()
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand"))
mujoco.mj_forward(m, d)

renderer = mujoco.Renderer(m, H, W)
renderer.update_scene(d, camera="fig")
img = renderer.render()

fy = (H / 2) / np.tan(np.deg2rad(FOVY) / 2)


def px(p):
    """World point -> pixel (x right, y down)."""
    c = np.asarray(p) - cam_pos
    z = c @ f
    return np.array([W / 2 + fy * (c @ r) / z, H / 2 - fy * (c @ u) / z])


def jid(name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)


base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
bpos, bR = d.xpos[base].copy(), d.xmat[base].reshape(3, 3).copy()

# trunk top surface from the trunk's own collision / visual geoms (body-frame AABBs)
V = []
for g in range(m.ngeom):
    if m.geom_bodyid[g] != base or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        continue
    mi = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
    vw = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
    V.append((vw - bpos) @ bR)  # trunk frame
V = np.concatenate(V)
top = V[:, 2].max()
near = V[V[:, 2] > top - 0.01]  # the flat top face
px_, py_ = 0.9 * np.abs(near[:, 0]).max(), 0.9 * np.abs(near[:, 1]).max()
plate = [bpos + bR @ np.array([sx * px_, sy * py_, top + 0.004]) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

# ---- figure
dpi = 300
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(img)
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
FS = 7.0
box = dict(boxstyle="round,pad=0.25", fc="white", ec="0.3", lw=0.5, alpha=0.92)

# payload mounting area (dashed outline on the trunk top)
ax.add_patch(Polygon([px(p) for p in plate], closed=True, fill=True, fc=(0.95, 0.6, 0.1, 0.18), ec=(0.85, 0.45, 0.0),
                     lw=1.0, ls="--"))
pc = px(np.mean(plate, axis=0))
ax.annotate("payload mounting area\n(top of trunk, $\\geq$10 kg)", pc, xytext=(pc[0] - 560, pc[1] - 150), fontsize=FS,
            ha="center", bbox=box, arrowprops=dict(arrowstyle="-", lw=0.6, color="0.2"))

# trunk frame axes at the base origin
o = px(bpos)
for k, (lab, col) in enumerate((("$x_b$", "#d62728"), ("$y_b$", "#2ca02c"), ("$z_b$", "#1f77b4"))):
    tip = px(bpos + bR[:, k] * 0.20)
    ax.add_patch(FancyArrowPatch(o, tip, arrowstyle="-|>", mutation_scale=9, lw=1.6, color=col, zorder=5))
    dvec = (tip - o) / (np.linalg.norm(tip - o) + 1e-9)
    ax.text(*(tip + dvec * 28), lab, color=col, fontsize=FS + 1, ha="center", va="center", zorder=6,
            fontweight="bold")
ax.plot(*o, "o", ms=3, color="k", zorder=6)
ax.annotate("trunk frame", o, xytext=(o[0] - 500, o[1] - 60), fontsize=FS, ha="center", va="center", bbox=box,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="0.2"))

# FL leg joints (anchor points), labels placed to the right of the robot
labels = [("FL_hip_joint", "hip (abduction)\nabout $x$"), ("FL_thigh_joint", "thigh\nabout $y$"),
          ("FL_calf_joint", "calf (knee)\nabout $y$"), ("FL_wheel_joint", "wheel (driven)\nabout $y$")]
pts = [px(d.xanchor[jid(n)]) for n, _ in labels]
xt = max(p[0] for p in pts) + 200
ys_ = np.linspace(min(p[1] for p in pts) - 120, max(p[1] for p in pts) + 60, len(pts))
for (n, lab), p, yt in zip(labels, pts, ys_):
    ax.plot(*p, "o", ms=4.5, mfc="#ffd400", mec="k", mew=0.7, zorder=7)
    ax.annotate(lab, p, xytext=(min(xt, W - 170), yt), fontsize=FS, ha="left", va="center", bbox=box, zorder=8,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.2", shrinkA=0, shrinkB=3))

fig.savefig(OUT + ".png", dpi=dpi)
fig.savefig(OUT + ".pdf", dpi=dpi)
print("wrote", OUT + ".png", OUT + ".pdf")
