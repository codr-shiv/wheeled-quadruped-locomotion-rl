"""Reference implementation of the v3 CG xy-zone reward (numpy, one robot)."""
import numpy as np
R_CIRCLE = 0.07            # m, around the trunk's geometric centre
TRUNK_HALF = (0.1781, 0.10)  # trunk_collision box half-sizes x, y (dhav1w.xml)
W_IN, W2, W4, S, CAP = 1.0, 3.0, 30.0, 0.02, 180.0

def ray_to_rect(ux, uy, a, b):
    """distance from the centre to the rectangle edge along unit direction (ux, uy)"""
    tx = a / abs(ux) if abs(ux) > 1e-9 else np.inf
    ty = b / abs(uy) if abs(uy) > 1e-9 else np.inf
    return min(tx, ty)

def dist_outside_rect(p, a, b):
    dx, dy = max(abs(p[0]) - a, 0.0), max(abs(p[1]) - b, 0.0)
    return np.hypot(dx, dy)

def signed_dist_outside_poly(p, poly):
    """>0 outside the convex polygon (CCW), <0 inside"""
    best = -np.inf
    for i in range(len(poly)):
        a, b = np.asarray(poly[i]), np.asarray(poly[(i + 1) % len(poly)])
        e = b - a; n = np.array([e[1], -e[0]]) / np.linalg.norm(e)   # outward normal for CCW
        best = max(best, float(np.dot(np.asarray(p) - a, n)))
    return best

def cg_zone(cg_xy, quad, mode="constant"):
    """cg_xy: gravity-projected CG relative to the projected trunk centre, trunk yaw frame.
    quad: 4 wheel contact points (CCW) in the same frame. Returns (zone, reward_per_s)."""
    d = float(np.hypot(*cg_xy))
    if d <= R_CIRCLE:
        r = W_IN if mode == "constant" else W_IN * 1.5 * (1 - d / R_CIRCLE)
        return 1, r
    e_q = signed_dist_outside_poly(cg_xy, quad)
    e_t = dist_outside_rect(cg_xy, *TRUNK_HALF)
    if e_q > 0:                                    # zone 4: outside the support quadrilateral
        z3_at_edge = W2 * (1 + (max(e_t, 0) / S) ** 2)
        return 4, -min(z3_at_edge + W4 * (1 + (e_q / S) ** 2), CAP)
    if e_t > 0:                                    # zone 3: outside trunk, inside quad
        return 3, -W2 * (1 + (e_t / S) ** 2)
    u = (d - R_CIRCLE) / (ray_to_rect(cg_xy[0] / d, cg_xy[1] / d, *TRUNK_HALF) - R_CIRCLE)
    return 2, -W2 * min(max(u, 0.0), 1.0)          # zone 2: linear 0 -> -W2 at the trunk edge

def hip_zone_need(cg_xy, quad):
    """0 inside the circle, ramps 0 -> 1 across zone 2, 1 outside the trunk"""
    z, _ = cg_zone(cg_xy, quad)
    if z == 1: return 0.0
    if z >= 3: return 1.0
    d = float(np.hypot(*cg_xy))
    return min(max((d - R_CIRCLE) / (ray_to_rect(cg_xy[0] / d, cg_xy[1] / d, *TRUNK_HALF) - R_CIRCLE), 0), 1)
