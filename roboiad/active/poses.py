"""OpenGL camera proposals shared with the calibrated runner."""
import math
import numpy as np


def rot_about(axis, deg):
    k = np.asarray(axis, float); k = k / (np.linalg.norm(k) + 1e-12)
    th = np.deg2rad(deg); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def lookat_c2w_gl(campos, target, up_world=(0., 0., 1.)):
    back = campos - target; back = back / (np.linalg.norm(back) + 1e-12)
    wu = np.asarray(up_world, float)
    if abs(float(back @ wu)) > 0.985: wu = np.array([0., 1., 0.])
    right = np.cross(wu, back); right /= (np.linalg.norm(right) + 1e-12)
    up = np.cross(back, right)
    T = np.eye(4); T[:3, 0] = right; T[:3, 1] = up; T[:3, 2] = back; T[:3, 3] = campos
    return T


def refine_pose(campos, center, deg, pull=0.0):
    """Offset the camera around the object center."""
    d = campos - center; u = d / (np.linalg.norm(d) + 1e-12)
    axis = np.array([0., 0., 1.])
    if abs(float(u @ axis)) > 0.95:
        h = np.cross(axis, u)
        axis = h / np.linalg.norm(h) if np.linalg.norm(h) > 1e-6 else np.array([1., 0., 0.])
    p_new = center + rot_about(axis, deg) @ (d * (1.0 - pull))
    return lookat_c2w_gl(p_new, center)
