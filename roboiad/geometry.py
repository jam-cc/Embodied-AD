"""Explicit calibration and image contracts, independent of the robot vendor."""
import numpy as np
from PIL import Image


def validate_pose(value):
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('Pose must be a finite 4x4 matrix')
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Pose must have homogeneous last row [0,0,0,1]')
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4):
        raise ValueError('Pose rotation must be orthonormal with determinant +1')
    return pose


def camera_from_reference(T_base_camera, T_base_reference):
    """T_camera_reference = inverse(T_base_camera) @ T_base_reference.

    T_A_B transforms homogeneous column vectors from frame B to frame A.
    Camera frame is OpenCV: x right, y down, z forward. Translation must use
    the same length unit as the GS reference models (training scene units).
    """
    return np.linalg.inv(validate_pose(T_base_camera)) @ validate_pose(T_base_reference)


def validate_intrinsics(value):
    K = np.asarray(value, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError('K must be finite and 3x3')
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError('Invalid pinhole intrinsics')
    if not np.isclose(K[0, 1], 0):
        raise ValueError('Rectify camera skew before using the gsplat renderer')
    return K


def composite(rgb, mask):
    image = np.asarray(rgb.convert('RGB') if isinstance(rgb, Image.Image) else rgb)
    foreground = np.asarray(mask)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('RGB must be uint8 with shape HxWx3')
    if foreground.shape != image.shape[:2]:
        raise ValueError('Foreground mask must have the same HxW as RGB')
    if not np.isfinite(foreground).all():
        raise ValueError('Foreground mask must be finite')
    foreground = foreground > 0
    if not foreground.any():
        raise ValueError('Foreground mask is empty')
    return Image.fromarray(np.where(foreground[..., None], image, 255).astype(np.uint8))


def crop_rect(pil, cx, cy, length, canvas=490, bg=(255, 255, 255)):
    half = length / 2
    W, H = pil.size
    box = (int(cx-half), int(cy-half), int(cx+half), int(cy+half))
    cv = Image.new('RGB', (int(length)+2, int(length)+2), bg)
    sx, sy = max(0, box[0]), max(0, box[1])
    ex, ey = min(W, box[2]), min(H, box[3])
    if ex > sx and ey > sy:
        cv.paste(pil.crop((sx, sy, ex, ey)), (sx-box[0], sy-box[1]))
    return cv.resize((canvas, canvas))


def restore_crop_map(data, crop_box, image_size):
    """Place a square crop map using crop_rect's exact canvas geometry."""
    import cv2
    cx, cy, length = crop_box
    width, height = image_size
    side = int(length) + 2
    data = cv2.resize(np.asarray(data, dtype=np.float32), (side, side))
    full = np.zeros((height, width), np.float32)
    x0, y0 = int(cx-length/2), int(cy-length/2)
    # crop_rect copies only up to the truncated right/bottom bounds.
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(width, int(cx+length/2)), min(height, int(cy+length/2))
    if xe > xs and ye > ys:
        full[ys:ye, xs:xe] = data[ys-y0:ye-y0, xs-x0:xe-x0]
    return full


def shared_crop(query, references, canvas=490, fill=.66):
    boxes = []
    for ref in references:
        yy, xx = np.where((255-np.asarray(ref).astype(np.int16)).sum(-1) > 42)
        if len(xx) >= 200:
            boxes.append((xx.min(), yy.min(), xx.max(), yy.max()))
    if not boxes:
        raise ValueError('References are outside the image or too small; check pose, units and K')
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    length = max(x1-x0, y1-y0)/fill
    cx, cy = (x0+x1)/2, (y0+y1)/2
    if length <= 0 or length > 8*max(query.size):
        raise ValueError('Unreasonable crop; check pose, calibration and model length units')
    return crop_rect(query, cx, cy, length, canvas), [crop_rect(r, cx, cy, length, canvas) for r in references], (cx, cy, length)
