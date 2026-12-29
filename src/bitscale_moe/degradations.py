"""Six deterministic aerial imaging physical degradations (severity 1..3)."""

from __future__ import annotations

import cv2
import numpy as np


DEGRADATION_TYPES = (
    "motion_blur",
    "haze",
    "low_light",
    "sensor_noise",
    "jpeg",
    "scale_jitter",
)


def apply_degradation(
    image_bgr: np.ndarray,
    kind: str,
    severity: int = 1,
    seed: int = 20261224,
) -> np.ndarray:
    """Apply a reproducible physical aerial degradation to a uint8 BGR image."""
    if severity not in (1, 2, 3):
        raise ValueError(f"severity must be 1, 2, or 3; got {severity}")
    if image_bgr.dtype != np.uint8:
        img = np.clip(image_bgr, 0, 255).astype(np.uint8)
    else:
        img = image_bgr.copy()
    rng = np.random.default_rng(seed)

    if kind == "motion_blur":
        ksize = {1: 5, 2: 9, 3: 15}[severity]
        angle = float(rng.uniform(0.0, 180.0))
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((ksize / 2 - 0.5, ksize / 2 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
        s = float(kernel.sum())
        if s > 1e-6:
            kernel /= s
        return cv2.filter2D(img, -1, kernel)

    if kind == "haze":
        # Atmospheric scattering model: I_haze = I * t + A * (1 - t)
        beta = {1: 0.28, 2: 0.48, 3: 0.68}[severity]
        h, w = img.shape[:2]
        yy = np.linspace(1.0, 0.3, h, dtype=np.float32)[:, None]  # top slightly hazier
        t = np.clip(np.exp(-beta * (1.0 + 0.6 * yy)), 0.12, 1.0)[..., None]
        atm = np.array([220.0, 224.0, 230.0], dtype=np.float32).reshape(1, 1, 3)
        out = img.astype(np.float32) * t + atm * (1.0 - t)
        return np.clip(out, 0, 255).astype(np.uint8)

    if kind == "low_light":
        gamma = {1: 1.6, 2: 2.3, 3: 3.1}[severity]
        gain = {1: 0.72, 2: 0.50, 3: 0.34}[severity]
        x = img.astype(np.float32) / 255.0
        y = np.power(np.clip(x, 0.0, 1.0), gamma) * gain
        return np.clip(y * 255.0, 0, 255).astype(np.uint8)

    if kind == "sensor_noise":
        # Poisson shot noise + Gaussian read noise
        read_std = {1: 6.0, 2: 12.0, 3: 20.0}[severity]
        shot_scale = {1: 120.0, 2: 60.0, 3: 30.0}[severity]
        x = img.astype(np.float32) / 255.0
        shot = rng.poisson(np.clip(x * shot_scale, 0.0, 1e6)).astype(np.float32) / shot_scale
        read = rng.normal(0.0, read_std / 255.0, size=x.shape).astype(np.float32)
        return np.clip((shot + read) * 255.0, 0, 255).astype(np.uint8)

    if kind == "jpeg":
        quality = {1: 45, 2: 25, 3: 12}[severity]
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("cv2.imencode failed for jpeg degradation")
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    if kind == "scale_jitter":
        # Downsample and upsample back to mimic altitude / optical resolution loss
        factor = {1: 0.75, 2: 0.55, 3: 0.40}[severity]
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(16, int(w * factor)), max(16, int(h * factor))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    raise ValueError(f"Unknown degradation kind: {kind}. Expected one of {DEGRADATION_TYPES}")
