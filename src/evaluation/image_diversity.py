"""Image statistics, perceptual hashes, SSIM, FID/KID, and feature hooks."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


class ImageFeatureExtractor(Protocol):
    """Callable feature model: input NCHW RGB float tensor in [0, 1], output N x D."""

    def __call__(self, images: torch.Tensor) -> torch.Tensor: ...


class PerceptualDistance(Protocol):
    """Callable LPIPS-style model using two NCHW RGB tensors in [-1, 1]."""

    def __call__(
        self, first: torch.Tensor, second: torch.Tensor
    ) -> torch.Tensor: ...


def image_statistics(image_path: str | Path) -> dict[str, Any]:
    """Return decoded RGB dimensions, luminance, contrast, blur, and pHash."""
    path = Path(image_path)
    with Image.open(path) as opened:
        opened.verify()
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        if gray.size == 0:
            raise ValueError(f"Image is empty: {path}")
        if min(gray.shape) < 3:
            raise ValueError(f"Image is too small for blur measurement: {path}")
        laplacian = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        return {
            "width": image.width,
            "height": image.height,
            "color_mode": image.mode,
            "brightness_mean": float(gray.mean()),
            "contrast_stddev": float(gray.std()),
            "blur_laplacian_variance": float(laplacian.var()),
            "perceptual_hash": perceptual_hash(image),
            "file_size": path.stat().st_size,
        }


def perceptual_hash(image: Image.Image) -> str:
    """Compute a deterministic 64-bit DCT perceptual hash using NumPy only."""
    grayscale = np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
        dtype=np.float64,
    )
    coordinates = np.arange(32, dtype=np.float64)
    frequencies = np.arange(8, dtype=np.float64)[:, None]
    cosine = np.cos((np.pi / 32.0) * (coordinates + 0.5) * frequencies)
    cosine[0] *= 1.0 / math.sqrt(2.0)
    cosine *= math.sqrt(2.0 / 32.0)
    coefficients = cosine @ grayscale @ cosine.T
    low_frequency = coefficients[:8, :8].reshape(-1)
    median = np.median(low_frequency[1:])
    bits = low_frequency > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming_distance(first: str, second: str) -> int:
    if len(first) != len(second):
        raise ValueError("Perceptual hash values must have equal length.")
    try:
        return (int(first, 16) ^ int(second, 16)).bit_count()
    except ValueError as error:
        raise ValueError("Perceptual hashes must be hexadecimal strings.") from error


def find_perceptual_duplicates(
    records: Sequence[dict[str, Any]],
    *,
    max_hamming_distance: int = 4,
) -> list[dict[str, Any]]:
    """Return candidate duplicate pairs; hashes are a review signal, not proof."""
    if max_hamming_distance < 0:
        raise ValueError("max_hamming_distance must be non-negative.")
    duplicates: list[dict[str, Any]] = []
    root: dict[str, Any] | None = None
    for record in records:
        image_hash = record.get("perceptual_hash")
        if not isinstance(image_hash, str):
            continue
        hash_value = int(image_hash, 16)
        if root is None:
            root = {"value": hash_value, "records": [record], "children": {}}
            continue

        candidates: list[tuple[dict[str, Any], int]] = []
        pending = [root]
        while pending:
            node = pending.pop()
            distance = (hash_value ^ node["value"]).bit_count()
            if distance <= max_hamming_distance:
                candidates.extend((previous, distance) for previous in node["records"])
            lower = distance - max_hamming_distance
            upper = distance + max_hamming_distance
            pending.extend(
                child
                for edge_distance, child in node["children"].items()
                if lower <= edge_distance <= upper
            )
        for previous, distance in candidates:
            duplicates.append(
                {
                    "first_generated_image_id": previous.get("generated_image_id"),
                    "second_generated_image_id": record.get("generated_image_id"),
                    "first_image_path": previous.get("generated_image_path"),
                    "second_image_path": record.get("generated_image_path"),
                    "hamming_distance": distance,
                    "status": "candidate_requires_review",
                }
            )

        node = root
        while True:
            distance = (hash_value ^ node["value"]).bit_count()
            if distance == 0:
                node["records"].append(record)
                break
            child = node["children"].get(distance)
            if child is None:
                node["children"][distance] = {
                    "value": hash_value,
                    "records": [record],
                    "children": {},
                }
                break
            node = child
    return duplicates


def calculate_fid(
    real_features: torch.Tensor,
    generated_features: torch.Tensor,
) -> float:
    """Compute FID from two feature matrices, requiring at least two samples."""
    real = torch.as_tensor(real_features, dtype=torch.float64)
    generated = torch.as_tensor(
        generated_features,
        dtype=torch.float64,
        device=real.device,
    )
    if (
        real.ndim != 2
        or generated.ndim != 2
        or real.shape[1] != generated.shape[1]
        or real.shape[1] <= 0
        or real.shape[0] < 2
        or generated.shape[0] < 2
    ):
        raise ValueError("FID requires two N x D feature matrices with N >= 2 and matching D.")
    if not bool(torch.isfinite(real).all() and torch.isfinite(generated).all()):
        raise ValueError("FID feature matrices must contain only finite values.")

    mean_real = real.mean(dim=0)
    mean_generated = generated.mean(dim=0)
    covariance_real = torch.atleast_2d(torch.cov(real.T))
    covariance_generated = torch.atleast_2d(torch.cov(generated.T))
    covariance_real = (covariance_real + covariance_real.T) / 2.0
    covariance_generated = (covariance_generated + covariance_generated.T) / 2.0

    eigenvalues, eigenvectors = torch.linalg.eigh(covariance_real)
    root_real = (
        eigenvectors
        * eigenvalues.clamp_min(0).sqrt().unsqueeze(0)
    ) @ eigenvectors.T
    middle = root_real @ covariance_generated @ root_real
    middle = (middle + middle.T) / 2.0
    middle_eigenvalues = torch.linalg.eigvalsh(middle).clamp_min(0)
    distance = (
        (mean_real - mean_generated).square().sum()
        + torch.trace(covariance_real)
        + torch.trace(covariance_generated)
        - 2.0 * middle_eigenvalues.sqrt().sum()
    )
    value = float(distance.clamp_min(0).item())
    if not math.isfinite(value):
        raise FloatingPointError("FID calculation produced a non-finite result.")
    return value


def _polynomial_kernel(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    degree: int,
    gamma: float,
    coef0: float,
) -> torch.Tensor:
    return (gamma * (first @ second.T) + coef0).pow(degree)


def calculate_kid(
    real_features: torch.Tensor,
    generated_features: torch.Tensor,
    *,
    subsets: int = 50,
    subset_size: int = 1000,
    seed: int = 42,
    degree: int = 3,
    gamma: float | None = None,
    coef0: float = 1.0,
) -> dict[str, float | int]:
    """Compute unbiased polynomial-kernel KID and report subset configuration."""
    real = torch.as_tensor(real_features, dtype=torch.float64, device="cpu")
    generated = torch.as_tensor(generated_features, dtype=torch.float64, device="cpu")
    if (
        real.ndim != 2
        or generated.ndim != 2
        or real.shape[1] != generated.shape[1]
        or real.shape[1] <= 0
        or real.shape[0] < 2
        or generated.shape[0] < 2
    ):
        raise ValueError("KID requires two N x D feature matrices with N >= 2 and matching D.")
    if subsets <= 0 or subset_size < 2 or degree <= 0:
        raise ValueError("KID subsets, subset_size, and degree must be positive.")
    if not bool(torch.isfinite(real).all() and torch.isfinite(generated).all()):
        raise ValueError("KID feature matrices must contain only finite values.")

    selected_size = min(subset_size, real.shape[0], generated.shape[0])
    selected_gamma = gamma if gamma is not None else 1.0 / real.shape[1]
    if selected_gamma <= 0 or not math.isfinite(selected_gamma):
        raise ValueError("KID gamma must be finite and positive.")
    if not math.isfinite(coef0):
        raise ValueError("KID coef0 must be finite.")
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(subsets):
        real_indices = rng.sample(range(real.shape[0]), selected_size)
        generated_indices = rng.sample(range(generated.shape[0]), selected_size)
        real_subset = real[real_indices]
        generated_subset = generated[generated_indices]
        real_kernel = _polynomial_kernel(
            real_subset,
            real_subset,
            degree=degree,
            gamma=selected_gamma,
            coef0=coef0,
        )
        generated_kernel = _polynomial_kernel(
            generated_subset,
            generated_subset,
            degree=degree,
            gamma=selected_gamma,
            coef0=coef0,
        )
        cross_kernel = _polynomial_kernel(
            real_subset,
            generated_subset,
            degree=degree,
            gamma=selected_gamma,
            coef0=coef0,
        )
        diagonal_mask = ~torch.eye(selected_size, dtype=torch.bool)
        estimate = (
            real_kernel[diagonal_mask].mean()
            + generated_kernel[diagonal_mask].mean()
            - 2.0 * cross_kernel.mean()
        )
        estimates.append(float(estimate.item()))
    mean = float(np.mean(estimates))
    std = float(np.std(estimates, ddof=1)) if len(estimates) > 1 else 0.0
    if not math.isfinite(mean) or not math.isfinite(std):
        raise FloatingPointError("KID calculation produced a non-finite result.")
    return {
        "mean": mean,
        "std": std,
        "subsets": subsets,
        "subset_size": selected_size,
        "feature_dimension": int(real.shape[1]),
    }


def extract_image_features(
    image_paths: Sequence[str | Path],
    extractor: ImageFeatureExtractor | torch.nn.Module,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
    input_size: int = 299,
) -> torch.Tensor:
    """Extract features without downloading weights; plugin owns model transforms.

    The extractor receives RGB NCHW tensors in [0, 1]. It must return a tensor
    of shape (batch, features); pretrained weights must already be available.
    """
    resolved_device = torch.device(device)
    if batch_size <= 0 or input_size <= 0:
        raise ValueError("batch_size and input_size must be positive.")
    if isinstance(extractor, torch.nn.Module):
        extractor = extractor.to(resolved_device).eval()
    outputs: list[torch.Tensor] = []
    for start in range(0, len(image_paths), batch_size):
        tensors = []
        for image_path in image_paths[start : start + batch_size]:
            with Image.open(image_path) as opened:
                image = ImageOps.fit(
                    opened.convert("RGB"),
                    (input_size, input_size),
                    method=Image.Resampling.BICUBIC,
                )
                array = np.asarray(image, dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(array).permute(2, 0, 1))
        if not tensors:
            continue
        batch = torch.stack(tensors).to(resolved_device)
        with torch.inference_mode():
            features = extractor(batch)
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError("Feature extractor must return a 2D tensor (batch, features).")
        if features.shape[0] != batch.shape[0]:
            raise ValueError("Feature extractor changed the batch dimension.")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("Feature extractor returned non-finite values.")
        outputs.append(features.detach().to(device="cpu", dtype=torch.float64))
    if not outputs:
        raise ValueError("Cannot extract features from an empty image list.")
    return torch.cat(outputs, dim=0)


def ssim_score(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    window_size: int = 11,
) -> float:
    """Compute channel-wise Gaussian-window SSIM for aligned NCHW [0, 1] images."""
    if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 3:
        raise ValueError("window_size must be an integer of at least 3.")
    first = torch.as_tensor(first, dtype=torch.float32)
    second = torch.as_tensor(second, dtype=torch.float32, device=first.device)
    if first.ndim == 3:
        first = first.unsqueeze(0)
    if second.ndim == 3:
        second = second.unsqueeze(0)
    if first.shape != second.shape or first.ndim != 4:
        raise ValueError("SSIM inputs must be aligned NCHW images with matching shape.")
    if not bool(torch.isfinite(first).all() and torch.isfinite(second).all()):
        raise ValueError("SSIM inputs must contain finite values.")
    if (
        float(first.min()) < 0
        or float(first.max()) > 1
        or float(second.min()) < 0
        or float(second.max()) > 1
    ):
        raise ValueError("SSIM inputs must be scaled to [0, 1].")
    if first.shape[-2] < 3 or first.shape[-1] < 3:
        raise ValueError("SSIM image dimensions must be at least 3.")
    size = min(window_size, first.shape[-2], first.shape[-1])
    if size % 2 == 0:
        size -= 1
    size = max(3, size)
    coordinates = torch.arange(size, device=first.device, dtype=first.dtype)
    coordinates -= (size - 1) / 2.0
    gaussian = torch.exp(-(coordinates**2) / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    kernel_2d = torch.outer(gaussian, gaussian)
    channels = first.shape[1]
    kernel = kernel_2d.expand(channels, 1, size, size).contiguous()
    padding = size // 2

    def gaussian_filter(image: torch.Tensor) -> torch.Tensor:
        padded = F.pad(
            image,
            (padding, padding, padding, padding),
            mode="reflect",
        )
        return F.conv2d(padded, kernel, groups=channels)

    mean_first = gaussian_filter(first)
    mean_second = gaussian_filter(second)
    variance_first = (
        gaussian_filter(first * first)
        - mean_first.square()
    )
    variance_second = (
        gaussian_filter(second * second)
        - mean_second.square()
    )
    covariance = (
        gaussian_filter(first * second)
        - mean_first * mean_second
    )
    c1, c2 = 0.01**2, 0.03**2
    score = (
        (2 * mean_first * mean_second + c1)
        * (2 * covariance + c2)
        / (
            (mean_first.square() + mean_second.square() + c1)
            * (variance_first + variance_second + c2)
        )
    )
    value = float(score.mean().item())
    if not math.isfinite(value):
        raise FloatingPointError("SSIM calculation produced a non-finite result.")
    return value
