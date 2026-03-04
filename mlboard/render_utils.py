"""Utilities for logging rendered images and 3D data to W&B."""

import wandb
import numpy as np


def log_renders(images, step=None, prefix="render", logger=None):
    """Log rendered images to W&B or a custom logger.

    Args:
        images: One of:
            - single image (numpy array H,W,C or H,W; PIL Image; torch tensor C,H,W)
            - list of images
            - dict of {"name": image} pairs
        step: Optional step number for W&B logging.
        prefix: Key prefix for W&B log (default "render").
        logger: Optional Logger instance. If None, uses wandb directly (backward-compat).
    """
    if logger is not None:
        if isinstance(images, dict):
            for name, img in images.items():
                logger.log_image(f"{prefix}/{name}", _to_numpy(img), step=step)
        elif isinstance(images, (list, tuple)):
            for i, img in enumerate(images):
                logger.log_image(f"{prefix}/{i}", _to_numpy(img), step=step)
        else:
            logger.log_image(prefix, _to_numpy(images), step=step)
        return

    log_dict = {}

    if isinstance(images, dict):
        for name, img in images.items():
            log_dict[f"{prefix}/{name}"] = wandb.Image(_to_numpy(img))
    elif isinstance(images, (list, tuple)):
        for i, img in enumerate(images):
            log_dict[f"{prefix}/{i}"] = wandb.Image(_to_numpy(img))
    else:
        log_dict[prefix] = wandb.Image(_to_numpy(images))

    wandb.log(log_dict, step=step)


def log_3d(data, step=None, key="scene/3d", logger=None):
    """Log 3D data to W&B or a custom logger.

    Args:
        data: One of:
            - numpy array Nx3 (points) or Nx6 (points + RGB colors)
            - file path to .glb/.gltf/.obj/.ply
            - trimesh.Scene or trimesh.Trimesh object (exported to GLB)
        step: Optional step number.
        key: W&B log key (default "scene/3d").
        logger: Optional Logger instance. If None, uses wandb directly (backward-compat).
    """
    if logger is not None:
        # For logger path: if data is a file path, pass directly; otherwise export to temp
        if isinstance(data, str):
            logger.log_3d(key, data, step=step)
        else:
            import tempfile, os
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
                    tmp_path = f.name
                # Try trimesh export
                try:
                    import trimesh
                    if isinstance(data, (trimesh.Scene, trimesh.Trimesh)):
                        data.export(tmp_path, file_type="glb")
                        logger.log_3d(key, tmp_path, step=step)
                        return
                except ImportError:
                    pass
                # Fallback: numpy point cloud — no file export, skip
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        return

    obj = _to_wandb_3d(data)
    wandb.log({key: obj}, step=step)


def _to_wandb_3d(data):
    """Convert various 3D data types to a wandb.Object3D."""
    if isinstance(data, np.ndarray):
        return wandb.Object3D(data)

    if isinstance(data, str):
        with open(data, "rb") as f:
            return wandb.Object3D(f)

    # trimesh object — export to GLB bytes
    try:
        import trimesh
        if isinstance(data, (trimesh.Scene, trimesh.Trimesh)):
            import tempfile, os
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
                    tmp_path = f.name
                data.export(tmp_path, file_type="glb")
                with open(tmp_path, "rb") as f:
                    return wandb.Object3D(f)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
    except ImportError:
        pass

    # Fallback
    return wandb.Object3D(data)


def _to_numpy(img):
    """Convert image to numpy array (H,W,C or H,W)."""
    if isinstance(img, np.ndarray):
        return img

    from PIL import Image
    if isinstance(img, Image.Image):
        return np.array(img)

    try:
        import torch
        if isinstance(img, torch.Tensor):
            t = img.detach().cpu()
            if t.ndim == 3 and t.shape[0] in (1, 3, 4):
                t = t.permute(1, 2, 0)
            if t.shape[-1] == 1:
                t = t.squeeze(-1)
            return t.numpy()
    except ImportError:
        pass

    return img
