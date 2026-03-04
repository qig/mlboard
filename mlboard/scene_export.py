"""Newton physics scene export to GLTF/GLB for W&B 3D logging."""

import numpy as np


def newton_state_to_glb(model, state, path):
    """Export Newton simulation state to a GLB file.

    Iterates over model shapes, generates geometry via trimesh,
    applies world transforms from state, and exports as GLB.

    Args:
        model: Newton Model object.
        state: Newton State object (contains body_q transforms).
        path: Output file path (should end in .glb).
    """
    import trimesh

    scene = trimesh.Scene()
    body_q = state.body_q.numpy()

    shape_count = model.shape_count if hasattr(model, "shape_count") else 0

    for i in range(shape_count):
        body_idx = int(model.shape_body.numpy()[i])
        geo_type = int(model.shape_geo_type.numpy()[i])
        geo_scale = model.shape_geo_scale.numpy()[i]

        # Body world transform: [px, py, pz, qx, qy, qz, qw]
        bq = body_q[body_idx]
        pos = bq[:3]
        quat_xyzw = bq[3:7]
        # trimesh uses [w, x, y, z]
        quat_wxyz = [float(quat_xyzw[3]), float(quat_xyzw[0]),
                     float(quat_xyzw[1]), float(quat_xyzw[2])]

        mesh = _shape_to_trimesh(geo_type, geo_scale)
        if mesh is None:
            continue

        tf = trimesh.transformations.quaternion_matrix(quat_wxyz)
        tf[:3, 3] = pos
        scene.add_geometry(mesh, transform=tf)

    # Add ground plane
    ground = trimesh.creation.box(extents=[10.0, 10.0, 0.01])
    ground.visual.face_colors = [180, 180, 180, 255]
    scene.add_geometry(ground, transform=trimesh.transformations.translation_matrix([0, 0, -0.005]))

    scene.export(path, file_type="glb")


def _shape_to_trimesh(geo_type, geo_scale):
    """Convert a Newton shape type + scale to a trimesh geometry."""
    import trimesh

    # Newton geo types: 0=sphere, 1=box, 2=capsule, 3=cylinder, 6=mesh
    sx, sy, sz = float(geo_scale[0]), float(geo_scale[1]), float(geo_scale[2])

    if geo_type == 0:  # sphere
        return trimesh.creation.icosphere(radius=sx)
    elif geo_type == 1:  # box (half-extents)
        return trimesh.creation.box(extents=[sx * 2, sy * 2, sz * 2])
    elif geo_type == 2:  # capsule
        return trimesh.creation.capsule(height=sy * 2, radius=sx)
    elif geo_type == 3:  # cylinder
        return trimesh.creation.cylinder(radius=sx, height=sy * 2)
    else:
        return None


def log_newton_3d(model, state, step=None, key="scene/3d", logger=None):
    """Export Newton state to GLB and log to W&B (or custom logger) as Object3D.

    Args:
        model: Newton Model object.
        state: Newton State object.
        step: Optional step number.
        key: Log key.
        logger: Optional Logger instance. If None, uses wandb directly (backward-compat).
    """
    import tempfile
    import os

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
            tmp_path = f.name
        newton_state_to_glb(model, state, tmp_path)

        if logger is not None:
            logger.log_3d(key, tmp_path, step=step)
        else:
            import wandb
            with open(tmp_path, "rb") as f:
                wandb.log({key: wandb.Object3D(f)}, step=step)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
