"""Simulation runners for mlboard — generic and Newton-specific."""

import tempfile
import os


_DEFAULTS = dict(
    num_frames=300,
    fps=100,
    sim_substeps=10,
    log_every=30,
    log_3d_scene=True,
)


def run_sim(
    engine,
    logger=None,
    config_file=None,
    project="mlboard-sim",
    num_frames=None,
    fps=None,
    sim_substeps=None,
    log_every=None,
    log_3d_scene=None,
    **overrides,
):
    """Run a simulation with any engine and any logger.

    Args:
        engine: A SimEngine instance (already constructed).
        logger: A Logger instance. If None, defaults to ConsoleLogger.
        config_file: Optional YAML config file (values overridden by kwargs).
        project: Project name for the logger.
        num_frames: Number of simulation frames.
        fps: Frames per second.
        sim_substeps: Physics substeps per frame.
        log_every: Log rendered frame / 3D scene every N frames.
        log_3d_scene: Whether to export and log 3D scenes.
        **overrides: Extra config overrides (override both YAML and defaults).
    """
    from .config import merge_config

    # Merge order: hard defaults < YAML < explicit kwargs/overrides
    cfg = dict(_DEFAULTS)
    if config_file:
        yaml_cfg = merge_config(config_file)
        cfg.update(yaml_cfg)

    # Apply explicitly-passed named params (non-None only)
    explicit = {k: v for k, v in dict(
        num_frames=num_frames, fps=fps, sim_substeps=sim_substeps,
        log_every=log_every, log_3d_scene=log_3d_scene,
    ).items() if v is not None}
    cfg.update(explicit)
    cfg.update({k: v for k, v in overrides.items() if v is not None})

    num_frames = cfg["num_frames"]
    fps = cfg["fps"]
    sim_substeps = cfg["sim_substeps"]
    log_every = cfg["log_every"]
    log_3d_scene = cfg["log_3d_scene"]

    if logger is None:
        from .loggers import ConsoleLogger
        logger = ConsoleLogger()

    logger.init_run(project=project, config=cfg)

    engine.setup()
    frame_dt = 1.0 / fps
    sim_time = 0.0

    print(f"Running simulation for {num_frames} frames...")

    try:
        for frame in range(num_frames):
            engine.step(frame_dt, sim_substeps)
            sim_time += frame_dt

            # Log metrics
            metrics = engine.get_metrics(frame)
            metrics["sim/time"] = sim_time
            logger.log_scalars(metrics, step=frame)

            # Render + log at intervals
            if (frame + 1) % log_every == 0 or frame == 0:
                frame_np = engine.render_frame(sim_time)
                logger.log_image(
                    "render/3d_view", frame_np, step=frame,
                    caption=f"t={sim_time:.2f}s",
                )

                # 3D export
                if log_3d_scene:
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
                            tmp_path = f.name
                        result = engine.export_3d(tmp_path)
                        if result is not None:
                            logger.log_3d("scene/3d", tmp_path, step=frame)
                    finally:
                        if tmp_path and os.path.exists(tmp_path):
                            os.unlink(tmp_path)

                print(f"  Frame {frame + 1}/{num_frames} | t={sim_time:.2f}s")
    finally:
        engine.close()
        logger.finish()

    print("Done!")


def run_newton_sim(
    example_cls,
    project="newton-sim",
    services=None,
    num_frames=None,
    fps=None,
    sim_substeps=None,
    log_every=None,
    render_width=1024,
    render_height=768,
    log_3d_scene=None,
    config=None,
    config_file=None,
    logger=None,
    **wandb_kwargs,
):
    """Run a Newton simulation class with logging (backward-compatible).

    If no logger is provided, defaults to WandbLogger.

    Args:
        example_cls: A Newton Example class.
        project: Project name.
        services: Optional dict of service links (W&B only).
        num_frames: Number of frames to simulate.
        fps: Frames per second.
        sim_substeps: Physics substeps per frame.
        log_every: Log rendered frame / 3D scene every N frames.
        render_width: GL render width.
        render_height: GL render height.
        log_3d_scene: Whether to export and log GLB 3D scenes.
        config: Extra config dict (logged to run).
        config_file: Optional YAML config file.
        logger: Optional Logger instance (default: WandbLogger).
        **wandb_kwargs: Extra kwargs for WandbLogger.init_run().
    """
    from .engines import NewtonEngine

    engine = NewtonEngine(example_cls, render_width=render_width, render_height=render_height)

    if logger is None:
        from .loggers import WandbLogger
        logger = WandbLogger()
        # For WandbLogger, pass services and extra wandb kwargs via init_run
        _orig_init = logger.init_run

        def _patched_init(project=None, config=None, **kw):
            kw.setdefault("services", services)
            kw.update(wandb_kwargs)
            return _orig_init(project=project, config=config, **kw)

        logger.init_run = _patched_init

    # Merge extra config into overrides
    overrides = {}
    if config:
        overrides.update(config)

    run_sim(
        engine,
        logger=logger,
        config_file=config_file,
        project=project,
        num_frames=num_frames,
        fps=fps,
        sim_substeps=sim_substeps,
        log_every=log_every,
        log_3d_scene=log_3d_scene,
        **overrides,
    )


def run_newton_example(
    name,
    project="newton-sim",
    services=None,
    num_frames=None,
    fps=None,
    sim_substeps=None,
    log_every=None,
    render_width=1024,
    render_height=768,
    log_3d_scene=None,
    config_file=None,
    logger=None,
    **wandb_kwargs,
):
    """Run a built-in Newton example by name (backward-compatible).

    Args:
        name: Newton example name (e.g. "basic_pendulum").
        project: W&B project name.
        services: Optional dict of service links for W&B notes.
        num_frames: Number of simulation frames.
        fps: Frames per second.
        sim_substeps: Physics substeps per frame.
        log_every: Log rendered frame / 3D scene every N frames.
        render_width: GL render width.
        render_height: GL render height.
        log_3d_scene: Whether to export and log GLB 3D scenes.
        config_file: Optional YAML config file.
        logger: Optional Logger instance (default: WandbLogger).
        **wandb_kwargs: Extra kwargs for init_wandb().
    """
    # Dynamic import of Newton example — try dotted paths
    # e.g. "basic_pendulum" → "newton.examples.basic.example_basic_pendulum"
    #       or "basic.example_basic_pendulum" directly
    example_module = None
    tried = []
    for module_path in [
        f"newton.examples.{name}",
        f"newton.examples.basic.example_{name}",
        f"newton.examples.basic.example_basic_{name}",
    ]:
        tried.append(module_path)
        try:
            example_module = __import__(module_path, fromlist=[module_path.split(".")[-1]])
            break
        except ImportError:
            continue

    if example_module is None:
        raise RuntimeError(
            f"Could not import Newton example '{name}'. Tried: {tried}"
        )

    # Find the Example class — prefer 'Example' attr, else first class with step+render
    example_cls = getattr(example_module, "Example", None)
    if example_cls is None:
        for attr_name in dir(example_module):
            obj = getattr(example_module, attr_name)
            if (isinstance(obj, type) and
                    hasattr(obj, "step") and hasattr(obj, "render")):
                example_cls = obj
                break

    if example_cls is None:
        raise RuntimeError(
            f"Could not find an Example class in {example_module.__name__}"
        )

    run_newton_sim(
        example_cls,
        project=project,
        services=services,
        num_frames=num_frames,
        fps=fps,
        sim_substeps=sim_substeps,
        log_every=log_every,
        render_width=render_width,
        render_height=render_height,
        log_3d_scene=log_3d_scene,
        config={"example": name},
        config_file=config_file,
        logger=logger,
        **wandb_kwargs,
    )
