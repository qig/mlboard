"""Logger abstractions for mlboard — W&B, TensorBoard, Console."""

from abc import ABC, abstractmethod


class Logger(ABC):
    """Base logger interface for mlboard simulations."""

    @abstractmethod
    def log_scalars(self, data, step=None):
        """Log scalar metrics.

        Args:
            data: dict of {key: scalar_value}.
            step: Optional step number.
        """

    @abstractmethod
    def log_image(self, key, image, step=None, caption=None):
        """Log a single image.

        Args:
            key: Log key (e.g. "render/3d_view").
            image: numpy array (H,W,C).
            step: Optional step number.
            caption: Optional image caption.
        """

    def log_3d(self, key, path, step=None):
        """Log a 3D asset (e.g. GLB file). Default: no-op.

        Args:
            key: Log key.
            path: Path to 3D file (e.g. .glb).
            step: Optional step number.
        """

    def init_run(self, project=None, config=None, **kwargs):
        """Initialize a logging run. Default: no-op.

        Args:
            project: Project name.
            config: dict of run config.
            **kwargs: Backend-specific arguments.
        """

    def finish(self):
        """Finalize the logging run. Default: no-op."""


class WandbLogger(Logger):
    """Logger that writes to Weights & Biases."""

    def __init__(self):
        self._run = None

    def init_run(self, project=None, config=None, **kwargs):
        import wandb
        from .wandb_utils import init_wandb

        self._run = init_wandb(project or "mlboard", config=config, **kwargs)
        return self._run

    def log_scalars(self, data, step=None):
        import wandb

        wandb.log(data, step=step)

    def log_image(self, key, image, step=None, caption=None):
        import wandb

        wandb.log({key: wandb.Image(image, caption=caption)}, step=step)

    def log_3d(self, key, path, step=None):
        import wandb

        with open(path, "rb") as f:
            wandb.log({key: wandb.Object3D(f)}, step=step)

    def finish(self):
        import wandb

        wandb.finish()


class TensorBoardLogger(Logger):
    """Logger that writes to TensorBoard.

    Requires tensorboard: pip install mlboard[tb]
    """

    def __init__(self, log_dir=None):
        self._writer = None
        self._log_dir = log_dir

    def init_run(self, project=None, config=None, **kwargs):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            raise ImportError(
                "TensorBoard is required. Install with: pip install mlboard[tb]"
            )

        log_dir = self._log_dir or kwargs.get("log_dir")
        self._writer = SummaryWriter(log_dir=log_dir)

        if config:
            self._writer.add_text("config", str(config))

    def log_scalars(self, data, step=None):
        if self._writer is None:
            return
        for key, value in data.items():
            self._writer.add_scalar(key, value, global_step=step)

    def log_image(self, key, image, step=None, caption=None):
        if self._writer is None:
            return
        import numpy as np

        img = image
        # TensorBoard expects (C, H, W)
        if isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[-1] in (1, 3, 4):
            img = img.transpose(2, 0, 1)
        self._writer.add_image(key, img, global_step=step)

    def finish(self):
        if self._writer is not None:
            self._writer.close()


class ConsoleLogger(Logger):
    """Logger that prints to stdout — useful for debugging without backends."""

    def init_run(self, project=None, config=None, **kwargs):
        print(f"[ConsoleLogger] run started | project={project}")
        if config:
            print(f"[ConsoleLogger] config: {config}")

    def log_scalars(self, data, step=None):
        items = " | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in data.items())
        print(f"[step {step}] {items}")

    def log_image(self, key, image, step=None, caption=None):
        shape = getattr(image, "shape", "?")
        print(f"[step {step}] image {key} shape={shape} caption={caption}")

    def log_3d(self, key, path, step=None):
        print(f"[step {step}] 3d {key} path={path}")

    def finish(self):
        print("[ConsoleLogger] run finished")
