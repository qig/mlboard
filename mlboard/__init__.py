"""mlboard — Unified dashboard helpers for training and simulation."""

from .wandb_utils import init_wandb
from .render_utils import log_renders, log_3d
from .config import load_config, merge_config
from .loggers import Logger, WandbLogger, TensorBoardLogger, ConsoleLogger

__all__ = [
    "init_wandb",
    "log_renders",
    "log_3d",
    "load_config",
    "merge_config",
    "Logger",
    "WandbLogger",
    "TensorBoardLogger",
    "ConsoleLogger",
]

# scene_export requires trimesh (optional dep)
try:
    import trimesh as _trimesh  # noqa: F401
    from .scene_export import log_newton_3d
    __all__.append("log_newton_3d")
except ImportError:
    pass

# sim_runner requires newton + warp (not a dep, user must install)
try:
    import newton as _newton  # noqa: F401
    from .sim_runner import run_newton_example, run_newton_sim, run_sim
    __all__ += ["run_newton_example", "run_newton_sim", "run_sim"]
except ImportError:
    # run_sim can work without newton (with other engines), so also try importing it standalone
    try:
        from .sim_runner import run_sim
        __all__.append("run_sim")
    except ImportError:
        pass
