# mlboard

Unified dashboard helpers for ML training and physics simulation.

## Install

```bash
# Core (training)
pip install mlboard

# With visualization extras
pip install mlboard[viz]

# With simulation / 3D export
pip install mlboard[sim]

# With YAML config support
pip install mlboard[config]

# With TensorBoard logging
pip install mlboard[tb]

# Everything
pip install mlboard[all]
```

From GitHub:
```bash
pip install git+https://github.com/qig/mlboard.git
```

## Quick Start

### Training

```python
from mlboard import init_wandb, log_renders
import numpy as np

run = init_wandb("my-training-project")

# Log images (numpy, PIL, or torch tensors)
log_renders(np.random.rand(64, 64, 3), step=0)

# Named images
log_renders({"rgb": rgb_img, "depth": depth_img}, step=step)

import wandb
wandb.finish()
```

### With Service Links

When running on a machine with services (e.g. Viser, TensorBoard), pass them as a dict:

```python
run = init_wandb("my-project", services={
    "Viser 3D": "http://my-host:8080",
    "TensorBoard": "http://my-host:6006",
})
```

Links appear in W&B run notes — making W&B the single entry point.

### 3D Logging

```python
from mlboard import log_3d
import numpy as np

# Point cloud (Nx3 or Nx6 with RGB)
points = np.random.rand(100, 6)
log_3d(points, step=0)

# GLB/GLTF file
log_3d("scene.glb", step=0)

# trimesh object
import trimesh
mesh = trimesh.creation.icosphere()
log_3d(mesh, step=0)
```

### Newton Physics Simulation

Run a built-in Newton example with automatic W&B logging:

```python
from mlboard import run_newton_example

run_newton_example("basic_pendulum", project="demo-newton-sim", num_frames=300)
```

This logs rendered frames, interactive 3D GLB scenes, and physics metrics.

### Generic Simulation (v0.2)

Use `run_sim` with any engine and logger:

```python
from mlboard import run_sim, ConsoleLogger
from mlboard.engines import NewtonEngine

engine = NewtonEngine(MySimClass, render_width=320, render_height=240)
run_sim(engine, logger=ConsoleLogger(), num_frames=100, log_every=50)
```

### YAML Configuration (v0.2)

```yaml
# sim_config.yaml
num_frames: 500
fps: 60
log_every: 50
```

```python
from mlboard import run_newton_example

# Load from YAML, kwargs override YAML values
run_newton_example("basic_pendulum", config_file="sim_config.yaml", fps=120)
```

### Custom Loggers (v0.2)

```python
from mlboard import WandbLogger, ConsoleLogger
from mlboard.loggers import TensorBoardLogger

# Console logger (no external services needed)
logger = ConsoleLogger()

# TensorBoard logger
logger = TensorBoardLogger(log_dir="./runs")

# W&B logger (default)
logger = WandbLogger()
```

### Custom Engines (v0.2)

Implement `SimEngine` for your own simulator:

```python
from mlboard.engines import SimEngine
import numpy as np

class MyEngine(SimEngine):
    def setup(self): ...
    def step(self, dt, substeps): ...
    def get_metrics(self, frame) -> dict: ...
    def render_frame(self, sim_time) -> np.ndarray: ...
```

## API Reference

### `init_wandb(project, services=None, **kwargs)`

W&B init wrapper. `services` is an optional dict of `{"Name": "URL"}` pairs added to run notes.

### `log_renders(images, step=None, prefix="render", logger=None)`

Log images to W&B or custom logger. Accepts numpy arrays, PIL Images, torch tensors, lists, or dicts.

### `log_3d(data, step=None, key="scene/3d", logger=None)`

Log 3D data to W&B or custom logger. Accepts numpy point clouds, file paths, or trimesh objects.

### `log_newton_3d(model, state, step=None, key="scene/3d", logger=None)`

Export Newton state to GLB and log. Requires `trimesh`.

### `run_sim(engine, logger=None, config_file=None, **kwargs)`

Generic simulation runner — any engine + any logger + optional YAML config.

### `run_newton_example(name, project, ...)`

Run a Newton built-in example headlessly with full logging.

### `run_newton_sim(example_cls, project, ...)`

Run a custom Newton simulation class with full logging.

### `load_config(path) -> dict`

Load a YAML config file.

### `merge_config(config_file=None, **kwargs) -> dict`

Load YAML config and overlay kwargs.

### Logger classes

- `Logger` — abstract base class
- `WandbLogger` — Weights & Biases
- `TensorBoardLogger` — TensorBoard (requires `mlboard[tb]`)
- `ConsoleLogger` — prints to stdout

### Engine classes

- `SimEngine` — abstract base class
- `NewtonEngine(example_cls, render_width, render_height)` — NVIDIA Newton

## Dependencies

- **Core**: `wandb`, `numpy`, `Pillow`
- **`[viz]`**: + `matplotlib`
- **`[sim]`**: + `trimesh`
- **`[config]`**: + `pyyaml`
- **`[tb]`**: + `tensorboard`
- Newton and PyTorch are not dependencies — imported at runtime if available.
