"""Simulation engine abstractions for mlboard."""

from abc import ABC, abstractmethod
import numpy as np


class SimEngine(ABC):
    """Abstract simulation engine interface."""

    @abstractmethod
    def setup(self):
        """Initialize the simulation (build model, create solver, viewer, etc.)."""

    @abstractmethod
    def step(self, dt, substeps):
        """Advance the simulation by one frame.

        Args:
            dt: Frame time step.
            substeps: Number of physics substeps per frame.
        """

    @abstractmethod
    def get_metrics(self, frame) -> dict:
        """Extract scalar metrics for logging.

        Args:
            frame: Current frame number.

        Returns:
            dict of metric name → value.
        """

    @abstractmethod
    def render_frame(self, sim_time) -> np.ndarray:
        """Render current state and return as numpy image (H, W, C).

        Args:
            sim_time: Current simulation time in seconds.
        """

    def export_3d(self, path):
        """Export current state to a 3D file (e.g. GLB). Default: None (no export).

        Args:
            path: Output file path.

        Returns:
            The path if export succeeded, else None.
        """
        return None

    def close(self):
        """Clean up resources. Default: no-op."""


class NewtonEngine(SimEngine):
    """Engine wrapping NVIDIA Newton physics simulation.

    Works with Newton Example classes that take ``(viewer, args)`` in __init__
    and expose ``.model``, ``.state_0``, ``.step()``, ``.render()``.

    Args:
        example_cls: A Newton Example class.
        render_width: GL render width in pixels.
        render_height: GL render height in pixels.
    """

    def __init__(self, example_cls, render_width=1024, render_height=768):
        self.example_cls = example_cls
        self.render_width = render_width
        self.render_height = render_height

        self.example = None
        self.viewer = None
        self._scene_export = None

    def setup(self):
        import newton.viewer

        self.viewer = newton.viewer.ViewerGL(
            width=self.render_width, height=self.render_height, headless=True
        )

        self.example = self.example_cls(self.viewer)

        # Try loading scene_export for GLB support
        try:
            from . import scene_export as se
            self._scene_export = se
        except ImportError:
            self._scene_export = None

    def step(self, dt, substeps):
        # The Example.step() advances one frame using its own dt/substeps
        self.example.step()

    def get_metrics(self, frame) -> dict:
        model = self.example.model
        state = self.example.state_0

        body_q_np = state.body_q.numpy()
        joint_q_np = (
            model.joint_q.numpy() if model.joint_q is not None else None
        )

        data = {}
        for b in range(min(body_q_np.shape[0], 8)):
            data[f"sim/body{b}_x"] = float(body_q_np[b][0])
            data[f"sim/body{b}_z"] = float(body_q_np[b][2])

        if joint_q_np is not None:
            for j in range(min(len(joint_q_np), 8)):
                data[f"sim/joint{j}_angle"] = float(joint_q_np[j])

        return data

    def render_frame(self, sim_time) -> np.ndarray:
        self.example.render()
        frame_gpu = self.viewer.get_frame()
        return frame_gpu.numpy()

    def export_3d(self, path):
        if self._scene_export is None:
            return None
        try:
            self._scene_export.newton_state_to_glb(
                self.example.model, self.example.state_0, path
            )
            return path
        except Exception as e:
            print(f"  Warning: 3D scene export failed: {e}")
            return None

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
