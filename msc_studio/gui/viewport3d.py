"""Interactive 3D OpenGL Viewport with Orbit, Pan, Zoom, Wireframe, Clay, Material, and Before/After modes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtOpenGLWidgets import QOpenGLWidget

try:
    from OpenGL import GL, GLU  # type: ignore

    HAS_OPENGL = True
except Exception:
    HAS_OPENGL = False


class Viewport3DWidget(QOpenGLWidget):
    """Real-time interactive 3D mesh viewport."""

    MODE_CLAY = "clay"
    MODE_WIREFRAME = "wireframe"
    MODE_MATERIAL = "material"

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 380)

        self._vertices: Optional[np.ndarray] = None  # (N, 3) float32
        self._normals: Optional[np.ndarray] = None   # (N, 3) float32
        self._colors: Optional[np.ndarray] = None    # (N, 3) float32
        self._faces: Optional[np.ndarray] = None     # (M, 3) uint32

        self._render_mode: str = self.MODE_CLAY
        self._mesh_label: str = "ยังไม่ได้โหลดโมเดล 3D"

        # Orbit camera parameters
        self._yaw: float = 35.0
        self._pitch: float = 22.0
        self._distance: float = 2.6
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._last_pos: Optional[QPoint] = None

    def set_render_mode(self, mode: str) -> None:
        self._render_mode = mode
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 35.0
        self._pitch = 22.0
        self._distance = 2.6
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.update()

    def load_mesh(self, mesh_path: str | Path, label: str = "") -> None:
        p = Path(mesh_path)
        if not p.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์ 3D: {p}")

        import trimesh  # type: ignore

        loaded = trimesh.load(str(p), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geoms:
                raise RuntimeError("ไม่พบ Mesh ในไฟล์ที่เลือก")
            mesh = trimesh.util.concatenate(geoms)
        else:
            mesh = loaded

        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        if len(verts) == 0 or len(faces) == 0:
            raise RuntimeError("Mesh ว่างเปล่า (0 faces)")

        # Center & normalize into [-0.75, 0.75] for consistent viewport viewing
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        center = (vmin + vmax) * 0.5
        extent = float(np.max(vmax - vmin))
        if extent > 1e-6:
            verts = (verts - center) / extent * 1.5

        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        if normals.shape != verts.shape:
            normals = np.zeros_like(verts)
            normals[:, 2] = 1.0

        colors = None
        if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
            vc = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)
            if vc.ndim == 2 and vc.shape[0] == verts.shape[0] and vc.shape[1] >= 3:
                colors = vc[:, :3] / 255.0

        self._vertices = np.ascontiguousarray(verts)
        self._normals = np.ascontiguousarray(normals)
        self._faces = np.ascontiguousarray(faces)
        self._colors = np.ascontiguousarray(colors) if colors is not None else None
        self._mesh_label = label or f"{p.name} ({len(verts):,} verts, {len(faces):,} tris)"
        self.reset_camera()
        self.update()

    def clear_mesh(self) -> None:
        self._vertices = None
        self._normals = None
        self._faces = None
        self._colors = None
        self._mesh_label = "ยังไม่ได้โหลดโมเดล 3D"
        self.update()

    def initializeGL(self) -> None:
        if not HAS_OPENGL:
            return
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [3.0, 4.0, 5.0, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [0.95, 0.95, 0.95, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.25, 0.28, 0.32, 1.0])
        GL.glClearColor(0.09, 0.11, 0.14, 1.0)

    def resizeGL(self, w: int, h: int) -> None:
        if not HAS_OPENGL:
            return
        GL.glViewport(0, 0, max(1, w), max(1, h))
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GLU.gluPerspective(42.0, float(max(1, w)) / float(max(1, h)), 0.05, 100.0)
        GL.glMatrixMode(GL.GL_MODELVIEW)

    def _draw_grid(self) -> None:
        GL.glDisable(GL.GL_LIGHTING)
        GL.glBegin(GL.GL_LINES)
        for i in range(-5, 6):
            if i == 0:
                GL.glColor3f(0.35, 0.45, 0.6)
            else:
                GL.glColor3f(0.18, 0.21, 0.26)
            GL.glVertex3f(float(i) * 0.3, -0.75, -1.5)
            GL.glVertex3f(float(i) * 0.3, -0.75, 1.5)
            GL.glVertex3f(-1.5, -0.75, float(i) * 0.3)
            GL.glVertex3f(1.5, -0.75, float(i) * 0.3)
        GL.glEnd()
        GL.glEnable(GL.GL_LIGHTING)

    def paintGL(self) -> None:
        if not HAS_OPENGL:
            return
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glLoadIdentity()

        GL.glTranslatef(self._pan_x, self._pan_y, -self._distance)
        GL.glRotatef(self._pitch, 1.0, 0.0, 0.0)
        GL.glRotatef(self._yaw, 0.0, 1.0, 0.0)

        self._draw_grid()

        if self._vertices is None or self._faces is None:
            return

        if self._render_mode == self.MODE_WIREFRAME:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
            GL.glDisable(GL.GL_LIGHTING)
            GL.glColor3f(0.30, 0.82, 0.98)
        elif self._render_mode == self.MODE_MATERIAL and self._colors is not None:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glEnable(GL.GL_LIGHTING)
        else:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glEnable(GL.GL_LIGHTING)
            GL.glColor3f(0.76, 0.78, 0.82)

        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._vertices)

        if self._normals is not None:
            GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
            GL.glNormalPointer(GL.GL_FLOAT, 0, self._normals)

        use_vcol = self._render_mode == self.MODE_MATERIAL and self._colors is not None
        if use_vcol:
            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glColorPointer(3, GL.GL_FLOAT, 0, self._colors)

        GL.glDrawElements(
            GL.GL_TRIANGLES,
            int(self._faces.size),
            GL.GL_UNSIGNED_INT,
            self._faces,
        )

        if use_vcol:
            GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        if self._normals is not None:
            GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(QColor("#cbd5e1"))
        painter.drawText(
            12,
            22,
            f"Viewport [{self._render_mode.upper()}] — {self._mesh_label}",
        )
        painter.setPen(QColor("#64748b"))
        painter.drawText(
            12,
            self.height() - 10,
            "Left-Drag: Orbit | Middle/Right-Drag: Pan | Scroll: Zoom",
        )
        painter.end()

    def mousePressEvent(self, event) -> None:
        self._last_pos = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:
        if self._last_pos is None:
            return
        cur = event.position().toPoint()
        dx = cur.x() - self._last_pos.x()
        dy = cur.y() - self._last_pos.y()
        self._last_pos = cur

        if event.buttons() & Qt.LeftButton:
            self._yaw += dx * 0.5
            self._pitch = max(-89.0, min(89.0, self._pitch + dy * 0.5))
        elif event.buttons() & (Qt.MiddleButton | Qt.RightButton):
            self._pan_x += dx * 0.004 * self._distance
            self._pan_y -= dy * 0.004 * self._distance
        self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        factor = 0.9 if delta > 0 else 1.12
        self._distance = max(0.4, min(20.0, self._distance * factor))
        self.update()
