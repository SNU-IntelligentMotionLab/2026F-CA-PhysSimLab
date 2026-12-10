"""Orbit camera with project / unproject for picking."""
import math

import numpy as np
from OpenGL.GL import (GL_LIGHT0, GL_MODELVIEW, GL_MODELVIEW_MATRIX, GL_POSITION, GL_PROJECTION,
                       GL_PROJECTION_MATRIX, glGetDoublev, glLightfv, glLoadIdentity,
                       glMatrixMode)
from OpenGL.GLU import gluLookAt, gluPerspective


class Camera:
    def __init__(self, cfg):
        self.set(cfg)
        self.W, self.H = 1, 1
        self.MV = self.P = np.eye(4)

    def set(self, cfg):
        self.target = np.array(cfg["target"], float)
        self.yaw, self.pitch, self.dist = cfg["yaw"], cfg["pitch"], cfg["dist"]

    def orbit(self, dx, dy):
        self.yaw -= dx * 0.4
        self.pitch = max(-5, min(89, self.pitch + dy * 0.4))

    def pan(self, dx, dy):
        y = math.radians(self.yaw)
        right = np.array([math.cos(y), 0, -math.sin(y)])
        s = self.dist * 0.0012
        self.target += -dx * s * right + dy * s * np.array([0, 1, 0])

    def zoom(self, wheel):
        self.dist = max(1.0, min(40, self.dist * (0.9 ** wheel)))

    def eye(self):
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        return self.target + self.dist * np.array(
            [math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])

    def apply(self, W, H):
        self.W, self.H = W, H
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(40.0, W / max(H, 1), 0.05, 200.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        eye = self.eye()
        gluLookAt(*eye, *self.target, 0, 1, 0)
        glLightfv(GL_LIGHT0, GL_POSITION, (*(eye - self.target + [0, 3, 0]), 0.0))
        self.MV = np.array(glGetDoublev(GL_MODELVIEW_MATRIX)).reshape(4, 4)
        self.P = np.array(glGetDoublev(GL_PROJECTION_MATRIX)).reshape(4, 4)

    def project(self, x):
        """world -> (window px, y down), depth in [0, 1]."""
        c = np.c_[x, np.ones(len(x))] @ self.MV @ self.P
        ndc = c[:, :3] / c[:, 3:4]
        win = np.c_[(ndc[:, 0] + 1) * 0.5 * self.W, (1 - ndc[:, 1]) * 0.5 * self.H]
        return win, (ndc[:, 2] + 1) * 0.5

    def unproject(self, mx, my, depth):
        ndc = np.array([2 * mx / self.W - 1, 1 - 2 * my / self.H, 2 * depth - 1, 1.0])
        p = ndc @ np.linalg.inv(self.MV @ self.P)
        return p[:3] / p[3]
