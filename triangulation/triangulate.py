"""Stereo triangulation core (portable: numpy + OpenCV + SciPy only, no camera-specific code).

Conventions (OpenCV):  X_B = R @ X_A + T.  All 3D points are returned in camera-A coordinates (mm).
Camera centres: C_A = 0, C_B = -R^T T.  Baseline midpoint M = (C_A + C_B) / 2.

Usage:
    rig = StereoRig.from_yaml("output/stereo_calib.yaml")
    res = rig.triangulate(pA, pB)      # pA, pB: (N,2) raw (distorted) pixel coordinates
    res.points, res.resid_px, res.dz(0.5)
    rig.relative_to_midpoint(res.points)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

RESIDUAL_WARN_PX = 2.0
_UNDIST_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10)


def undistort_points(pts, K, D, R=None, P=None) -> np.ndarray:
    """Iterative undistortion to convergence (OpenCV 4.x: undistortPointsIter; 5.x: undistortPoints+criteria)."""
    src = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if hasattr(cv2, "undistortPointsIter"):
        out = cv2.undistortPointsIter(src, K, D, R, P, _UNDIST_CRIT)
    else:
        out = cv2.undistortPoints(src, K, D, R=R, P=P, criteria=_UNDIST_CRIT)
    return out.reshape(-1, 2)


@dataclass
class TriangulationResult:
    points: np.ndarray        # (N,3) camera-A coordinates, mm
    resid_a: np.ndarray       # (N,2) reprojection residual in image A, px (projected - observed)
    resid_b: np.ndarray       # (N,2) same for image B
    focal_px: float
    baseline_mm: float
    initial_points: np.ndarray = field(repr=False, default=None)  # linear (DLT) estimate before refinement

    @property
    def resid_px(self) -> np.ndarray:
        """(N,2): residual norm in A and in B, px."""
        return np.stack([np.linalg.norm(self.resid_a, axis=1), np.linalg.norm(self.resid_b, axis=1)], 1)

    @property
    def depth(self) -> np.ndarray:
        return self.points[:, 2]

    def dz(self, disparity_err_px: float) -> np.ndarray:
        """Predicted depth uncertainty  dz = Z^2 * dd / (f * B)  for a disparity error dd (px)."""
        return depth_uncertainty(self.depth, disparity_err_px, self.focal_px, self.baseline_mm)


def depth_uncertainty(Z, disparity_err_px: float, focal_px: float, baseline_mm: float):
    return np.asarray(Z, float) ** 2 * disparity_err_px / (focal_px * baseline_mm)


class StereoRig:
    def __init__(self, K1, D1, K2, D2, R, T, image_size=None, rect=None):
        self.K1 = np.asarray(K1, np.float64).reshape(3, 3)
        self.D1 = np.asarray(D1, np.float64).ravel()
        self.K2 = np.asarray(K2, np.float64).reshape(3, 3)
        self.D2 = np.asarray(D2, np.float64).ravel()
        self.R = np.asarray(R, np.float64).reshape(3, 3)
        self.T = np.asarray(T, np.float64).reshape(3)
        self.image_size = tuple(int(v) for v in image_size) if image_size is not None else None
        self.rect = rect or {}  # optional R1,R2,P1,P2,Q
        self.rvec_b = cv2.Rodrigues(self.R)[0]

    # ---------------------------------------------------------------- construction / geometry
    @classmethod
    def from_yaml(cls, path: str) -> "StereoRig":
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise FileNotFoundError(path)
        g = lambda k: fs.getNode(k).mat()
        size_node = fs.getNode("image_size")
        size = None if size_node.empty() else g("image_size").ravel().astype(int)
        rect = {k: g(k) for k in ("R1", "R2", "P1", "P2", "Q") if not fs.getNode(k).empty()}
        rig = cls(g("K1"), g("D1"), g("K2"), g("D2"), g("R"), g("T"), size, rect)
        fs.release()
        return rig

    @property
    def baseline_mm(self) -> float:
        return float(np.linalg.norm(self.T))

    @property
    def focal_px(self) -> float:
        """Focal length used for the disparity->depth error model (rectified f if available)."""
        if "P1" in self.rect:
            return float(self.rect["P1"][0, 0])
        return float((self.K1[0, 0] + self.K1[1, 1]) / 2)

    @property
    def centre_a(self) -> np.ndarray:
        return np.zeros(3)

    @property
    def centre_b(self) -> np.ndarray:
        return -self.R.T @ self.T

    @property
    def midpoint(self) -> np.ndarray:
        return 0.5 * (self.centre_a + self.centre_b)

    def relative_to_midpoint(self, X: np.ndarray) -> np.ndarray:
        """Express camera-A points relative to the baseline midpoint M (axes stay parallel to camera A)."""
        return np.asarray(X, float).reshape(-1, 3) - self.midpoint

    # ---------------------------------------------------------------- projection
    def project_a(self, X):
        return cv2.projectPoints(np.asarray(X, np.float64).reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                 self.K1, self.D1)[0].reshape(-1, 2)

    def project_b(self, X):
        return cv2.projectPoints(np.asarray(X, np.float64).reshape(-1, 1, 3), self.rvec_b, self.T,
                                 self.K2, self.D2)[0].reshape(-1, 2)

    # ---------------------------------------------------------------- triangulation
    def triangulate_linear(self, pA, pB) -> np.ndarray:
        """undistortPoints -> cv2.triangulatePoints in normalised coordinates. Returns (N,3)."""
        nA = undistort_points(pA, self.K1, self.D1)
        nB = undistort_points(pB, self.K2, self.D2)
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([self.R, self.T.reshape(3, 1)])
        Xh = cv2.triangulatePoints(P1, P2, nA.reshape(-1, 2).T, nB.reshape(-1, 2).T)
        return (Xh[:3] / Xh[3]).T

    def triangulate(self, pA, pB, refine: bool = True, warn_px: float = RESIDUAL_WARN_PX) -> TriangulationResult:
        """Triangulate matched raw pixel points (N,2) from A and B.

        Linear DLT on undistorted normalised points, then (refine=True) a joint nonlinear refinement
        (scipy least_squares, 3 unknowns per point) minimising the reprojection error in BOTH images with
        the full distortion model.
        """
        pA = np.asarray(pA, np.float64).reshape(-1, 2)
        pB = np.asarray(pB, np.float64).reshape(-1, 2)
        if len(pA) != len(pB):
            raise ValueError("pA and pB must have the same length")
        X0 = self.triangulate_linear(pA, pB)
        X = X0.copy()
        if refine and len(X):
            n = len(X)

            def fun(x):
                Xc = x.reshape(-1, 3)
                return np.concatenate([(self.project_a(Xc) - pA).ravel(), (self.project_b(Xc) - pB).ravel()])

            # block-sparse Jacobian: each point affects only its own 2 residuals in A and in B
            S = lil_matrix((4 * n, 3 * n), dtype=int)
            for i in range(n):
                S[2 * i:2 * i + 2, 3 * i:3 * i + 3] = 1
                S[2 * n + 2 * i:2 * n + 2 * i + 2, 3 * i:3 * i + 3] = 1
            sol = least_squares(fun, X0.ravel(), jac_sparsity=S, method="trf", x_scale="jac",
                                xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
            X = sol.x.reshape(-1, 3)
        rA = self.project_a(X) - pA
        rB = self.project_b(X) - pB
        res = TriangulationResult(X, rA, rB, self.focal_px, self.baseline_mm, X0)
        bad = np.where(res.resid_px.max(1) > warn_px)[0]
        if len(bad):
            warnings.warn(f"{len(bad)} point(s) with reprojection residual > {warn_px} px "
                          f"(max {res.resid_px.max():.2f} px, indices {bad[:10].tolist()})", RuntimeWarning)
        return res

    # ---------------------------------------------------------------- rectification helpers
    def rectify_points(self, pA, pB):
        """Map raw pixels to rectified pixels (requires R1,R2,P1,P2)."""
        rA = undistort_points(pA, self.K1, self.D1, self.rect["R1"], self.rect["P1"])
        rB = undistort_points(pB, self.K2, self.D2, self.rect["R2"], self.rect["P2"])
        return rA, rB


def kabsch(P: np.ndarray, Q: np.ndarray, scale: bool = False):
    """Find R, t (and s) minimising || s R P_i + t - Q_i ||.  Returns R, t, s, rms."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    Dm = np.diag([1, 1, d])
    R = Vt.T @ Dm @ U.T
    s = (S * np.diag(Dm)).sum() / (Pc ** 2).sum() if scale else 1.0
    t = mq - s * R @ mp
    rms = float(np.sqrt(((s * (R @ P.T).T + t - Q) ** 2).sum(1).mean()))
    return R, t, s, rms


def plane_fit(X: np.ndarray):
    """Least-squares plane. Returns (normal, centroid, signed residuals)."""
    X = np.asarray(X, float)
    c = X.mean(0)
    _, _, Vt = np.linalg.svd(X - c)
    n = Vt[2]
    return n, c, (X - c) @ n
