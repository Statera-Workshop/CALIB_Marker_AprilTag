"""cb_calib.py - Phase 5 sensor-calibration baselines (non-learning, CPU), first-pass check (S-run).

    python p5/cb_calib.py --model zhang      # zhang handeye allan apriltag
zhang     10 simulated cameras (1280 x 720, random focal length, principal point and distortion), 15 rendered and
          noisy checkerboard images each; corners detected in the images. Metric: mean focal length error (%).
          Reference: the usual start value f = image width.
handeye   20 simulated eye-in-hand set-ups, 15 rendered checkerboard views each; the target pose comes from corner
          detection and PnP, the robot pose has 0.3 mm / 0.02 deg noise. Metric: mean translation error (mm).
          Reference: nominal mounting guess (20 mm and 3 deg off, a drawing-level guess).
allan     20 simulated gyroscopes (white noise, bias random walk, 100 Hz, 1 h). Metric: mean relative error of the
          angle random walk. Reference: the plain standard deviation x sqrt(dt).
apriltag  300 rendered images with one tag36h11 marker each (random pose, blur, noise, contrast).
          Metric: detected with the correct id. Reference: guessing among 587 ids. ArUco 4x4 is reported as well.
"""
import numpy as np

from navkit import rot_angle, run_model, so3_exp

NOTES = {
    "zhang": "Zhang 2000 calibration, OpenCV calibrateCamera, 5 distortion coefficients, corners from "
             "findChessboardCornersSB; rendered images, no real camera",
    "handeye": "Tsai & Lenz 1989 hand-eye calibration, OpenCV calibrateHandEye(CALIB_HAND_EYE_TSAI); rendered images "
               "and simulated robot poses",
    "allan": "Overlapping Allan deviation (IEEE Std 952), own numpy implementation; angle random walk from the -1/2 "
             "slope, rate random walk from the +1/2 slope; simulated gyroscopes",
    "apriltag": "AprilTag 3 detector (Wang & Olson 2016; Krogius et al. 2019) through the pupil-apriltags wheel; ArUco "
                "(Garrido-Jurado et al. 2014) through OpenCV; rendered images, no real camera",
}
W, H = 1280, 720


class Camera:
    """Renders a textured plane through a pinhole camera with lens distortion (2 x 2 supersampling)."""
    SS = 2

    def __init__(self, K, dist):
        self.K, self.dist = K, dist
        s = self.SS
        u, v = np.meshgrid((np.arange(W * s) + 0.5) / s - 0.5, (np.arange(H * s) + 0.5) / s - 0.5)
        xd = np.stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1]], 1)
        k1, k2, p1, p2, k3 = dist
        q = xd.copy()
        for _ in range(40):                                                      # fixed-point inverse distortion
            x, y = q.T
            r2 = x * x + y * y
            tg = np.stack([2 * p1 * x * y + p2 * (r2 + 2 * x * x), p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], 1)
            q = (xd - tg) / (1 + r2 * (k1 + r2 * (k2 + r2 * k3)))[:, None]
        self.ray = np.c_[q, np.ones(len(q))]

    def render(self, tex, scale, R, t, rng, blur=0.6, noise=3.0, bg=110):
        """tex: uint8 image; texel (i, j) centre lies at ((j + .5) / scale, (i + .5) / scale) on the plane z = 0."""
        import cv2
        n, o = R[:, 2], t
        den = self.ray @ n
        lam = (o @ n) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        P = (self.ray * lam[:, None] - o) @ R[:, :2]
        P[lam <= 0] = -1e6
        P = np.clip(P * scale - 0.5, -1e4, 1e4)
        m = P.astype(np.float32).reshape(H * self.SS, W * self.SS, 2)
        im = cv2.remap(tex, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        im = cv2.GaussianBlur(im, (0, 0), blur) + rng.normal(0, noise, (H, W)).astype(np.float32)
        return np.clip(im, 0, 255).astype(np.uint8)


NX, NY, SQ = 9, 6, 0.03                                                          # inner corners, square size (m)


def board():
    px = 40
    b = np.indices((NY + 3, NX + 3)).sum(0) % 2 * 215 + 20
    b[[0, -1], :], b[:, [0, -1]] = 235, 235                                      # white margin
    return np.kron(b, np.ones((px, px))).astype(np.uint8), px / SQ


def corners3d():
    g = np.mgrid[0:NX, 0:NY].T.reshape(-1, 2)
    return np.c_[(g + 2) * SQ, np.zeros(NX * NY)]


def look_pose(rng, K, dmin=0.45, dmax=0.8, tilt=40):
    """Board pose in the camera frame with every inner corner inside the image."""
    X = corners3d()
    c = X.mean(0)
    while True:
        ax = rng.normal(0, 1, 2)
        R = so3_exp(np.r_[ax / np.linalg.norm(ax) * np.radians(rng.uniform(5, tilt)), 0]) @ \
            so3_exp(np.array([0, 0, rng.uniform(-0.5, 0.5)]))
        z = rng.uniform(dmin, dmax)
        t = np.array([rng.uniform(-0.35, 0.35) * z * W / K[0, 0], rng.uniform(-0.35, 0.35) * z * H / K[1, 1], z]) - R @ c
        P = X @ R.T + t
        u = P[:, :2] / P[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
        if (u > 45).all() and (u < [W - 45, H - 45]).all():
            return R, t


def detect(im, K=None, dist=None):
    import cv2
    ok, c = cv2.findChessboardCornersSB(im, (NX, NY), flags=cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    c = c.reshape(-1, 2)
    if c[-1] @ [1, 1] < c[0] @ [1, 1] and abs(c[-1, 0] - c[0, 0]) + abs(c[-1, 1] - c[0, 1]) > 0:
        c = c[::-1]                                                              # 180 deg symmetric board
    return c.astype(np.float32)


def rand_cam(rng):
    f = rng.uniform(700, 1500)
    K = np.array([[f, 0, W / 2 + rng.uniform(-25, 25)], [0, f * rng.uniform(0.99, 1.01), H / 2 + rng.uniform(-25, 25)],
                  [0, 0, 1]])
    return K, np.array([rng.uniform(-0.25, 0.05), rng.uniform(-0.05, 0.1), *rng.uniform(-1e-3, 1e-3, 2), 0.0])


def m_zhang(rng, run):
    import cv2
    tex, sc = board()
    X = corners3d().astype(np.float32)
    ef, eref, rms, held, miss, pp = [], [], [], [], 0, []
    for i in range(10):
        K, dist = rand_cam(rng)
        cam = Camera(K, dist)
        pts = []
        for _ in range(20):
            z = K[0, 0] / 1100
            R, t = look_pose(rng, K, 0.4 * z, 0.75 * z)
            c = detect(cam.render(tex, sc, R, t, rng))
            miss += c is None
            if c is not None:
                pts.append(c)
        tr, te = pts[:15], pts[15:]
        e, Ke, de, _, _ = cv2.calibrateCamera([X] * len(tr), tr, (W, H), None, None)
        rms.append(e)
        for c in te:                                                             # held-out views
            _, r, t_ = cv2.solvePnP(X, c, Ke, de)
            held.append(np.sqrt(np.mean(np.sum((cv2.projectPoints(X, r, t_, Ke, de)[0][:, 0] - c) ** 2, 1))))
        ef.append(100 * np.mean([abs(Ke[0, 0] / K[0, 0] - 1), abs(Ke[1, 1] / K[1, 1] - 1)]))
        eref.append(100 * np.mean([abs(W / K[0, 0] - 1), abs(W / K[1, 1] - 1)]))
        pp.append(np.linalg.norm(Ke[:2, 2] - K[:2, 2]))
        run.log(i, focal_error_pct=ef[-1], reprojection_rms_px=float(e))
    v, r = float(np.mean(ef)), float(np.mean(eref))
    ok = v < r and np.mean(held) < 1.0
    return dict(ok=ok, value=v, ref=r, metric="focal length error % (lower is better)",
                reason="below the start value, held-out reprojection error below 1 px" if ok else
                "not below the start value, or held-out reprojection error above 1 px",
                notes=f"opencv {cv2.__version__}, 10 cameras, reprojection RMS {np.mean(rms):.3f} px (held-out views "
                      f"{np.mean(held):.3f} px), principal point error {np.mean(pp):.2f} px, {miss} of 200 boards missed")


def m_handeye(rng, run):
    import cv2
    tex, sc = board()
    X = corners3d().astype(np.float32)
    et, er, rt, miss = [], [], [], 0
    other = {"PARK": [], "DANIILIDIS": []}
    for i in range(20):
        if i % 5 == 0:
            K, dist = rand_cam(rng)
            cam = Camera(K, dist)
        Rx, tx = so3_exp(rng.normal(0, 0.8, 3)), rng.uniform(-0.1, 0.1, 3)        # camera in the gripper frame
        Rw, tw = so3_exp(rng.normal(0, 0.5, 3)), rng.uniform(-0.5, 0.5, 3)        # board in the robot base frame
        Rg, tg, Rc, tc = [], [], [], []
        for _ in range(15):
            z = K[0, 0] / 1100
            R, t = look_pose(rng, K, 0.4 * z, 0.75 * z, 45)
            c = detect(cam.render(tex, sc, R, t, rng))
            if c is None:
                miss += 1
                continue
            _, rv, tv = cv2.solvePnP(X, c, K, dist)
            Rb = Rw @ R.T                                                         # camera in base = board * inv(view)
            tb = tw - Rb @ t
            Rgb = Rb @ Rx.T
            tgb = tb - Rgb @ tx
            Rg.append(Rgb @ so3_exp(rng.normal(0, np.radians(0.02), 3)))
            tg.append(tgb + rng.normal(0, 3e-4, 3))
            Rc.append(cv2.Rodrigues(rv)[0])
            tc.append(tv.ravel())
        Re, te = cv2.calibrateHandEye(Rg, tg, Rc, tc, method=cv2.CALIB_HAND_EYE_TSAI)
        et.append(1000 * np.linalg.norm(te.ravel() - tx))
        er.append(np.degrees(rot_angle(Re.T @ Rx)))
        rt.append(20.0)
        for k in other:
            other[k].append(1000 * np.linalg.norm(cv2.calibrateHandEye(
                Rg, tg, Rc, tc, method=getattr(cv2, "CALIB_HAND_EYE_" + k))[1].ravel() - tx))
        run.log(i, translation_error_mm=et[-1], rotation_error_deg=er[-1])
    v, r = float(np.mean(et)), 20.0
    ok = v < r and np.mean(er) < 3
    return dict(ok=ok, value=v, ref=r, metric="hand-eye translation error mm (lower is better)",
                reason="below the nominal mounting guess in translation and rotation" if ok else
                "not below the nominal mounting guess",
                notes=f"opencv {cv2.__version__}, 20 set-ups, rotation error {np.mean(er):.3f} deg, worst {max(et):.2f} "
                      f"mm, {miss} of 300 boards missed; same data with Park {np.mean(other['PARK']):.2f} mm, Daniilidis "
                      f"{np.mean(other['DANIILIDIS']):.2f} mm")


def oadev(rate, dt, ms):
    th = np.r_[0, np.cumsum(rate) * dt]
    out = []
    for m in ms:
        d = th[2 * m:] - 2 * th[m:-m] + th[:-2 * m]
        out.append(np.sqrt(np.mean(d ** 2) / 2) / (m * dt))
    return np.array(out)


def m_allan(rng, run):
    dt, n = 0.01, 360000
    ms = np.unique(np.round(np.logspace(0, np.log10(n // 9), 60)).astype(int))
    tau = ms * dt
    eN, eR, eK = [], [], []
    chk = None
    for i in range(20):
        N, K = 10 ** rng.uniform(-4.2, -3.2), 10 ** rng.uniform(-5.2, -4.4)        # rad/s/sqrt(Hz), rad/s^2/sqrt(Hz)
        x = rng.normal(0, N / np.sqrt(dt), n) + np.cumsum(rng.normal(0, K * np.sqrt(dt), n)) + rng.normal(0, 0.01)
        ad = oadev(x, dt, ms)
        # least squares in sigma^2 = N^2 / tau + K^2 tau / 3, relative weights
        A = np.c_[1 / tau, tau / 3] / ad[:, None] ** 2
        s, *_ = np.linalg.lstsq(A, np.ones(len(tau)), rcond=None)
        Ne, Ke = np.sqrt(np.maximum(s, 0))
        eN.append(abs(Ne / N - 1))
        eK.append(abs(Ke / K - 1))
        eR.append(abs(x.std() * np.sqrt(dt) / N - 1))
        if i == 0:
            try:
                import allantools
                t2, a2, *_ = allantools.oadev(x, rate=1 / dt, data_type="freq", taus=tau)
                chk = float(np.max(np.abs(np.interp(t2, tau, ad) / a2 - 1)))
            except ImportError:
                pass
        run.log(i, arw_rel_error=eN[-1], rrw_rel_error=eK[-1])
    v, r = float(np.mean(eN)), float(np.mean(eR))
    return dict(ok=v < r, value=v, ref=r, metric="angle random walk relative error (lower is better)",
                reason="below the plain standard deviation estimate" if v < r else
                "not below the plain standard deviation estimate",
                notes=f"20 gyroscopes, rate random walk relative error {np.mean(eK):.3f}, largest difference to "
                      f"allantools {'not checked' if chk is None else format(chk, '.1e')}")


def m_apriltag(rng, run):
    import cv2
    from pupil_apriltags import Detector
    Detector.__del__ = lambda self: None                          # the wheel's destructor crashes on recent Python
    det = Detector(families="tag36h11", nthreads=1, quad_decimate=1.0)
    d36 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    d44 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    ar = cv2.aruco.ArucoDetector(d44, cv2.aruco.DetectorParameters())
    K = np.array([[1000.0, 0, W / 2 - 0.5], [0, 1000.0, H / 2 - 0.5], [0, 0, 1]])
    cam = Camera(K, np.zeros(5))
    size = 0.16                                                                   # black square edge (m)
    N, hit, hit4, wrong, cerr, small = 300, 0, 0, 0, [], [0, 0]
    for i in range(N):
        ax = rng.normal(0, 1, 2)
        R = so3_exp(np.r_[ax / np.linalg.norm(ax) * np.radians(rng.uniform(0, 65)), 0]) @ \
            so3_exp(np.array([0, 0, rng.uniform(-np.pi, np.pi)]))
        z = rng.uniform(0.5, 6.0)
        ctr = np.array([rng.uniform(-0.4, 0.4) * z, rng.uniform(-0.2, 0.2) * z, z])
        blur, noise, con = rng.uniform(0.4, 1.8), rng.uniform(1, 10), rng.uniform(0.4, 1.0)
        for fam, dic, cells, ids in (("36", d36, 8, 587), ("44", d44, 6, 50)):
            k = int(rng.integers(ids))
            px = cells * 24
            tex = np.full((px + 48, px + 48), 255, np.uint8)
            tex[24:-24, 24:-24] = cv2.aruco.generateImageMarker(dic, k, px)
            tex = (127 + (tex.astype(float) - 127) * con).astype(np.uint8)
            sc = px / size
            off = np.array([size / 2 + 24 / sc] * 2 + [0.0])
            im = cam.render(tex, sc, R, ctr - R @ off, rng, blur, noise)
            if fam == "36":
                D = det.detect(im)
                good = [x for x in D if x.tag_id == k]
                wrong += len(D) - len(good)
                hit += bool(good)
                side = size * 1000 / z
                small[0] += side < 40
                small[1] += side < 40 and bool(good)
                if good:
                    P = (np.array([[24, 24], [24 + px, 24], [24 + px, 24 + px], [24, 24 + px]]) / sc) @ R[:, :2].T \
                        + ctr - R @ off
                    u = P[:, :2] / P[:, 2:] * 1000 + K[:2, 2]
                    c = np.array(good[0].corners) - 0.5                         # pixel centres at integers
                    cerr.append(np.mean([np.linalg.norm(u - q, axis=1).min() for q in c]))
            else:
                ids_ = ar.detectMarkers(im)[1]
                hit4 += ids_ is not None and k in ids_.ravel()
        run.log(i, detection_rate=hit / (i + 1))
    v, r = hit / N, 1 / 587
    ok = v > r and wrong <= 0.01 * N
    return dict(ok=ok, value=v, ref=r, metric="detection rate with the correct id",
                reason="above guessing, wrong ids at most 1 %" if ok else "not above guessing, or more than 1 % wrong ids",
                notes=f"{N} images, {wrong} wrong ids, mean corner error {np.mean(cerr):.2f} px, tags smaller than 40 px "
                      f"{small[1]}/{small[0]} detected; ArUco 4x4 in the same poses {hit4 / N:.3f}")


if __name__ == "__main__":
    run_model({"zhang": m_zhang, "handeye": m_handeye, "allan": m_allan, "apriltag": m_apriltag}, NOTES, "cbc", "CAL_C")
