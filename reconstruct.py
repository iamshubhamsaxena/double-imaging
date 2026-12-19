"""
Double-imaging (ghost) reconstruction for single-mirror Schlieren images.

One script for both synthetic and experimental data. The solver is the same in
both modes: TV-regularised least squares, solved by ADMM with a CG x-update,
evaluated for each candidate displacement Delta; the Delta with the lowest
cost is selected.

Forward model (paper, Eq. 11):
    y = M2 * ( M1 x + beta * M1 * S_Delta K W M1 x )
    M1 : support mask, M2 = M1 * S_Delta(M1)
    S_Delta : shift right by Delta pixels (zero filled, not circular)
    K : pillbox blur of radius r      (r = 0 -> no blur)
    W : bilinear magnification m      (m = 1 -> no magnification)

Examples
--------
    python reconstruct.py
asks: synthetic or experimental, and which image. All other settings are
fixed for each case in SYNTHETIC / EXPERIMENTAL below.

Without questions:
    python reconstruct.py experimental --image experimental/data/DSC04416.JPG --shifts 17:27

Leave out --shifts to see the correlation plot and type the range by hand.
Results are shown, not saved. Add --save to save them in results/.
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_erosion, binary_fill_holes
from scipy.signal import convolve2d

# =====================================================
# SETTINGS FOR EACH CASE  <-- change values here
# =====================================================
SYNTHETIC = dict(
    true_shift=20,            # Delta used to make the data (px)
    beta_true=0.8,            # beta used to make the data
    beta_model=0.8,           # beta used in the reconstruction
    blur_true=2,              # pillbox radius r (px) used to make the data (0 = no blur)
    blur_model=2,             # pillbox radius used in the reconstruction
    mag_true=1.02,            # magnification used to make the data (1.02 = 2%, 1 = none)
    mag_model=1.02,           # magnification used in the reconstruction
    mask="threshold",         # M1 = pixels above 5% of the normalised image
)
# TV weight for each synthetic image (values from the original synthetic code)
SYNTHETIC_LAMBDA = {"cat": 0.003048, "cameraman": 0.003048, "house": 0.000898,
                    "4.2.03": 0.0006898,   # "M" photo
                    "4.2.07": 0.0010898,   # "P" photo
                    "boat.512": 0.0010898, "airplane": 0.0009898, "swan": 0.0010898}

# Where the images are. The script first looks in synthetic/data and
# experimental/data next to itself, then in these folders.
DATA_FOLDERS = {
    "synthetic": "~/Downloads/double-imaging-reconstruction-main/synthetic/data",
    "experimental": "~/Downloads/double-imaging-reconstruction-main/experimental/data",
}

EXPERIMENTAL = dict(
    beta=1.0,
    lam=0.055,
    roi=[237, 615, 480, 870],  # row0 row1 col0 col1
    mask="aperture",           # threshold, fill holes, erode 2 px
)


# =====================================================
# SOLVER SETTINGS (same for synthetic and experimental)
# =====================================================
RHO0 = 5.0                 # initial ADMM penalty
ADMM_EPS_ABS = 1e-4        # Boyd stopping tolerances
ADMM_EPS_REL = 1e-3
MAX_ADMM_ITER = 2000
MAX_CG_ITER = 500
CG_TOL = 1e-5
RHO_MU, RHO_TAU = 10.0, 2.0
RHO_MIN, RHO_MAX = 1e-4, 1e4


# =====================================================
# SHIFTS, MASKS, BLUR, MAGNIFICATION
# =====================================================

def shift_right(img, delta):
    M, N = img.shape
    out = np.zeros_like(img)
    if delta <= 0:
        return img.copy() if delta == 0 else shift_left(img, -delta)
    if delta >= N:
        return out
    out[:, delta:] = img[:, :N - delta]
    return out


def shift_left(img, delta):
    M, N = img.shape
    out = np.zeros_like(img)
    if delta <= 0:
        return img.copy() if delta == 0 else shift_right(img, -delta)
    if delta >= N:
        return out
    out[:, :N - delta] = img[:, delta:]
    return out


def normalise(img):
    img = img - img.min()
    return img / (img.max() + 1e-12)


def mask_threshold(img, thresh=0.05):
    """Synthetic mask: pixels above 5% of the normalised intensity."""
    return (normalise(img) > thresh).astype(float)


def mask_aperture(img, thresh=0.05):
    """Experimental mask: threshold, fill holes, erode 2 px to remove the jagged rim."""
    m = normalise(img) > thresh
    m = binary_fill_holes(m)
    m = binary_erosion(m, iterations=2)
    return m.astype(float)


def overlap_mask(M1, delta):
    return M1 * shift_right(M1, delta)


def pillbox_kernel(radius):
    if radius <= 0:
        return np.array([[1.0]])
    r = int(np.ceil(radius))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    k = (xx ** 2 + yy ** 2 <= radius ** 2).astype(np.float64)
    return k / k.sum()


def blur(img, radius):
    if radius <= 0:
        return img
    return convolve2d(img, pillbox_kernel(radius), mode="same", boundary="fill", fillvalue=0)


def magnification_matrix(M, N, scale):
    """Bilinear magnification about the image centre, as a sparse (MN x MN) matrix.
    Same weights as the loop version used for the paper, built without Python loops."""
    cy, cx = (M - 1) / 2, (N - 1) / 2
    io_, jo_ = np.meshgrid(np.arange(M), np.arange(N), indexing="ij")
    y_in = cy + (io_ - cy) / scale
    x_in = cx + (jo_ - cx) / scale
    i0 = np.floor(y_in).astype(int)
    j0 = np.floor(x_in).astype(int)
    dy, dx = y_in - i0, x_in - j0
    out_idx = (io_ * N + jo_).ravel()
    rows, cols, vals = [], [], []
    for di in (0, 1):
        for dj in (0, 1):
            ii, jj = (i0 + di).ravel(), (j0 + dj).ravel()
            w = ((1 - dy) if di == 0 else dy) * ((1 - dx) if dj == 0 else dx)
            ok = (ii >= 0) & (ii < M) & (jj >= 0) & (jj < N)
            rows.append(out_idx[ok]); cols.append((ii * N + jj)[ok]); vals.append(w.ravel()[ok])
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(M * N, M * N))


# =====================================================
# FORWARD MODEL A AND ITS ADJOINT
# =====================================================

class Model:
    """Holds beta, blur radius and magnification of the forward model."""

    def __init__(self, shape, beta, blur_radius=0, mag=1.0):
        self.beta = beta
        self.r = blur_radius
        self.mag = mag
        self.W = magnification_matrix(*shape, mag) if mag != 1.0 else None

    def _W(self, img):
        return img if self.W is None else (self.W @ img.ravel()).reshape(img.shape)

    def _WT(self, img):
        return img if self.W is None else (self.W.T @ img.ravel()).reshape(img.shape)

    def A(self, x, delta, M1):
        xm = M1 * x
        ghost = shift_right(blur(self._W(xm), self.r), delta)
        return xm + self.beta * M1 * ghost

    def AT(self, r, delta, M1):
        r1 = M1 * r
        r2 = M1 * self._WT(blur(shift_left(M1 * r, delta), self.r))
        return r1 + self.beta * r2


# =====================================================
# TV OPERATORS (forward differences, no wrap-around)
# =====================================================

def D(x):
    gx = np.zeros_like(x); gy = np.zeros_like(x)
    gx[:, :-1] = x[:, 1:] - x[:, :-1]
    gy[:-1, :] = x[1:, :] - x[:-1, :]
    return gx, gy


def DT(p, q):
    div = np.zeros_like(p)
    div[:, 0] += p[:, 0]
    div[:, 1:-1] += p[:, 1:-1] - p[:, :-2]
    div[:, -1] += -p[:, -2]
    div[0, :] += q[0, :]
    div[1:-1, :] += q[1:-1, :] - q[:-2, :]
    div[-1, :] += -q[-2, :]
    return -div


def tv_norm(x):
    gx, gy = D(x)
    return np.sum(np.abs(gx) + np.abs(gy))


# =====================================================
# CG AND ADMM
# =====================================================

def cg_solve(A_fun, b, x0, max_iter, tol):
    x = x0.copy()
    r = b - A_fun(x)
    p = r.copy()
    rsold = np.sum(r * r)
    if rsold == 0:
        return x, 0, "converged"
    reason, it_used = "max_iter", 0
    bnorm = np.linalg.norm(b)
    for j in range(max_iter):
        it_used = j + 1
        Ap = A_fun(p)
        denom = np.sum(p * Ap)
        if denom == 0:
            reason = "breakdown"; break
        alpha = rsold / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = np.sum(r * r)
        if np.sqrt(rsnew) < tol * bnorm:
            reason = "converged"; break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x, it_used, reason


def admm_solve(y, model, delta, lam, M1, M2):
    """min_x 1/2 ||M2 (y - A x)||^2 + lam ||D x||_1  (anisotropic TV)."""
    x = np.zeros_like(y)
    z1 = np.zeros_like(x); z2 = np.zeros_like(x)
    u1 = np.zeros_like(x); u2 = np.zeros_like(x)
    rho = RHO0
    reason, it_used = "max_iter", 0
    total_cg, cg_not_conv = 0, 0

    def ATA(v):
        return model.AT(M2 * model.A(v, delta, M1), delta, M1)

    def linop(v):
        return ATA(v) + rho * DT(*D(v))

    Aty = model.AT(M2 * y, delta, M1)

    for it in range(MAX_ADMM_ITER):
        it_used = it + 1
        z1_prev, z2_prev = z1.copy(), z2.copy()

        # x-update: (A^T A + rho D^T D) x = A^T y + rho D^T (z - u)
        rhs = Aty + rho * DT(z1 - u1, z2 - u2)
        x, cg_its, cg_reason = cg_solve(linop, rhs, x, MAX_CG_ITER, CG_TOL)
        x = M1 * x
        total_cg += cg_its
        cg_not_conv += int(cg_reason != "converged")

        # z-update: soft threshold
        gx, gy = D(x)
        v1, v2 = gx + u1, gy + u2
        t = lam / rho
        z1 = np.sign(v1) * np.maximum(np.abs(v1) - t, 0.0)
        z2 = np.sign(v2) * np.maximum(np.abs(v2) - t, 0.0)

        # u-update (scaled dual)
        u1 = u1 + gx - z1
        u2 = u2 + gy - z2

        # residuals and tolerances (Boyd et al.)
        r_norm = np.sqrt(np.sum((gx - z1) ** 2) + np.sum((gy - z2) ** 2))
        s_norm = np.linalg.norm(rho * DT(z1 - z1_prev, z2 - z2_prev))
        n = 2 * x.size
        eps_pri = np.sqrt(n) * ADMM_EPS_ABS + ADMM_EPS_REL * max(
            np.sqrt(np.sum(gx ** 2) + np.sum(gy ** 2)), np.sqrt(np.sum(z1 ** 2) + np.sum(z2 ** 2)))
        eps_dual = np.sqrt(x.size) * ADMM_EPS_ABS + ADMM_EPS_REL * np.linalg.norm(rho * DT(u1, u2))

        # residual balancing of rho
        rho_old = rho
        if r_norm > RHO_MU * s_norm:
            rho = min(RHO_MAX, rho * RHO_TAU)
        elif s_norm > RHO_MU * r_norm:
            rho = max(RHO_MIN, rho / RHO_TAU)
        if rho != rho_old:
            u1 *= rho_old / rho
            u2 *= rho_old / rho

        if r_norm <= eps_pri and s_norm <= eps_dual:
            reason = "converged"; break

    info = dict(admm_iters=it_used, admm_stop=reason, total_cg_iters=total_cg,
                cg_not_converged=cg_not_conv, rho_final=float(rho))
    return x, info


def cost(x, y, model, delta, lam, M1, M2):
    """Cost used to compare candidate displacements (paper, Eq. 15)."""
    M, N = y.shape
    resid = M2 * (y - model.A(x, delta, M1))
    data = 0.5 * np.sum(resid ** 2) / (np.sum(M2) + 1e-12)
    return data + lam * tv_norm(M1 * x) / (2 * N * M)


# =====================================================
# GRADIENT CORRELATION PRE-SCREEN
# =====================================================

def grad_mag(img):
    gx = np.zeros_like(img); gy = np.zeros_like(img)
    gx[:, 1:] = img[:, 1:] - img[:, :-1]
    gy[1:, :] = img[1:, :] - img[:-1, :]
    return np.sqrt(gx ** 2 + gy ** 2 + 1e-12)


def corr_score(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def correlation_curve(y, s_min, s_max):
    g = grad_mag(y)
    shifts = np.arange(s_min, s_max + 1)
    vals = np.array([corr_score(g[:, :-s], g[:, s:]) if 0 < s < g.shape[1] else np.nan
                     for s in shifts])
    return shifts, vals


# =====================================================
# DATA
# =====================================================

def load_synthetic(args):
    from skimage import color, io, transform
    x = io.imread(args.image)
    if x.ndim == 3:
        x = color.rgb2gray(x[:, :, :3])
    x = x.astype(np.float64)
    h, w = x.shape
    s = min(h, w)
    x = x[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]          # central square crop
    x = transform.resize(x, (args.size, args.size), preserve_range=True, anti_aliasing=True)
    x = normalise(x)

    M1 = np.ones_like(x) if args.mask == "none" else mask_threshold(x)
    true_model = Model(x.shape, args.true_beta, args.true_blur, args.true_mag)
    y = true_model.A(x, args.true_shift, M1)                                      # simulated measurement

    # correlation is computed on x + beta * shift(blur(x)), as in the paper's code
    y_corr = x + args.true_beta * shift_right(blur(x, args.true_blur), args.true_shift)
    return x, y, M1, y_corr


def load_experimental(args):
    import matplotlib.pyplot as plt
    y = plt.imread(args.image)
    if y.ndim == 3:
        y = y[:, :, 0]                       # first (red) channel
    y = normalise(y.astype(np.float64))
    if args.roi is not None:
        r0, r1, c0, c1 = args.roi
        y = y[r0:r1, c0:c1]
    M1 = np.ones_like(y) if args.mask == "none" else mask_aperture(y)
    return None, y, M1, y


# =====================================================
# MAIN
# =====================================================

def ask(question, default):
    ans = input(f"{question} [{default}]: ").strip()
    return ans if ans else str(default)


def interactive_argv():
    """Ask only for the data type and the image when run with no arguments."""
    here = Path(__file__).resolve().parent
    choice = ask("Run (1) synthetic or (2) experimental data?", 1)
    mode = "experimental" if choice.strip() in ("2", "e", "experimental") else "synthetic"

    data_dir = here / mode / "data"
    if not data_dir.is_dir():
        data_dir = Path(DATA_FOLDERS[mode]).expanduser()
    if not data_dir.is_dir():
        data_dir = Path(input(f"Folder with the {mode} images: ").strip()).expanduser()
    print(f"Images in {data_dir}:")
    images = sorted(p for p in data_dir.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    for i, p in enumerate(images, 1):
        print(f"  {i:2d}. {p.name}")
    image = images[int(ask("Image number", 1)) - 1]
    return [mode, "--image", str(image)]


def parse_args():
    import sys
    given = sys.argv[1:]
    argv = None if ({"synthetic", "experimental"} & set(given)) or {"-h", "--help"} & set(given) \
        else interactive_argv() + given
    p = argparse.ArgumentParser(description="Double-imaging Schlieren reconstruction (TV-ADMM).")
    p.add_argument("mode", choices=["synthetic", "experimental"])
    p.add_argument("--image", required=True, help="input image path")
    p.add_argument("--shifts", default=None, help="candidate range min:max (px). Omit to choose from the correlation plot")
    p.add_argument("--save", action="store_true", help="also save the results (npy, csv, json, png)")
    p.add_argument("--out", default="results", help="output folder used with --save")
    p.add_argument("--no-show", action="store_true", help="do not open plot windows (for batch runs)")
    # optional overrides of the fixed settings above (used by the figure scripts)
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--beta", type=float, default=None, help="beta used in the reconstruction")
    p.add_argument("--blur", type=float, default=None, help="model blur radius (px)")
    p.add_argument("--mag", type=float, default=None, help="model magnification")
    p.add_argument("--true-shift", type=int, default=None)
    p.add_argument("--true-beta", type=float, default=None)
    p.add_argument("--true-blur", type=float, default=None)
    p.add_argument("--true-mag", type=float, default=None)
    p.add_argument("--size", type=int, default=512, help="synthetic image size")
    p.add_argument("--roi", type=int, nargs=4, metavar=("R0", "R1", "C0", "C1"), default=None)
    p.add_argument("--no-mask", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)

    if a.mode == "synthetic":
        S = SYNTHETIC
        if a.lam is None:
            stem = Path(a.image).stem
            if stem not in SYNTHETIC_LAMBDA:
                raise SystemExit(f"No lambda set for '{stem}'. Add it to SYNTHETIC_LAMBDA at the top of the script.")
            a.lam = SYNTHETIC_LAMBDA[stem]
        a.beta = S["beta_model"] if a.beta is None else a.beta
        a.true_beta = S["beta_true"] if a.true_beta is None else a.true_beta
        a.true_shift = S["true_shift"] if a.true_shift is None else a.true_shift
        a.true_blur = S["blur_true"] if a.true_blur is None else a.true_blur
        a.true_mag = S["mag_true"] if a.true_mag is None else a.true_mag
        a.blur = S["blur_model"] if a.blur is None else a.blur
        a.mag = S["mag_model"] if a.mag is None else a.mag
    else:
        E = EXPERIMENTAL
        a.lam = E["lam"] if a.lam is None else a.lam
        a.beta = E["beta"] if a.beta is None else a.beta
        a.roi = E["roi"] if a.roi is None else a.roi
        a.blur = 0 if a.blur is None else a.blur
        a.mag = 1.0 if a.mag is None else a.mag
    a.mask = "none" if a.no_mask else "auto"
    if a.mode == "synthetic":
        print(f"Data:  shift = {a.true_shift} px, beta = {a.true_beta}, blur = {a.true_blur} px, magnification = {a.true_mag}")
    print(f"Model: lambda = {a.lam}, beta = {a.beta}, blur = {a.blur} px, magnification = {a.mag}"
          + ("" if a.mode == "synthetic" else f", ROI = {a.roi}"))
    return a


def main():
    args = parse_args()
    t0 = time.time()

    x_true, y, M1, y_corr = (load_synthetic if args.mode == "synthetic" else load_experimental)(args)
    M, N = y.shape
    print(f"Image {Path(args.image).name}: {M} x {N} px, mode = {args.mode}")

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # same plots as the original scripts, before the shift range is chosen
    plt.figure()
    plt.imshow(x_true if x_true is not None else y, cmap="gray")
    plt.title("Normalized input image" if x_true is not None else "Normalized experimental image")
    plt.colorbar()
    if args.mode == "experimental":
        plt.figure()
        plt.imshow(M1, cmap="gray"); plt.title("M1: circular aperture mask"); plt.colorbar()

    # gradient-correlation pre-screen (original settings: synthetic from 1 px, experimental from 5 px;
    # smallest searchable shift: synthetic 1 px, experimental 8 px)
    corr_min, min_shift = (1, 1) if args.mode == "synthetic" else (5, 8)
    max_shift = N // 2
    c_shifts, c_vals = correlation_curve(y_corr, corr_min, max_shift)
    peak = int(c_shifts[np.nanargmax(c_vals)])
    print(f"Correlation peak shift is: {peak} px")

    plt.figure()
    plt.plot(c_shifts, c_vals, marker="o")
    if x_true is not None:
        plt.axvline(args.true_shift, ls="--", lw=2, color="g", label=f"True shift Δ_true = {args.true_shift}")
    plt.axvline(peak, ls="--", lw=2, color="r", label=f"Correlation peak Δ_peak = {peak}")
    plt.xlabel("Shift (pixels)"); plt.ylabel("Correlation score (on |∇y|)")
    plt.title("Shift correlation")
    plt.grid(True); plt.legend()
    plt.show()          # close the plot windows to continue

    if args.shifts is None:
        lo, hi = [int(v) for v in input("Enter shift range to search as min,max (e.g. 3,12): ")
                  .replace(":", ",").split(",")]
    else:
        lo, hi = [int(v) for v in args.shifts.replace(",", ":").split(":")]
    lo, hi = max(min_shift, lo), min(max_shift, hi)
    if lo > hi:
        raise ValueError("min must be <= max")
    shifts = list(range(lo, hi + 1))
    print(f"Final shift list used for optimisation: {shifts}")

    model = Model(y.shape, args.beta, args.blur, args.mag)

    rows, best = [], None
    for delta in shifts:
        t1 = time.time()
        M2 = overlap_mask(M1, delta)
        x, info = admm_solve(y, model, delta, args.lam, M1, M2)
        F = cost(x, y, model, delta, args.lam, M1, M2)
        dt = time.time() - t1
        rows.append(dict(delta=delta, cost=F, time_s=dt, **info))
        print(f"  Delta = {delta:3d}: cost = {F:.6e}, ADMM {info['admm_stop']} after "
              f"{info['admm_iters']} it, CG total {info['total_cg_iters']}, {dt:.1f} s")
        if best is None or F < best[1]:
            best = (delta, F, x)

    delta_hat, F_hat, x_est = best
    print(f"Selected Delta = {delta_hat} px (cost {F_hat:.6e})")

    # metrics (synthetic)
    if x_true is not None:
        from skimage.metrics import structural_similarity
        mse = np.mean((x_est - x_true) ** 2)
        psnr = float(10 * np.log10(1.0 / (mse + 1e-12)))
        ssim_val = float(structural_similarity(x_true, x_est, data_range=1.0))
        print(f"PSNR = {psnr:.2f} dB, SSIM = {ssim_val:.4f}")

    out = None
    if args.save:
        tag = f"{Path(args.image).stem}_{args.mode}_{datetime.now():%Y%m%d_%H%M%S}"
        out_root = Path(args.out)
        if not out_root.is_absolute():
            out_root = Path(__file__).resolve().parent / out_root     # results next to the script
        out = out_root / tag
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "measurement.npy", y)
        np.save(out / "reconstruction.npy", x_est)
        np.save(out / "M1.npy", M1)
        np.save(out / "M2.npy", overlap_mask(M1, delta_hat))
        with open(out / "costs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

        summary = dict(vars(args), selected_delta=delta_hat, selected_cost=F_hat,
                       correlation_peak=peak, total_time_s=time.time() - t0,
                       solver=dict(rho0=RHO0, eps_abs=ADMM_EPS_ABS, eps_rel=ADMM_EPS_REL,
                                   max_admm_iter=MAX_ADMM_ITER, max_cg_iter=MAX_CG_ITER, cg_tol=CG_TOL))
        if x_true is not None:
            np.save(out / "ground_truth.npy", x_true)
            summary["psnr_db"], summary["ssim"] = psnr, ssim_val
        with open(out / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    # result figure, shown at the end as in the original scripts
    M2b = overlap_mask(M1, delta_hat)
    if args.mode == "experimental":
        show = lambda img: np.where(M2b > 0, img, np.nan)       # white outside M2
    else:
        # display only: hide the first Delta columns, where the measurement has no ghost
        # (this strip looks dark). Metrics above use the full image.
        show = lambda img: img[:, delta_hat:]
    cmap = plt.cm.gray.copy(); cmap.set_bad("white")
    panels = ([("Ground truth", x_true)] if x_true is not None else []) + \
             [("Measurement", y), (f"Reconstruction (Delta = {delta_hat})", x_est)]
    fig, ax = plt.subplots(1, len(panels) + 1, figsize=(4 * (len(panels) + 1), 3.6))
    for a, (title, img) in zip(ax, panels):
        a.imshow(show(img), cmap=cmap); a.set_title(title); a.axis("off")
    ax[-1].plot([r["delta"] for r in rows], [r["cost"] for r in rows], "o-")
    ax[-1].axvline(delta_hat, ls="--", c="m")
    ax[-1].set_xlabel("Candidate Delta (px)"); ax[-1].set_ylabel("Cost")
    fig.tight_layout()
    if out is not None:
        fig.savefig(out / "result.png", dpi=150)
        print(f"Saved to {out}")
    print(f"Total runtime: {time.time() - t0:.2f} seconds")
    plt.show()


if __name__ == "__main__":
    main()
