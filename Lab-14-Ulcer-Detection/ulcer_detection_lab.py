# %% [markdown]
# # Computer Vision — Final Lab Assessment
# ## Multi-Scale Ulcer Localization and Detection Under Specular Reflections
# **Comparative evaluation of (1) Sliding-Window HOG/LBP + SVM, (2) a CNN detector (YOLO11 with FPN/PAN neck),
# and (3) a Vision-Transformer detector (RT-DETR).**
#
# | Section | Content |
# |---|---|
# | 0 | Setup, configuration, dataset (real YOLO-format dataset **or** a synthetic dataset that reproduces the 3 traps) |
# | 1 | Common utilities: IoU / GIoU, greedy NMS, COCO-style evaluator (mAP, AP<sub>small</sub>, AP<sub>large</sub>), specular-glare detector, FP taxonomy |
# | 2 | **Stage 1** — Classical detector: HOG + LBP + colour histogram → Linear SVM, multi-scale image pyramid, greedy NMS, glare-FP count, Hard-Negative Mining |
# | 3 | **Stage 2** — YOLO11 (CNN + FPN/PAN) with Mosaic + Copy-Paste, AP<sub>small</sub>/AP<sub>large</sub> breakdown |
# | 4 | **Stage 3** — RT-DETR (object queries, Hungarian matching, no anchors, no NMS), convergence & regression-stability comparison |
# | 5 | Qualitative failure analysis (glare & clustered images, all three paradigms) |
# | 6 | **Stage 4** — Hand-computed IoU, GIoU and NMS, verified against code |
# | 7 | Quantitative benchmark table |
# | 8 | Analytical assessment questions |
#
# ### ▶ Running on Google Colab
# 1. **Runtime → Change runtime type → T4 GPU** (any GPU works; CPU-only is possible but very slow for RT-DETR).
# 2. Pick the dataset in the **configuration cell** below (`DATA_SOURCE`):
#    * `"synthetic"` (default): generates a synthetic endoscopy-like dataset with the three embedded traps
#      (≈25 % tiny lesions, specular glare, clustered / overlapping lesions), so every cell runs end to end with no download.
#    * `"drive"`: your own YOLO-format dataset in Google Drive (`images/{train,val,test}`, `labels/{train,val,test}`,
#      box **or** polygon labels; all classes are treated as "ulcer").
#    * `"zip"`: the same layout as a `.zip` file (uploaded to `/content` or in Drive).
# 3. **Runtime → Run all.** On a T4 with the synthetic data, the whole notebook takes roughly 45–60 min
#    (most of it is RT-DETR training). Results (figures, tables, weights) are written to `/content/outputs`
#    and, if `SAVE_TO_DRIVE = True`, copied to Drive at the end.

# %%
# ---- Colab / environment setup -------------------------------------------------------------
import sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:   # PyTorch, OpenCV, scikit-image, scikit-learn, pandas are preinstalled on Colab
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "tabulate"], check=True)

# ---- configuration (edit here) -------------------------------------------------------------
DATA_SOURCE   = "synthetic"                          # "synthetic" | "drive" | "zip"
DRIVE_DATASET = "/content/drive/MyDrive/ulcer_dataset"         # used when DATA_SOURCE == "drive"
ZIP_PATH      = "/content/ulcer_dataset.zip"                   # used when DATA_SOURCE == "zip"
SAVE_TO_DRIVE = False                                          # copy outputs/ to Drive at the end
DRIVE_OUT     = "/content/drive/MyDrive/ulcer_lab_outputs"

# %%
import os, json, time, math, random, warnings, shutil, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage.feature import local_binary_pattern
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import torch, torchvision

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

CUDA = torch.cuda.is_available()
if not CUDA:
    print("⚠ No GPU detected — in Colab use Runtime → Change runtime type → GPU. Falling back to a small CPU budget.")

if DATA_SOURCE in ("drive", "zip") or SAVE_TO_DRIVE:
    if IN_COLAB and not Path("/content/drive/MyDrive").exists():
        from google.colab import drive; drive.mount("/content/drive")
if DATA_SOURCE == "drive":
    DATA_ROOT = Path(DRIVE_DATASET)
elif DATA_SOURCE == "zip":
    DATA_ROOT = Path("data/ulcer_real").resolve()
    if not (DATA_ROOT / "images").exists():
        with zipfile.ZipFile(ZIP_PATH) as z: z.extractall(DATA_ROOT)
        # accept zips that wrap everything in one top-level folder
        sub = [p for p in DATA_ROOT.iterdir() if p.is_dir()]
        if not (DATA_ROOT / "images").exists() and len(sub) == 1: DATA_ROOT = sub[0]
else:
    DATA_ROOT = Path(os.environ.get("ULCER_DATA", "data/ulcer_synth")).resolve()
SYNTHETIC = DATA_SOURCE == "synthetic"
if not SYNTHETIC:
    assert (DATA_ROOT / "images" / "train").exists(), f"expected {DATA_ROOT}/images/train (YOLO layout)"
OUT = Path("outputs").resolve(); OUT.mkdir(exist_ok=True)
RUNS = OUT / "runs"

SMOKE = os.environ.get("LAB_SMOKE") == "1"     # 2-epoch pipeline test only
CFG = dict(
    DEVICE      = 0 if CUDA else "cpu",
    IMGSZ       = 320 if SYNTHETIC else 640,               # synthetic frames are 320x320
    N_SPLIT     = dict(train=300, val=60, test=60),        # synthetic dataset size
    YOLO_W      = "yolo11n.pt",
    YOLO_EPOCHS = 2 if SMOKE else (80 if SYNTHETIC else 100) if CUDA else 30,
    DETR_W      = "rtdetr-l.pt",
    DETR_EPOCHS = 2 if SMOKE else (50 if SYNTHETIC else 72) if CUDA else 15,
    BATCH_YOLO  = 16,
    BATCH_DETR  = 16 if CUDA else 4,
    WORKERS     = 2 if (CUDA and os.name != "nt") else 0,
    RETRAIN     = False,          # True = ignore cached weights in outputs/runs
)
print(f"torch {torch.__version__} | CUDA={CUDA} ({torch.cuda.get_device_name(0) if CUDA else 'cpu'}) | "
      f"data={DATA_ROOT} | synthetic={SYNTHETIC}")
print(CFG)

# %% [markdown]
# ### 0.1 Synthetic dataset with the three embedded traps (only used when no real dataset is provided)
# * **Mucosa**: pink-red background with low-frequency illumination, fine texture, vessels and an endoscopic vignette.
# * **Ulcer**: irregular polygon with a pale yellow-white fibrin base and a hyperaemic red rim; 25 % of lesions are rendered
#   with *low contrast*. Size mix: ≈25 % tiny (box side 10–30 px), medium (34–90 px), large (100–150 px).
# * **Trap 1 – tiny lesions**: tiny lesions occupy < 32×32 px.
# * **Trap 2 – specular glare**: 2–7 saturated white highlights per frame with a soft halo; 35 % are placed on or next to an
#   ulcer boundary, and a white blob on red mucosa looks very much like a tiny ulcer (pale centre + red surrounding).
# * **Trap 3 – clustered lesions**: 35 % of frames contain a cluster of 2–3 adjacent / partially overlapping ulcers.
#
# Labels are written as YOLO **polygons** (so Ultralytics Copy-Paste augmentation can cut out exact lesion masks);
# all evaluation code converts polygons to boxes.

# %%
def _smooth_radial(rng, n, amp):
    F = np.fft.rfft(rng.normal(0, 1, n)); F[4:] = 0
    r = np.fft.irfft(F, n)
    return r / (np.abs(r).max() + 1e-6) * amp

def _mucosa(rng, S):
    base = np.array([rng.uniform(70, 100), rng.uniform(85, 115), rng.uniform(170, 210)], np.float32)
    low = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), S / 10); low /= low.std() + 1e-6
    mid = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 2.5); mid /= mid.std() + 1e-6
    img = base + 16 * low[..., None] * np.array([0.6, 0.8, 1.0], np.float32) + 5 * mid[..., None]
    ves = np.zeros((S, S), np.float32)
    for _ in range(rng.integers(3, 8)):
        p = rng.uniform(0, S, 2); a = rng.uniform(0, 2 * np.pi); pts = [p.copy()]
        for _ in range(rng.integers(15, 40)):
            a += rng.normal(0, 0.35); p = p + 6 * np.array([np.cos(a), np.sin(a)]); pts.append(p.copy())
        cv2.polylines(ves, [np.array(pts, np.int32)], False, 1.0, int(rng.integers(1, 3)), cv2.LINE_AA)
    ves = cv2.GaussianBlur(ves, (0, 0), 0.8)[..., None]
    img = img * (1 - 0.35 * ves) + np.array([90, 40, 120], np.float32) * 0.35 * ves
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    c = S / 2 + rng.normal(0, S * 0.08, 2)
    r = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (S * 0.75)
    return img * (1 - 0.45 * r ** 2)[..., None]

def _paint_ulcer(img, rng, cx, cy, L, aspect, ang, contrast):
    S = img.shape[0]
    rx = L / 2 / 1.2; ry = rx * aspect
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rr = 1 + _smooth_radial(rng, 48, 0.18)
    x, y = rx * rr * np.cos(th), ry * rr * np.sin(th)
    poly = np.stack([cx + x * np.cos(ang) - y * np.sin(ang), cy + x * np.sin(ang) + y * np.cos(ang)], 1)
    core = np.zeros((S, S), np.float32)
    cv2.fillPoly(core, [np.round(poly * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
    rim_w = max(1.5, 0.16 * min(rx, ry) * 2)
    k = int(2 * rim_w) | 1
    outer = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    outer = cv2.GaussianBlur(outer, (0, 0), rim_w * 0.5)
    core_b = cv2.GaussianBlur(core, (0, 0), 0.8)
    rim = np.clip(outer - core_b, 0, 1)[..., None]
    a_rim = 0.7 * contrast * rim
    img[:] = img * (1 - a_rim) + np.array([45, 40, 175], np.float32) * a_rim
    tex = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 1.2) * 18
    fib = np.array([rng.uniform(120, 155), rng.uniform(170, 200), rng.uniform(195, 215)], np.float32) + tex[..., None]
    a = contrast * core_b[..., None] * rng.uniform(0.75, 0.95)
    img[:] = img * (1 - a) + fib * a
    m = (outer > 0.25).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    ys, xs = np.nonzero(m)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], cnt

def _paint_glare(img, rng, cx, cy, size):
    S = img.shape[0]
    layer = np.zeros((S, S), np.float32)
    for _ in range(rng.integers(1, 4)):
        c = (cx + rng.normal(0, size * 0.5), cy + rng.normal(0, size * 0.5))
        ax = (max(1, size * rng.uniform(0.4, 1.0)), max(1, size * rng.uniform(0.2, 0.6)))
        cv2.ellipse(layer, (int(c[0] * 16), int(c[1] * 16)), (int(ax[0] * 16), int(ax[1] * 16)),
                    rng.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA, shift=4)
    core = cv2.GaussianBlur(layer, (0, 0), max(0.6, size * 0.15))
    halo = cv2.GaussianBlur(layer, (0, 0), max(1.0, size * 0.8)) * 0.45
    I = np.clip(core * 1.3 + halo, 0, 1)[..., None]
    img[:] = img * (1 - I) + np.array([250, 252, 255], np.float32) * I

def _box_iou_np(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

def make_synthetic_image(rng, S=320):
    img = _mucosa(rng, S)
    specs = []
    def sample_L(cls=None):
        cls = cls or rng.choice(["tiny", "medium", "large"], p=[0.27, 0.43, 0.30])
        return cls, {"tiny": rng.uniform(10, 30), "medium": rng.uniform(34, 90), "large": rng.uniform(100, 150)}[cls]
    n_ulcer = 0 if rng.random() < 0.10 else rng.integers(1, 4)
    clustered = n_ulcer > 0 and rng.random() < 0.35
    if clustered:
        cls, L = sample_L(rng.choice(["tiny", "medium", "large"], p=[0.45, 0.45, 0.10]))
        m = L / 2 + 4; c0 = rng.uniform(m + L / 2, S - m - L / 2, 2)
        specs.append((c0, L))
        for _ in range(rng.integers(1, 3)):
            _, L2 = sample_L(cls)
            d = (L + L2) / 2 * rng.uniform(0.55, 1.0); a = rng.uniform(0, 2 * np.pi)
            c = np.clip(c0 + d * np.array([np.cos(a), np.sin(a)]), L2 / 2 + 3, S - L2 / 2 - 3)
            specs.append((c, L2))
        n_ulcer = rng.integers(0, 2)
    for _ in range(n_ulcer):
        for _try in range(30):
            _, L = sample_L(); m = L / 2 + 3
            c = rng.uniform(m, S - m, 2)
            bx = [c[0] - L / 2, c[1] - L / 2, c[0] + L / 2, c[1] + L / 2]
            if all(_box_iou_np(bx, [s[0][0] - s[1] / 2, s[0][1] - s[1] / 2, s[0][0] + s[1] / 2, s[0][1] + s[1] / 2]) < 0.02
                   for s in specs):
                specs.append((c, L)); break
    boxes, polys = [], []
    for c, L in specs:
        contrast = rng.uniform(0.45, 0.65) if rng.random() < 0.25 else rng.uniform(0.75, 1.0)
        b, p = _paint_ulcer(img, rng, c[0], c[1], L, rng.uniform(0.6, 1.0), rng.uniform(0, np.pi), contrast)
        boxes.append(b); polys.append(p)
    glare = []
    for _ in range(rng.integers(2, 8)):
        size = rng.uniform(2, 10)
        if specs and rng.random() < 0.35:
            c, L = specs[rng.integers(len(specs))]; a = rng.uniform(0, 2 * np.pi)
            g = c + L / 2 * rng.uniform(0.7, 1.2) * np.array([np.cos(a), np.sin(a)])
        else:
            g = rng.uniform(10, S - 10, 2)
        _paint_glare(img, rng, g[0], g[1], size); glare.append([float(g[0]), float(g[1]), float(size)])
    img = img + rng.normal(0, 3, img.shape)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.float32), (0, 0), 0.6)
    return np.clip(img, 0, 255).astype(np.uint8), boxes, polys, glare, clustered

def build_synthetic_dataset(root, n_split, S=320, seed=SEED):
    rng = np.random.default_rng(seed)
    meta = {}
    for split, n in n_split.items():
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, boxes, polys, glare, clustered = make_synthetic_image(rng, S)
            name = f"{split}_{i:04d}"
            cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(root / "labels" / split / f"{name}.txt", "w") as f:
                for p in polys:
                    f.write("0 " + " ".join(f"{v / S:.5f}" for v in p.reshape(-1)) + "\n")
            meta[name] = dict(glare=glare, clustered=bool(clustered), boxes=[list(map(int, b)) for b in boxes])
    json.dump(meta, open(root / "meta.json", "w"))

if SYNTHETIC and not (DATA_ROOT / "meta.json").exists():
    t0 = time.time(); build_synthetic_dataset(DATA_ROOT, CFG["N_SPLIT"])
    print(f"synthetic dataset generated in {time.time() - t0:.1f}s")

DATA_YAML = OUT / "ulcer_data.yaml"
DATA_YAML.write_text(f"path: {DATA_ROOT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ulcer\n")

# %%
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

def list_images(split):
    return sorted(p for p in (DATA_ROOT / "images" / split).iterdir() if p.suffix.lower() in IMG_EXT)

def read_gt(img_path, W, H):
    """YOLO label (box or polygon, any class) -> (N,4) xyxy pixel boxes. All classes collapse to 'ulcer'."""
    lbl = DATA_ROOT / "labels" / img_path.parent.name / (img_path.stem + ".txt")
    out = []
    if lbl.exists():
        for line in lbl.read_text().split("\n"):
            v = [float(t) for t in line.split()]
            if len(v) == 5:
                cx, cy, w, h = v[1] * W, v[2] * H, v[3] * W, v[4] * H
                out.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            elif len(v) > 5:
                xs, ys = np.array(v[1::2]) * W, np.array(v[2::2]) * H
                out.append([xs.min(), ys.min(), xs.max(), ys.max()])
    return np.array(out, np.float32).reshape(-1, 4)

def load_split(split):
    items = []
    for p in list_images(split):
        img = cv2.imread(str(p)); H, W = img.shape[:2]
        items.append(dict(path=p, img=img, gt=read_gt(p, W, H)))
    return items

DS = {s: load_split(s) for s in ("train", "val", "test")}
for s, items in DS.items():
    g = np.concatenate([it["gt"] for it in items]) if items else np.zeros((0, 4))
    area = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    print(f"{s:5s}: {len(items):4d} images, {len(g):4d} ulcers, tiny(<32²)={np.mean(area < 32 ** 2) * 100:.1f}%, "
          f"large(>96²)={np.mean(area > 96 ** 2) * 100:.1f}%, ulcers/img={len(g) / max(1, len(items)):.2f}")

# %%
fig, axs = plt.subplots(2, 4, figsize=(16, 8))
for ax, it in zip(axs.ravel(), DS["train"][:8]):
    ax.imshow(cv2.cvtColor(it["img"], cv2.COLOR_BGR2RGB))
    for b in it["gt"]:
        ax.add_patch(mpatches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1.5))
    ax.set_title(it["path"].name); ax.axis("off")
plt.suptitle("Training samples with ground-truth ulcer boxes (green)"); plt.tight_layout()
plt.savefig(OUT / "00_dataset_samples.png", dpi=110); plt.show()

# %% [markdown]
# ## 1. Common utilities
# Coordinates are continuous pixel coordinates `(x1, y1, x2, y2)`, area = `(x2-x1)·(y2-y1)`
# (the COCO / torchvision convention, no "+1").
#
# * **IoU** = |B∩G| / |B∪G|.  **GIoU** = IoU − |C \ (B∪G)| / |C|, where C is the smallest box enclosing B and G.
# * **Greedy NMS**: sort by score; keep the best box; drop every remaining box whose IoU with it is **> τ**; repeat.
# * **Evaluator**: COCO protocol re-implemented in NumPy (IoU thresholds 0.50:0.05:0.95, 101-point interpolated AP,
#   max 100 detections, area ranges small < 32², medium 32²–96², large > 96² with COCO "ignore" semantics).
#   The same evaluator scores all three paradigms, so the numbers are directly comparable.
# * **Specular-glare mask**: HSV pixels with V ≥ 225 and S ≤ 50 (saturated, colourless highlights), opened with a 3×3
#   kernel, connected components ≥ 5 px. A false positive is **glare-induced** when it has IoU < 0.3 with every
#   ground-truth ulcer and covers ≥ 50 % of the pixels of at least one glare component.

# %%
def iou_matrix(a, b):
    a = np.asarray(a, np.float64).reshape(-1, 4); b = np.asarray(b, np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    aa = np.prod(a[:, 2:] - a[:, :2], 1); ab = np.prod(b[:, 2:] - b[:, :2], 1)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-12)

def giou(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    inter =max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    C = (max(a[2], b[2]) - min(a[0], b[0])) * (max(a[3], b[3]) - min(a[1], b[1]))
    iou = inter / union
    return iou - (C - union) / C

def nms_greedy(boxes, scores, iou_thr):
    """Classic greedy NMS. Returns indices of kept boxes (sorted by score). Suppresses IoU > iou_thr."""
    boxes = np.asarray(boxes, np.float64); order = np.argsort(-np.asarray(scores), kind="stable"); keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=int)

AREA_RNG = dict(all=(0, 1e10), small=(0, 32 ** 2), medium=(32 ** 2, 96 ** 2), large=(96 ** 2, 1e10))

def _match_image(db, ds, gb, thr, rng):
    """COCO-style greedy matching for one image / one IoU threshold / one area range."""
    order = np.argsort(-ds, kind="mergesort")[:100]; db, ds = db[order], ds[order]
    ga = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
    gign = (ga < rng[0]) | (ga >= rng[1])
    gorder = np.argsort(gign, kind="mergesort"); gb, gign = gb[gorder], gign[gorder]
    ious = iou_matrix(db, gb) if len(db) and len(gb) else np.zeros((len(db), len(gb)))
    gmatched = np.zeros(len(gb), bool); tp = np.zeros(len(db), bool); dign = np.zeros(len(db), bool)
    for d in range(len(db)):
        best, best_iou = -1, min(thr, 1 - 1e-10)
        for g in range(len(gb)):
            if gmatched[g]: continue
            if best > -1 and not gign[best] and gign[g]: break
            if ious[d, g] < best_iou: continue
            best, best_iou = g, ious[d, g]
        if best > -1:
            gmatched[best] = True; tp[d] = True; dign[d] = gign[best]
        else:
            da = (db[d, 2] - db[d, 0]) * (db[d, 3] - db[d, 1]); dign[d] = da < rng[0] or da >= rng[1]
    return ds, tp, dign, int((~gign).sum())

def coco_eval(preds, gts):
    """preds: list of (boxes (N,4), scores (N,)); gts: list of (M,4). Returns dict of AP metrics."""
    res = {}
    thrs = np.round(np.arange(0.5, 0.951, 0.05), 2)
    for rname, rng in AREA_RNG.items():
        aps = []
        for t in thrs:
            S, T, npos = [], [], 0
            for (db, ds), gb in zip(preds, gts):
                s, tp, ign, n = _match_image(np.asarray(db).reshape(-1, 4), np.asarray(ds).reshape(-1), gb, t, rng)
                S.append(s[~ign]); T.append(tp[~ign]); npos += n
            if npos == 0: aps.append(np.nan); continue
            S = np.concatenate(S); T = np.concatenate(T)
            o = np.argsort(-S, kind="mergesort"); T = T[o]
            ctp = np.cumsum(T); cfp = np.cumsum(~T)
            rec = ctp / npos; prec = ctp / np.maximum(ctp + cfp, 1e-12)
            prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
            rs = np.linspace(0, 1, 101); idx = np.searchsorted(rec, rs, side="left")
            q = np.array([prec[i] if i < len(prec) else 0 for i in idx])
            aps.append(q.mean())
        aps = np.array(aps)
        if rname == "all":
            res["mAP50"] = aps[0]; res["mAP75"] = aps[5]; res["mAP50-95"] = np.nanmean(aps)
        else:
            res[f"AP_{rname}"] = np.nanmean(aps) if not np.all(np.isnan(aps)) else np.nan
    return res

def specular_components(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] >= 225) & (hsv[..., 1] <= 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    comps = [(lab == i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 5]
    return comps, m

def operating_point(preds, items, thr, iou_thr=0.5):
    """Precision / recall / FP-per-image at a confidence threshold + FP taxonomy (glare / localisation / background)."""
    TP = FP = FN = 0; fp_kind = dict(glare=0, localisation=0, background=0); per_img = []
    for (db, ds), it in zip(preds, items):
        db = np.asarray(db).reshape(-1, 4); ds = np.asarray(ds).reshape(-1)
        k = ds >= thr; db, ds = db[k], ds[k]; o = np.argsort(-ds); db = db[o]
        gb = it["gt"]; ious = iou_matrix(db, gb) if len(db) and len(gb) else np.zeros((len(db), len(gb)))
        used = np.zeros(len(gb), bool); kinds = []
        comps = None
        for d in range(len(db)):
            j = -1
            if len(gb):
                cand = np.where(~used & (ious[d] >= iou_thr))[0]
                if len(cand): j = cand[np.argmax(ious[d, cand])]
            if j >= 0:
                used[j] = True; TP += 1; kinds.append("tp"); continue
            FP += 1
            if len(gb) and ious[d].max() >= 0.3: kind = "localisation"
            else:
                if comps is None: comps, _ = specular_components(it["img"])
                x1, y1, x2, y2 = np.clip(np.round(db[d]).astype(int), 0, None)
                kind = "background"
                for c in comps:
                    if c[y1:y2, x1:x2].sum() >= 0.5 * c.sum(): kind = "glare"; break
            fp_kind[kind] += 1; kinds.append(kind)
        FN += int((~used).sum()); per_img.append(dict(boxes=db, kinds=kinds))
    n = len(items)
    return dict(thr=thr, TP=TP, FP=FP, FN=FN, precision=TP / max(1, TP + FP), recall=TP / max(1, TP + FN),
                FP_per_img=FP / n, glare_FP=fp_kind["glare"], loc_FP=fp_kind["localisation"],
                bg_FP=fp_kind["background"], per_img=per_img)

def f1_threshold(preds, items, iou_thr=0.5):
    """Confidence threshold that maximises F1 (IoU 0.5) — chosen on the validation split."""
    S, T, npos = [], [], 0
    for (db, ds), it in zip(preds, items):
        s, tp, ign, n = _match_image(np.asarray(db).reshape(-1, 4), np.asarray(ds).reshape(-1), it["gt"], iou_thr, AREA_RNG["all"])
        S.append(s); T.append(tp); npos += n
    S = np.concatenate(S); T = np.concatenate(T); o = np.argsort(-S); S, T = S[o], T[o]
    ctp = np.cumsum(T); prec = ctp / np.arange(1, len(T) + 1); rec = ctp / max(1, npos)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12); i = int(np.argmax(f1))
    return float(S[i]), float(f1[i])

# sanity checks against torchvision
_a = np.array([[10, 10, 50, 50], [30, 30, 80, 70.]]); _b = np.array([[20, 15, 60, 55.]])
assert np.allclose(iou_matrix(_a, _b), torchvision.ops.box_iou(torch.tensor(_a), torch.tensor(_b)).numpy())
assert np.isclose(giou(_a[0], _b[0]), torchvision.ops.generalized_box_iou(torch.tensor(_a[:1]), torch.tensor(_b)).item())
_bx = np.random.rand(200, 2) * 300; _bx = np.hstack([_bx, _bx + 10 + np.random.rand(200, 2) * 60]); _sc = np.random.rand(200)
assert set(nms_greedy(_bx, _sc, 0.5)) == set(torchvision.ops.nms(torch.tensor(_bx), torch.tensor(_sc), 0.5).numpy())
print("IoU / GIoU / NMS implementations match torchvision ✔")

if SYNTHETIC:   # check the HSV glare detector against the generator's ground-truth glare centres
    meta = json.load(open(DATA_ROOT / "meta.json")); hit = tot = 0
    for it in DS["test"]:
        _, m = specular_components(it["img"])
        for gx, gy, gs in meta[it["path"].stem]["glare"]:
            tot += 1; x, y = int(gx), int(gy); hit += m[max(0, y - 3):y + 4, max(0, x - 3):x + 4].any()
    print(f"HSV specular detector finds {hit}/{tot} = {hit / tot:.1%} of the synthetic glare spots")

# %% [markdown]
# ## 2. Stage 1 — Classical detector: multi-scale sliding window + HOG/LBP/colour + Linear SVM
#
# **Descriptor (380-D) for a 32×32 window**
# * HOG: 8×8 cells, 16×16 blocks (stride 8), 9 orientation bins → 3×3 blocks × 4 cells × 9 = **324-D** (shape / boundary).
# * Uniform LBP (P = 8, R = 1, 10 codes) histogram on a 2×2 grid → **40-D** (micro-texture: fibrin vs. smooth glare).
# * HSV colour histogram (8 H + 4 S + 4 V bins) → **16-D** (glare is colourless and saturated in V, fibrin is yellowish).
#
# LBP and colour histograms are computed with **integral histograms**, and HOG with `cv2.HOGDescriptor` at explicit
# window locations, so every window of a pyramid level is described in a single vectorised pass, and training patches are
# described by *exactly* the same code path as test windows.
#
# **Image pyramid.** The window is fixed (32 px) so the *image* is rescaled. The scale factors are derived from the
# training box-size distribution: from 32 / (2nd-percentile lesion side) — upsampling so tiny lesions fill the window —
# down to 32 / (99th-percentile side), in geometric steps of 0.75. Stride is 8 px on up-sampled levels and 4 px on
# down-sampled levels. Overlapping windows are merged with greedy NMS (τ = 0.3, the usual choice for HOG detectors).
#
# **Training data.** Positives: square window around every GT box (+ 4 jittered copies, horizontal and vertical flip).
# Negatives: random healthy-tissue windows (IoU < 0.2 with all GTs) **plus windows centred on specular-glare components**.
# Then **one round of Hard-Negative Mining**: run the detector over the training images, keep the highest-scoring
# windows (score > 0) whose IoU with every GT is < 0.3, add them to the negative set and retrain.

# %%
WIN = 32
HOG = cv2.HOGDescriptor((WIN, WIN), (16, 16), (8, 8), (8, 8), 9)

def _integral(onehot):
    I = np.zeros((onehot.shape[0] + 1, onehot.shape[1] + 1, onehot.shape[2]), np.float32)
    I[1:, 1:] = onehot.cumsum(0).cumsum(1)
    return I

def _box_sum(I, x0, y0, s):
    return I[y0 + s, x0 + s] - I[y0, x0 + s] - I[y0 + s, x0] + I[y0, x0]

def features_at(level, xs, ys):
    """Descriptors of 32x32 windows with top-left corners (xs, ys) in image `level` (BGR uint8)."""
    xs = np.asarray(xs, int); ys = np.asarray(ys, int)
    gray = cv2.cvtColor(level, cv2.COLOR_BGR2GRAY)
    h = HOG.compute(gray, (8, 8), (0, 0), tuple((int(x), int(y)) for x, y in zip(xs, ys))).reshape(len(xs), -1)
    lbp = local_binary_pattern(gray, 8, 1, "uniform").astype(np.int64)
    I = _integral(np.eye(10, dtype=np.float32)[lbp])
    l = [_box_sum(I, xs + dx, ys + dy, 16) / 256 for dx in (0, 16) for dy in (0, 16)]
    hsv = cv2.cvtColor(level, cv2.COLOR_BGR2HSV)
    q = np.concatenate([np.eye(8, dtype=np.float32)[np.minimum(hsv[..., 0].astype(int) * 8 // 180, 7)],
                        np.eye(4, dtype=np.float32)[hsv[..., 1].astype(int) * 4 // 256],
                        np.eye(4, dtype=np.float32)[hsv[..., 2].astype(int) * 4 // 256]], axis=2)
    c = _box_sum(_integral(q), xs, ys, WIN) / (WIN * WIN)
    return np.hstack([h, np.sqrt(np.hstack(l)), np.sqrt(c)]).astype(np.float32)

def resize_level(img, f):
    H, W = img.shape[:2]
    return cv2.resize(img, (max(1, round(W * f)), max(1, round(H * f))),
                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)

_all_gt = np.concatenate([it["gt"] for it in DS["train"]])
_side = np.maximum(_all_gt[:, 2] - _all_gt[:, 0], _all_gt[:, 3] - _all_gt[:, 1])
f_hi, f_lo = WIN / np.percentile(_side, 2), WIN / np.percentile(_side, 99)
FACTORS = [f_hi * 0.75 ** k for k in range(int(np.ceil(np.log(f_lo / f_hi) / np.log(0.75))) + 1)]
print("pyramid scale factors:", np.round(FACTORS, 3), "→ window covers",
      np.round([WIN / f for f in FACTORS]).astype(int), "px")

def window_at_box(img, box):
    """Pyramid level + window position that best frames a box (square window centred on it)."""
    side = max(box[2] - box[0], box[3] - box[1], 4); f = WIN / side
    level = resize_level(img, f); lh, lw = level.shape[:2]
    if lw < WIN or lh < WIN: return None
    cx, cy = (box[0] + box[2]) / 2 * f, (box[1] + box[3]) / 2 * f
    return level, int(np.clip(round(cx - WIN / 2), 0, lw - WIN)), int(np.clip(round(cy - WIN / 2), 0, lh - WIN))

def positive_features(items):
    F = []
    for it in items:
        for b in it["gt"]:
            r = window_at_box(it["img"], b)
            if r is None: continue
            level, x, y = r; lh, lw = level.shape[:2]
            jit = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]
            xs = [int(np.clip(x + dx, 0, lw - WIN)) for dx, _ in jit]; ys = [int(np.clip(y + dy, 0, lh - WIN)) for _, dy in jit]
            F.append(features_at(level, xs, ys))
            F.append(features_at(np.ascontiguousarray(level[:, ::-1]), [lw - WIN - x], [y]))
            F.append(features_at(np.ascontiguousarray(level[::-1]), [x], [lh - WIN - y]))
    return np.vstack(F)

def negative_features(items, rng, n_random=20, n_glare=3):
    Fr, Fg = [], []
    for it in items:
        img = it["img"]; H, W = img.shape[:2]
        for f in rng.choice(FACTORS, 4, replace=False):
            level = resize_level(img, f); lh, lw = level.shape[:2]
            if lw <= WIN or lh <= WIN: continue
            xs = rng.integers(0, lw - WIN, n_random // 4); ys = rng.integers(0, lh - WIN, n_random // 4)
            bx = np.stack([xs, ys, xs + WIN, ys + WIN], 1) / f
            ok = iou_matrix(bx, it["gt"]).max(1) < 0.2 if len(it["gt"]) else np.ones(len(bx), bool)
            if ok.any(): Fr.append(features_at(level, xs[ok], ys[ok]))
        comps, _ = specular_components(img)
        comps = sorted(comps, key=lambda c: -c.sum())[:n_glare]
        for c in comps:
            yy, xx = np.nonzero(c); s = max(np.ptp(xx), np.ptp(yy)) + 1
            side = float(np.clip(2.5 * s, 12, 100)); cx, cy = xx.mean(), yy.mean()
            box = np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2])
            if len(it["gt"]) and iou_matrix(box[None], it["gt"]).max() >= 0.2: continue
            r = window_at_box(img, box)
            if r: Fg.append(features_at(r[0], [r[1]], [r[2]]))
    return np.vstack(Fr), (np.vstack(Fg) if Fg else np.zeros((0, Fr[0].shape[1]), np.float32))

def sliding_window_detect(img, clf, score_floor=-1.0, nms_iou=0.3, topk=3000, max_det=100, return_raw=False):
    w = clf[-1].coef_.ravel() / clf[0].scale_; b = clf[-1].intercept_[0] - (clf[0].mean_ * w).sum()
    B, S, Fs = [], [], []
    for f in FACTORS:
        level = resize_level(img, f); lh, lw = level.shape[:2]
        if lw < WIN or lh < WIN: continue
        st = 8 if f >= 1 else 4
        gx, gy = np.meshgrid(np.arange(0, lw - WIN + 1, st), np.arange(0, lh - WIN + 1, st))
        xs, ys = gx.ravel(), gy.ravel()
        F = features_at(level, xs, ys); s = F @ w + b; k = s > score_floor
        B.append(np.stack([xs, ys, xs + WIN, ys + WIN], 1)[k] / f); S.append(s[k])
        if return_raw: Fs.append(F[k])
    B = np.concatenate(B); S = np.concatenate(S)
    if return_raw: return B, S, np.concatenate(Fs)
    o = np.argsort(-S)[:topk]; B, S = B[o], S[o]
    keep = nms_greedy(B, S, nms_iou)[:max_det]
    return B[keep], S[keep]

def train_svm(Xp, Xn, C=0.05):
    X = np.vstack([Xp, Xn]); y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    return make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=20000, random_state=SEED)).fit(X, y)

# %%
rng = np.random.default_rng(SEED); t0 = time.time()
Xp = positive_features(DS["train"])
Xn_rand, Xn_glare = negative_features(DS["train"], rng)
print(f"positives {len(Xp)} | healthy-tissue negatives {len(Xn_rand)} | glare negatives {len(Xn_glare)} "
      f"| dim {Xp.shape[1]} | {time.time() - t0:.1f}s")
svm0 = train_svm(Xp, np.vstack([Xn_rand, Xn_glare]))

def run_classical(clf, items):
    preds, times = [], []
    for it in items:
        t = time.perf_counter(); preds.append(sliding_window_detect(it["img"], clf)); times.append(time.perf_counter() - t)
    return preds, 1 / np.mean(times)

t0 = time.time()
pred_test_0, fps_cls = run_classical(svm0, DS["test"])
op0 = operating_point(pred_test_0, DS["test"], 0.0); ap0 = coco_eval(pred_test_0, [it["gt"] for it in DS["test"]])
print(f"round-0 test inference {time.time() - t0:.1f}s ({fps_cls:.2f} FPS)")

# %% [markdown]
# ### 2.1 Hard-Negative Mining (one round)

# %%
t0 = time.time(); hard = []
for it in DS["train"]:
    B, S, F = sliding_window_detect(it["img"], svm0, score_floor=0.0, return_raw=True)
    if not len(B): continue
    ok = iou_matrix(B, it["gt"]).max(1) < 0.3 if len(it["gt"]) else np.ones(len(B), bool)
    B, S, F = B[ok], S[ok], F[ok]
    o = np.argsort(-S)[:200]; keep = nms_greedy(B[o], S[o], 0.5)[:30]   # 30 diverse hardest windows / image
    hard.append(F[o][keep])
Xn_hard = np.vstack(hard)
print(f"mined {len(Xn_hard)} hard negatives in {time.time() - t0:.1f}s")
svm1 = train_svm(Xp, np.vstack([Xn_rand, Xn_glare, Xn_hard]))
pred_test_1, fps_cls = run_classical(svm1, DS["test"])
op1 = operating_point(pred_test_1, DS["test"], 0.0); ap1 = coco_eval(pred_test_1, [it["gt"] for it in DS["test"]])

hnm = pd.DataFrame([{**{k: v for k, v in op.items() if k != "per_img"}, "AP50": ap["mAP50"], "mAP50-95": ap["mAP50-95"]}
                    for op, ap in [(op0, ap0), (op1, ap1)]], index=["before HNM", "after 1 round HNM"])
hnm = hnm[["TP", "FP", "FN", "glare_FP", "loc_FP", "bg_FP", "precision", "recall", "FP_per_img", "AP50", "mAP50-95"]]
print(f"Test split, SVM decision threshold = 0 (the SVM margin), IoU 0.5, {len(DS['test'])} images")
hnm.round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
hnm[["glare_FP", "loc_FP", "bg_FP"]].plot.bar(stacked=True, ax=ax[0], color=["#e377c2", "#ff7f0e", "#7f7f7f"], rot=0)
ax[0].set_title("False positives on the test split by cause (score > 0)"); ax[0].set_ylabel("# FP")
hnm[["precision", "recall", "AP50"]].plot.bar(ax=ax[1], rot=0, ylim=(0, 1)); ax[1].set_title("Effect of one HNM round")
plt.tight_layout(); plt.savefig(OUT / "01_hard_negative_mining.png", dpi=110); plt.show()

# final classical model: operating threshold chosen on the validation split (max F1)
pred_val_cls, _ = run_classical(svm1, DS["val"])
thr_cls, f1v = f1_threshold(pred_val_cls, DS["val"])
pred_test_cls = pred_test_1
print(f"classical: val-F1-optimal SVM threshold = {thr_cls:.3f} (val F1 = {f1v:.3f})")

# %% [markdown]
# ## 3. Stage 2 — CNN detector: YOLO11-n (CSP backbone + FPN/PAN neck, anchor-free, decoupled head)
# * **Multi-scale design**: the FPN/PAN neck fuses stride-8/16/32 maps; the stride-8 head (P3) is what keeps
#   < 32 px lesions alive (a 12 px ulcer is still 1.5 × 1.5 cells on P3 but disappears at P5).
# * **Augmentation**: Mosaic (p = 1.0, closed for the last epochs), **Copy-Paste** (p = 0.3 — enabled because labels are
#   polygons, so whole lesions incl. small ones are pasted into new contexts), scale jitter ±50 %, flips (endoscopic
#   frames have no canonical orientation), HSV jitter.
# * **Losses**: CIoU box loss + Distribution Focal Loss (box regression), BCE classification loss; task-aligned assigner.
# * COCO-pretrained weights, fine-tuned on the ulcer data.

# %%
from ultralytics import YOLO, RTDETR

def train_ultralytics(kind):
    name = {"yolo": "yolo", "detr": "rtdetr"}[kind]; best = RUNS / name / "weights" / "best.pt"
    if best.exists() and not CFG["RETRAIN"]:
        print(f"using cached {best}"); return best
    common = dict(data=str(DATA_YAML), imgsz=CFG["IMGSZ"], device=CFG["DEVICE"], workers=CFG["WORKERS"], project=str(RUNS),
                  name=name, exist_ok=True, seed=SEED, plots=True, verbose=False, patience=0,
                  flipud=0.5, fliplr=0.5, degrees=10, scale=0.5, hsv_h=0.01, hsv_s=0.4, hsv_v=0.3)
    t0 = time.time()
    if kind == "yolo":
        YOLO(CFG["YOLO_W"]).train(epochs=CFG["YOLO_EPOCHS"], batch=CFG["BATCH_YOLO"], mosaic=1.0, copy_paste=0.3,
                                  close_mosaic=max(2, CFG["YOLO_EPOCHS"] // 10), **common)
    else:
        RTDETR(CFG["DETR_W"]).train(epochs=CFG["DETR_EPOCHS"], batch=CFG["BATCH_DETR"], mosaic=1.0, copy_paste=0.3,
                                    close_mosaic=max(2, CFG["DETR_EPOCHS"] // 10), deterministic=False, **common)
    print(f"{name} trained in {(time.time() - t0) / 60:.1f} min"); return best

def run_ultralytics(model, items, conf=0.001, iou=0.7, warmup=3):
    for it in items[:warmup]: model.predict(it["img"], imgsz=CFG["IMGSZ"], conf=conf, iou=iou, device=CFG["DEVICE"], verbose=False)
    preds, times = [], []
    for it in items:
        t = time.perf_counter()
        r = model.predict(it["img"], imgsz=CFG["IMGSZ"], conf=conf, iou=iou, max_det=100, device=CFG["DEVICE"], verbose=False)[0]
        times.append(time.perf_counter() - t)
        preds.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
    return preds, 1 / np.mean(times)

yolo_best = train_ultralytics("yolo")
yolo = YOLO(str(yolo_best))
pred_val_yolo, _ = run_ultralytics(yolo, DS["val"])
thr_yolo, _ = f1_threshold(pred_val_yolo, DS["val"])
pred_test_yolo, fps_yolo = run_ultralytics(yolo, DS["test"])
ap_yolo = coco_eval(pred_test_yolo, [it["gt"] for it in DS["test"]])
print(f"YOLO11 test: " + ", ".join(f"{k}={v:.3f}" for k, v in ap_yolo.items()) + f" | val-F1 thr={thr_yolo:.3f} | {fps_yolo:.1f} FPS")
m = yolo.val(data=str(DATA_YAML), split="test", imgsz=CFG["IMGSZ"], device=CFG["DEVICE"], verbose=False, plots=False)
print(f"cross-check with Ultralytics' own evaluator: mAP50={m.box.map50:.3f}, mAP50-95={m.box.map:.3f}")

# %% [markdown]
# ## 4. Stage 3 — Vision-Transformer detector: RT-DETR-L
# * Hybrid encoder (CNN backbone + efficient attention-based intra-scale interaction + cross-scale fusion) and a
#   transformer decoder with **300 learned object queries**; each query directly predicts one box + class.
# * Training uses **Hungarian (bipartite) matching** between queries and GT, with focal-style (varifocal) classification
#   loss + L1 + GIoU box losses; no anchors, **no NMS at inference** (one-to-one assignment).
# * Same data, augmentation and image size as YOLO; COCO-pretrained weights.

# %%
detr_best = train_ultralytics("detr")
detr = RTDETR(str(detr_best))
pred_val_detr, _ = run_ultralytics(detr, DS["val"])
thr_detr, _ = f1_threshold(pred_val_detr, DS["val"])
pred_test_detr, fps_detr = run_ultralytics(detr, DS["test"])
ap_detr = coco_eval(pred_test_detr, [it["gt"] for it in DS["test"]])
print(f"RT-DETR test: " + ", ".join(f"{k}={v:.3f}" for k, v in ap_detr.items()) + f" | val-F1 thr={thr_detr:.3f} | {fps_detr:.1f} FPS")
m = detr.val(data=str(DATA_YAML), split="test", imgsz=CFG["IMGSZ"], device=CFG["DEVICE"], verbose=False, plots=False)
print(f"cross-check with Ultralytics' own evaluator: mAP50={m.box.map50:.3f}, mAP50-95={m.box.map:.3f}")

# %% [markdown]
# ### 4.1 Training curves — box-regression loss and classification loss (train & val), and convergence
# YOLO box regression = CIoU loss (+ DFL); RT-DETR box regression = GIoU loss (+ L1). Both have a classification loss.

# %%
def load_results(name):
    df = pd.read_csv(RUNS / name / "results.csv"); df.columns = [c.strip() for c in df.columns]; return df

ry, rd = load_results("yolo"), load_results("rtdetr")
fig, axs = plt.subplots(2, 3, figsize=(17, 8))
for row, (df, title, boxcols) in enumerate([(ry, "YOLO11-n", ["box_loss", "dfl_loss"]), (rd, "RT-DETR-L", ["giou_loss", "l1_loss"])]):
    for col, lname in enumerate(boxcols + ["cls_loss"]):
        ax = axs[row, col]
        for split, ls in (("train", "-"), ("val", "--")):
            c = f"{split}/{lname}"
            if c in df: ax.plot(df["epoch"], df[c], ls, label=split)
        ax.set_title(f"{title} — {lname}"); ax.set_xlabel("epoch"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "02_training_curves.png", dpi=110); plt.show()

def conv_stats(df, name):
    m = df["metrics/mAP50-95(B)"].values; vbox = df[[c for c in df if c.startswith("val/") and ("box" in c or "giou" in c)][0]].values
    tail = vbox[-5:]
    return dict(model=name, best_mAP50_95=m.max(), epoch_to_90pct=int(np.argmax(m >= 0.9 * m.max())) + 1,
                epochs=len(m), val_box_loss_last5_cv=float(tail.std() / tail.mean()),
                val_mAP_last5_std=float(m[-5:].std()))

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for df, n in ((ry, "YOLO11-n"), (rd, "RT-DETR-L")):
    ax[0].plot(df["epoch"] / df["epoch"].max(), df["metrics/mAP50-95(B)"], label=n)
    vb = [c for c in df if c.startswith("val/") and ("box" in c or "giou" in c)][0]
    ax[1].plot(df["epoch"] / df["epoch"].max(), df[vb] / df[vb].iloc[0], label=f"{n} ({vb})")
ax[0].set_title("val mAP50-95 vs. fraction of training"); ax[1].set_title("val box-regression loss (normalised to epoch 1)")
for a in ax: a.set_xlabel("fraction of schedule"); a.legend()
plt.tight_layout(); plt.savefig(OUT / "03_convergence.png", dpi=110); plt.show()
conv = pd.DataFrame([conv_stats(ry, "YOLO11-n"), conv_stats(rd, "RT-DETR-L")]).set_index("model"); conv.round(4)

# %% [markdown]
# ### 4.2 Bounding-box regression stability (test split)
# For every correctly detected lesion (IoU ≥ 0.5 at the operating threshold) we measure (a) the mean / std of its IoU
# with the GT, and (b) **prediction consistency under nuisance perturbations** (brightness ×1.15 and Gaussian noise σ = 6):
# the IoU between the box predicted on the clean frame and on the perturbed frame for the same lesion.

# %%
def stability(model, thr, items):
    ious, cons = [], []
    for it in items:
        img = it["img"]
        pert = [np.clip(img.astype(np.float32) * 1.15, 0, 255).astype(np.uint8),
                np.clip(img + np.random.default_rng(0).normal(0, 6, img.shape), 0, 255).astype(np.uint8)]
        outs = []
        for im in [img] + pert:
            r = model.predict(im, imgsz=CFG["IMGSZ"], conf=thr, device=CFG["DEVICE"], verbose=False)[0]
            outs.append(r.boxes.xyxy.cpu().numpy())
        for g in it["gt"]:
            best = []
            for b in outs:
                if len(b) == 0: best.append(None); continue
                i = iou_matrix(b, g[None])[:, 0]; j = int(i.argmax()); best.append(b[j] if i[j] >= 0.5 else None)
            if best[0] is None: continue
            ious.append(iou_matrix(best[0][None], g[None])[0, 0])
            for b in best[1:]:
                cons.append(iou_matrix(best[0][None], b[None])[0, 0] if b is not None else 0.0)
    return dict(TP_mean_IoU=np.mean(ious), TP_IoU_std=np.std(ious), consistency_IoU=np.mean(cons),
                lost_under_perturbation=float(np.mean(np.array(cons) == 0)))

stab = pd.DataFrame([{"model": "YOLO11-n", **stability(yolo, thr_yolo, DS["test"])},
                     {"model": "RT-DETR-L", **stability(detr, thr_detr, DS["test"])}]).set_index("model")
stab.round(4)

# %% [markdown]
# ### 4.3 The NMS dilemma, measured: recall on *clustered* lesions vs. NMS threshold
# A GT lesion is "clustered" when its box overlaps or touches another GT box (gap ≤ 4 px). YOLO is re-run with
# different NMS IoU thresholds; RT-DETR has no NMS (Ultralytics' RT-DETR post-processing is top-k only).

# %%
def clustered_mask(g, gap=4):
    if len(g) < 2: return np.zeros(len(g), bool)
    e = g + np.array([-gap, -gap, gap, gap]); i = iou_matrix(e, e); np.fill_diagonal(i, 0); return i.max(1) > 0

def clustered_recall(preds, thr, items):
    hit = tot = 0
    for (db, ds), it in zip(preds, items):
        cm = clustered_mask(it["gt"]); tot += cm.sum()
        if not cm.any(): continue
        b = np.asarray(db)[np.asarray(ds) >= thr]
        if len(b) == 0: continue
        i = iou_matrix(it["gt"][cm], b); used = set()
        for r in np.argsort(-i.max(1)):           # greedy one-to-one matching
            c = [j for j in np.argsort(-i[r]) if j not in used and i[r, j] >= 0.5]
            if c: used.add(c[0]); hit += 1
    return hit / max(1, tot), int(tot)

rows = []
for t in (0.3, 0.5, 0.7, 0.9):
    p, _ = run_ultralytics(yolo, DS["test"], conf=thr_yolo, iou=t, warmup=0)
    r, n = clustered_recall(p, thr_yolo, DS["test"]); rows.append(dict(detector=f"YOLO11 NMS IoU={t}", clustered_recall=r, n_clustered_gt=n,
                                                                  FP_per_img=operating_point(p, DS["test"], thr_yolo)["FP_per_img"]))
r, n = clustered_recall(pred_test_detr, thr_detr, DS["test"])
rows.append(dict(detector="RT-DETR (no NMS)", clustered_recall=r, n_clustered_gt=n,
                 FP_per_img=operating_point(pred_test_detr, DS["test"], thr_detr)["FP_per_img"]))
r, n = clustered_recall(pred_test_cls, thr_cls, DS["test"])
rows.append(dict(detector="Classical (NMS IoU=0.3)", clustered_recall=r, n_clustered_gt=n,
                 FP_per_img=operating_point(pred_test_cls, DS["test"], thr_cls)["FP_per_img"]))
nms_tab = pd.DataFrame(rows).set_index("detector"); nms_tab.round(3)

# %% [markdown]
# ## 5. Qualitative failure analysis — glare and clustered frames, all three paradigms
# Colour code: **green** = GT, **blue** = true positive, **magenta** = glare-induced FP, **orange** = localisation /
# duplicate FP, **grey** = background FP; thin **cyan** contours = specular-glare mask. Each detector is shown at its
# validation-F1 operating threshold.

# %%
OPS = dict(cls=operating_point(pred_test_cls, DS["test"], thr_cls), yolo=operating_point(pred_test_yolo, DS["test"], thr_yolo),
           detr=operating_point(pred_test_detr, DS["test"], thr_detr))
glare_px = np.array([specular_components(it["img"])[1].sum() for it in DS["test"]])
n_clu = np.array([clustered_mask(it["gt"]).sum() for it in DS["test"]])
pick_clu = list(np.argsort(-n_clu, kind="stable")[:2])
pick_gl = [i for i in np.argsort(-glare_px, kind="stable") if i not in pick_clu][:2]
PICK = pick_clu + pick_gl
COL = dict(tp="#1f77ff", glare="#ff00ff", localisation="#ff8c00", background="#9e9e9e")

def draw(ax, it, per=None, title=""):
    ax.imshow(cv2.cvtColor(it["img"], cv2.COLOR_BGR2RGB))
    _, m = specular_components(it["img"])
    if m.any(): ax.contour(m, levels=[0.5], colors="cyan", linewidths=0.6)
    if per is None:
        for b in it["gt"]: ax.add_patch(mpatches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1.8))
    else:
        for b in it["gt"]: ax.add_patch(mpatches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=1, ls=":"))
        for b, k in zip(per["boxes"], per["kinds"]):
            ax.add_patch(mpatches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=COL[k], lw=1.6))
    ax.set_title(title, fontsize=9); ax.axis("off")

fig, axs = plt.subplots(len(PICK), 4, figsize=(16, 4 * len(PICK)))
for r, i in enumerate(PICK):
    it = DS["test"][i]; tag = "clustered" if i in pick_clu else "heavy glare"
    draw(axs[r, 0], it, None, f"{it['path'].name} ({tag}) — GT: {len(it['gt'])}")
    for c, (k, n) in enumerate([("cls", "HOG/LBP+SVM"), ("yolo", "YOLO11-n"), ("detr", "RT-DETR-L")], start=1):
        per = OPS[k]["per_img"][i]; kinds = pd.Series(per["kinds"]).value_counts().to_dict()
        draw(axs[r, c], it, per, f"{n}: TP={kinds.get('tp', 0)} glareFP={kinds.get('glare', 0)} "
                                 f"locFP={kinds.get('localisation', 0)} bgFP={kinds.get('background', 0)}")
plt.tight_layout(); plt.savefig(OUT / "04_qualitative_comparison.png", dpi=110); plt.show()

# %% [markdown]
# ## 6. Stage 4 — Hand-computed IoU, GIoU and NMS (verified in code)
# Two **raw (pre-NMS)** windows B1, B2 from the sliding-window detector on the test frame below, and the GT ulcer
# B<sub>gt</sub> they fire on. Coordinates are rounded to integer pixels for the hand calculation; the worked solution
# is written out in the markdown cell that follows, and the code cell after it re-computes everything.

# %%
def pick_stage4_boxes(items, clf):
    for it in items:
        if len(it["gt"]) == 0: continue
        B, S, _ = sliding_window_detect(it["img"], clf, score_floor=0.0, return_raw=True)
        if len(B) < 2: continue
        B = np.round(B)
        for gi, g in enumerate(it["gt"]):
            ig = iou_matrix(B, g[None])[:, 0]; cand = np.where(ig >= 0.4)[0]
            if len(cand) < 2: continue
            b1 = cand[np.argmax(S[cand])]
            i12 = iou_matrix(B[b1:b1 + 1], B[cand])[0]
            c2 = cand[(i12 > 0.5) & (i12 < 0.75) & (B[cand] != B[b1]).any(1)]
            if len(c2): b2 = c2[np.argmax(S[c2])]; return it, np.round(g), B[b1], S[b1], B[b2], S[b2]
    return None

it4, Bgt, B1, s1, B2, s2 = pick_stage4_boxes(DS["test"], svm1)
print(f"image: {it4['path'].name}")
print(f"B1  = {B1.astype(int).tolist()}  score = {s1:.4f}")
print(f"B2  = {B2.astype(int).tolist()}  score = {s2:.4f}")
print(f"Bgt = {Bgt.astype(int).tolist()}")
fig, ax = plt.subplots(figsize=(5, 5)); ax.imshow(cv2.cvtColor(it4["img"], cv2.COLOR_BGR2RGB))
for b, c, n in ((Bgt, "lime", "Bgt"), (B1, "blue", "B1"), (B2, "red", "B2")):
    ax.add_patch(mpatches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=1.5)); ax.text(b[0], b[1] - 2, n, color=c)
ax.axis("off"); plt.savefig(OUT / "05_stage4_boxes.png", dpi=110); plt.show()

# %% [markdown]
# STAGE4_HAND_CALCULATION

# %%
def explain_iou_giou(a, b, na="B1", nb="Bgt"):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1); inter = iw * ih
    Aa = (a[2] - a[0]) * (a[3] - a[1]); Ab = (b[2] - b[0]) * (b[3] - b[1]); U = Aa + Ab - inter
    cw, ch = max(a[2], b[2]) - min(a[0], b[0]), max(a[3], b[3]) - min(a[1], b[1]); C = cw * ch
    print(f"area({na}) = {Aa:.0f}, area({nb}) = {Ab:.0f}")
    print(f"intersection = [{ix1:.0f},{iy1:.0f},{ix2:.0f},{iy2:.0f}] -> {iw:.0f} x {ih:.0f} = {inter:.0f}")
    print(f"union = {Aa:.0f} + {Ab:.0f} - {inter:.0f} = {U:.0f}  ->  IoU = {inter:.0f}/{U:.0f} = {inter / U:.4f}")
    print(f"enclosing C = {cw:.0f} x {ch:.0f} = {C:.0f}  ->  GIoU = {inter / U:.4f} - ({C:.0f}-{U:.0f})/{C:.0f} = {inter / U - (C - U) / C:.4f}")
    return inter / U, inter / U - (C - U) / C

print("— code: IoU / GIoU (B1, Bgt) —"); iou_c, giou_c = explain_iou_giou(B1, Bgt)
print(f"torchvision: IoU = {torchvision.ops.box_iou(torch.tensor([B1]), torch.tensor([Bgt])).item():.4f}, "
      f"GIoU = {torchvision.ops.generalized_box_iou(torch.tensor([B1]), torch.tensor([Bgt])).item():.4f}")
print("\n— code: NMS (tau = 0.50) —"); i12, _ = explain_iou_giou(B1, B2, "B1", "B2")
keep_mine = nms_greedy(np.stack([B1, B2]), np.array([s1, s2]), 0.5)
keep_tv = torchvision.ops.nms(torch.tensor(np.stack([B1, B2])), torch.tensor([s1, s2]), 0.5).numpy()
print(f"IoU(B1,B2) = {i12:.4f} {'>' if i12 > 0.5 else '<='} 0.50 -> kept by our NMS: {['B1', 'B2'][keep_mine[0]] if len(keep_mine) == 1 else 'B1 & B2'}"
      f" | torchvision.ops.nms keeps: {[['B1', 'B2'][k] for k in keep_tv]}")
print("IoU(B2, Bgt) =", round(iou_matrix(B2[None], Bgt[None])[0, 0], 4))

def worked_solution_md(B1, B2, Bgt, s1, s2):
    """Step-by-step derivation for *these* coordinates, rendered as markdown (useful if your boxes differ from the example)."""
    def parts(a, b):
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1); I = iw * ih
        Aa = (a[2] - a[0]) * (a[3] - a[1]); Ab = (b[2] - b[0]) * (b[3] - b[1]); U = Aa + Ab - I
        cx1, cy1, cx2, cy2 = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]); C = (cx2 - cx1) * (cy2 - cy1)
        return [int(v) for v in (ix1, iy1, ix2, iy2, iw, ih, I, Aa, Ab, U, cx1, cy1, cx2, cy2, C)]
    b1, b2, g = [list(map(int, x)) for x in (B1, B2, Bgt)]
    ix1, iy1, ix2, iy2, iw, ih, I, A1, Ag, U, cx1, cy1, cx2, cy2, C = parts(b1, g)
    j = parts(b1, b2); i12 = j[6] / j[9]
    winner, loser = ("B1", "B2") if s1 >= s2 else ("B2", "B1")
    return f"""**Boxes** (x1, y1, x2, y2): B1 = {b1} (score {s1:.3f}), B2 = {b2} (score {s2:.3f}), B_gt = {g}

**1. IoU(B1, B_gt)**
* area(B1) = ({b1[2]}−{b1[0]})·({b1[3]}−{b1[1]}) = {A1};  area(B_gt) = ({g[2]}−{g[0]})·({g[3]}−{g[1]}) = {Ag}
* intersection: x ∈ [max({b1[0]},{g[0]}), min({b1[2]},{g[2]})] = [{ix1}, {ix2}], y ∈ [{iy1}, {iy2}] → {iw}·{ih} = **{I}**
* union = {A1} + {Ag} − {I} = **{U}** → **IoU = {I}/{U} = {I / U:.4f}**

**2. GIoU(B1, B_gt)**
* enclosing box C = [{cx1}, {cy1}, {cx2}, {cy2}] → area = {cx2 - cx1}·{cy2 - cy1} = **{C}**
* GIoU = IoU − (|C| − |U|)/|C| = {I / U:.4f} − ({C} − {U})/{C} = {I / U:.4f} − {(C - U) / C:.4f} = **{I / U - (C - U) / C:.4f}**

**3. NMS at τ = 0.50**
* sort by score → {winner} first; {winner} is **kept**.
* IoU(B1, B2): intersection {j[4]}·{j[5]} = {j[6]}, union = {j[7]} + {j[8]} − {j[6]} = {j[9]} → **{i12:.4f}**
* {i12:.4f} {'>' if i12 > 0.5 else '≤'} 0.50 ⇒ {loser} is **{'suppressed' if i12 > 0.5 else 'kept'}**."""

try:
    from IPython.display import Markdown, display; display(Markdown(worked_solution_md(B1, B2, Bgt, s1, s2)))
except ImportError:
    print(worked_solution_md(B1, B2, Bgt, s1, s2))

# %% [markdown]
# ## 7. Quantitative benchmark summary (test split)
# mAP / AP<sub>small</sub> / AP<sub>large</sub>: COCO protocol, all detections (conf ≥ 0.001 / SVM score > −1, max 100 per image).
# FP / image: at each model's validation-F1-optimal threshold, IoU 0.5. FPS: single-image, batch-1, end-to-end
# (pre-processing + inference + NMS / post-processing) on this machine's hardware (printed below).

# %%
hw = torch.cuda.get_device_name(0) if CUDA else (os.environ.get("PROCESSOR_IDENTIFIER") or "CPU")
rows = []
for name, ap, op, fps in [("Classical ML (Sliding Window + HOG/LBP + SVM, after HNM)", ap1, OPS["cls"], fps_cls),
                          ("Deep CNN Detector (YOLO11-n, FPN/PAN)", ap_yolo, OPS["yolo"], fps_yolo),
                          ("Vision Transformer Detector (RT-DETR-L)", ap_detr, OPS["detr"], fps_detr)]:
    rows.append({"Detector Paradigm": name, "mAP@0.50": ap["mAP50"], "mAP@0.50:0.95": ap["mAP50-95"],
                 "AP_small": ap["AP_small"], "AP_medium": ap["AP_medium"], "AP_large": ap["AP_large"],
                 "False Positives / Image": op["FP_per_img"], "glare FPs (total)": op["glare_FP"],
                 "Precision": op["precision"], "Recall": op["recall"], "Inference Speed (FPS)": fps})
bench = pd.DataFrame(rows).set_index("Detector Paradigm")
bench.to_csv(OUT / "benchmark_table.csv")
(OUT / "benchmark_table.md").write_text(bench.round(3).to_markdown())
print(f"hardware: {hw} | image size {CFG['IMGSZ']} | test images {len(DS['test'])} | test ulcers {sum(len(i['gt']) for i in DS['test'])}")
bench.round(3)

# %%
json.dump(dict(bench=bench.reset_index().to_dict("records"), hnm=hnm.reset_index().to_dict("records"),
               conv=conv.reset_index().to_dict("records"), stab=stab.reset_index().to_dict("records"),
               nms=nms_tab.reset_index().to_dict("records"),
               thr=dict(cls=thr_cls, yolo=thr_yolo, detr=thr_detr), hw=hw,
               stage4=dict(img=it4["path"].name, B1=B1.tolist(), B2=B2.tolist(), Bgt=Bgt.tolist(), s1=float(s1), s2=float(s2))),
          open(OUT / "results.json", "w"), indent=1, default=float)
if SAVE_TO_DRIVE:
    shutil.copytree(OUT, DRIVE_OUT, dirs_exist_ok=True); print(f"outputs copied to {DRIVE_OUT}")

# %% [markdown]
# ANALYSIS_SECTION
