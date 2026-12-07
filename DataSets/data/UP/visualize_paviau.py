import os, numpy as np, scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.gridspec import GridSpec

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
HSI_PATH = os.path.join(DATA_DIR, "PaviaU.mat")
GT_PATH  = os.path.join(DATA_DIR, "PaviaU_gt.mat")

CLASS_NAMES = [
    "Background", "Asphalt", "Meadows", "Gravel", "Trees",
    "Painted metal sheets", "Bare Soil", "Bitumen",
    "Self-Blocking Bricks", "Shadows"
]
COLORS = [
    "#000000","#E63946","#57CC99","#F4A261","#2A9D8F",
    "#E9C46A","#A8763E","#9B5DE5","#F15BB5","#00BBF9"
]

def load():
    hm = sio.loadmat(HSI_PATH)
    hk = [k for k in hm if not k.startswith("_")][0]
    hsi = hm[hk].astype("float32")
    gm = sio.loadmat(GT_PATH)
    gk = [k for k in gm if not k.startswith("_")][0]
    gt = gm[gk].astype("int32")
    print("HSI:", hsi.shape, "  GT:", gt.shape)
    return hsi, gt

def norm(b): return (b - b.min()) / (b.max() - b.min() + 1e-8)

def make_rgb(hsi, r=55, g=35, b=15):
    return np.stack([norm(hsi[:,:,r]), norm(hsi[:,:,g]), norm(hsi[:,:,b])], axis=-1)

def get_cmap():
    cm = ListedColormap(COLORS[:10])
    nm = BoundaryNorm(np.arange(-0.5, 10, 1), cm.N)
    return cm, nm

def hex2rgb(h):
    return tuple(int(h[i:i+2], 16) / 255 for i in (1, 3, 5))

def save(fig, name):
    out = os.path.join(DATA_DIR, name)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0D1117")
    print("Saved:", out)

def summary(hsi, gt):
    H, W, B = hsi.shape
    tot = int((gt > 0).sum())
    print("\n=== Pavia University Dataset ===")
    print("HSI shape:", H, "x", W, "x", B)
    print("DN range:", round(float(hsi.min()),1), "to", round(float(hsi.max()),1))
    for i in range(1, 10):
        n = int((gt == i).sum())
        print(" ", i, CLASS_NAMES[i].ljust(26), str(n).rjust(8), " ", round(100*n/tot, 1), "%")

# ── Figure 1: Overview ───────────────────────────────────────────────────
def fig_overview(hsi, gt):
    cm, nm = get_cmap()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor="#0D1117")
    fig.suptitle("Pavia University - Hyperspectral Dataset Overview",
                 color="white", fontsize=16, fontweight="bold", y=0.97)
    axes[0].imshow(make_rgb(hsi))
    axes[0].set_title("False-Colour RGB  (B55-B35-B15)", color="white", fontsize=12)
    axes[0].axis("off")
    axes[1].imshow(gt, cmap=cm, norm=nm, interpolation="nearest")
    axes[1].set_title("Ground Truth Labels", color="white", fontsize=12)
    axes[1].axis("off")
    ps = [mpatches.Patch(color=COLORS[i], label=str(i)+". "+CLASS_NAMES[i]) for i in range(1, 10)]
    axes[1].legend(handles=ps, loc="lower right", fontsize=7.5,
                   facecolor="#1C2333", labelcolor="white", edgecolor="#444")
    for a in axes: a.set_facecolor("#0D1117")
    plt.tight_layout()
    save(fig, "01_overview.png"); plt.show()

# ── Figure 2: Band Gallery ───────────────────────────────────────────────
def fig_band_gallery(hsi):
    n = hsi.shape[2]
    idx = np.linspace(0, n-1, 12, dtype=int)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), facecolor="#0D1117")
    fig.suptitle("Band Gallery (12 representative bands)",
                 color="white", fontsize=15, fontweight="bold")
    for ax, bi in zip(axes.flat, idx):
        ax.imshow(norm(hsi[:, :, bi]), cmap="magma")
        ax.set_title("Band "+str(bi+1), color="#AAAAAA", fontsize=9)
        ax.axis("off"); ax.set_facecolor("#0D1117")
    plt.tight_layout()
    save(fig, "02_band_gallery.png"); plt.show()

# ── Figure 3: Spectral Signatures ────────────────────────────────────────
def fig_spectral(hsi, gt):
    wl = np.linspace(430, 860, hsi.shape[2])
    fig, ax = plt.subplots(figsize=(14, 6), facecolor="#0D1117")
    ax.set_facecolor("#0D1117")
    fig.suptitle("Mean Spectral Signatures per Class",
                 color="white", fontsize=15, fontweight="bold")
    for c in range(1, 10):
        m = gt == c
        if not m.any(): continue
        ax.plot(wl, hsi[m].mean(0), color=COLORS[c], label=CLASS_NAMES[c], lw=1.8, alpha=0.9)
    ax.set_xlabel("Wavelength (nm)", color="white", fontsize=11)
    ax.set_ylabel("Reflectance (DN)", color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444444")
    ax.grid(True, ls="--", alpha=0.2, color="white")
    ax.legend(fontsize=8.5, facecolor="#1C2333", labelcolor="white", edgecolor="#444")
    plt.tight_layout()
    save(fig, "03_spectral_signatures.png"); plt.show()

# ── Figure 4: Class Distribution ─────────────────────────────────────────
def fig_distribution(gt):
    vals = [int((gt == i).sum()) for i in range(1, 10)]
    fig, ax = plt.subplots(figsize=(12, 5), facecolor="#0D1117")
    ax.set_facecolor("#0D1117")
    fig.suptitle("Class Distribution - Pixel Count", color="white", fontsize=14, fontweight="bold")
    bars = ax.bar(CLASS_NAMES[1:], vals, color=COLORS[1:], edgecolor="#222")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+200,
                "{:,}".format(v), ha="center", va="bottom", color="white", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Number of Pixels", color="white", fontsize=11)
    ax.set_xlabel("Land-Cover Class", color="white", fontsize=11)
    ax.tick_params(axis="x", colors="white", rotation=20, labelsize=9)
    ax.tick_params(axis="y", colors="white")
    ax.spines[:].set_color("#444444")
    ax.grid(axis="y", ls="--", alpha=0.2, color="white")
    plt.tight_layout()
    save(fig, "04_class_distribution.png"); plt.show()

# ── Figure 5: Class Masks ────────────────────────────────────────────────
def fig_masks(gt):
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), facecolor="#0D1117")
    fig.suptitle("Spatial Distribution of Each Land-Cover Class",
                 color="white", fontsize=14, fontweight="bold")
    for ax, c in zip(axes.flat, range(1, 10)):
        mask = (gt == c).astype("float32")
        ax.imshow(mask, cmap="Greys_r", vmin=0, vmax=1)
        rgba = np.zeros((*gt.shape, 4), dtype="float32")
        r, g, b = hex2rgb(COLORS[c])
        rgba[gt == c] = [r, g, b, 0.9]
        ax.imshow(rgba)
        cnt = int(mask.sum())
        ax.set_title(str(c)+". "+CLASS_NAMES[c]+"\n("+"{:,}".format(cnt)+" px)",
                     color="white", fontsize=9)
        ax.axis("off"); ax.set_facecolor("#0D1117")
    plt.tight_layout()
    save(fig, "05_class_masks.png"); plt.show()

# ── Figure 6: Dashboard ──────────────────────────────────────────────────
def fig_dashboard(hsi, gt):
    cm, nm = get_cmap()
    wl = np.linspace(430, 860, hsi.shape[2])
    fig = plt.figure(figsize=(20, 12), facecolor="#0D1117")
    fig.suptitle("PaviaU Hyperspectral Dataset  -  Visual Dashboard",
                 color="white", fontsize=18, fontweight="bold", y=0.98)
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    a0 = fig.add_subplot(gs[0, 0])
    a0.imshow(make_rgb(hsi)); a0.set_title("False-Colour RGB", color="white", fontsize=10)
    a0.axis("off"); a0.set_facecolor("#0D1117")

    a1 = fig.add_subplot(gs[0, 1])
    a1.imshow(gt, cmap=cm, norm=nm, interpolation="nearest")
    a1.set_title("Ground Truth", color="white", fontsize=10); a1.axis("off")
    ps = [mpatches.Patch(color=COLORS[i], label=str(i)+". "+CLASS_NAMES[i]) for i in range(1, 10)]
    a1.legend(handles=ps, loc="lower right", fontsize=6, facecolor="#1C2333",
              labelcolor="white", edgecolor="#444"); a1.set_facecolor("#0D1117")

    a2 = fig.add_subplot(gs[0, 2])
    a2.imshow(norm(hsi[:, :, 50]), cmap="magma")
    a2.set_title("Band 51 (single band)", color="white", fontsize=10)
    a2.axis("off"); a2.set_facecolor("#0D1117")

    a3 = fig.add_subplot(gs[1, 0:2]); a3.set_facecolor("#0D1117")
    for c in range(1, 10):
        m = gt == c
        if not m.any(): continue
        a3.plot(wl, hsi[m].mean(0), color=COLORS[c], label=CLASS_NAMES[c], lw=1.6)
    a3.set_xlabel("Wavelength (nm)", color="white"); a3.set_ylabel("Reflectance (DN)", color="white")
    a3.set_title("Mean Spectral Signatures", color="white")
    a3.tick_params(colors="white", labelsize=8); a3.spines[:].set_color("#444444")
    a3.grid(True, ls="--", alpha=0.2, color="white")
    a3.legend(fontsize=7, facecolor="#1C2333", labelcolor="white", edgecolor="#444", ncol=2)

    a4 = fig.add_subplot(gs[1, 2]); a4.set_facecolor("#0D1117")
    vals = [int((gt == i).sum()) for i in range(1, 10)]
    a4.barh(CLASS_NAMES[1:][::-1], vals[::-1], color=COLORS[1:][::-1], edgecolor="#222")
    a4.set_xlabel("Pixel Count", color="white"); a4.set_title("Class Distribution", color="white")
    a4.tick_params(colors="white", labelsize=8); a4.spines[:].set_color("#444444")
    a4.grid(axis="x", ls="--", alpha=0.2, color="white")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, "06_dashboard.png"); plt.show()

# ── Main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    hsi, gt = load()
    summary(hsi, gt)
    print("[1/6] Overview ...")
    fig_overview(hsi, gt)
    print("[2/6] Band gallery ...")
    fig_band_gallery(hsi)
    print("[3/6] Spectral signatures ...")
    fig_spectral(hsi, gt)
    print("[4/6] Class distribution ...")
    fig_distribution(gt)
    print("[5/6] Class masks ...")
    fig_masks(gt)
    print("[6/6] Dashboard ...")
    fig_dashboard(hsi, gt)
    print("\nAll done! PNGs saved in:", DATA_DIR)
