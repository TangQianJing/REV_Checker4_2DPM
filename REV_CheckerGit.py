# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 14:14:51 2026

@author: Tang
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# =========================
# USER SETTINGS
# =========================
image_path = r"your/file/here.tif"   # change file name if needed

PORE_VALUE = 255   # set to 255 if white = pore, set to 0 if black = pore

# Window sizes to test (square windows)
# You can define them manually, or generate them automatically
n_window_sizes = 25          # number of different square sizes
min_window_size = 10         # minimum square size in pixels
max_window_fraction = 1.0    # largest window size as a fraction of min(image_height, image_width)

# Number of random samples per window size
samples_per_size = 100

# Whether to avoid duplicate top-left locations for the same window size
avoid_duplicate_locations = True

# Random seed for reproducibility
random_seed = 42


# =========================
# LOAD IMAGE
# =========================
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image not found:\n{image_path}")

img = Image.open(image_path).convert("L")   # grayscale
img_array = np.array(img)

height, width = img_array.shape
print(f"Image size: height = {height}, width = {width}")

# Check if image is binary-like
unique_vals = np.unique(img_array)
print(f"Unique pixel values in image: {unique_vals}")

if PORE_VALUE not in unique_vals:
    raise ValueError(
        f"PORE_VALUE = {PORE_VALUE} not found in the image.\n"
        f"Available values are: {unique_vals}"
    )

# Binary pore mask: 1 = pore, 0 = solid
pore_mask = (img_array == PORE_VALUE).astype(np.uint8)

# Global porosity
global_porosity = pore_mask.mean()
print(f"Global porosity = {global_porosity:.6f}")


# =========================
# DEFINE WINDOW SIZES
# =========================
max_window_size = int(min(height, width) * max_window_fraction)
if max_window_size <= min_window_size:
    raise ValueError("max_window_size must be larger than min_window_size.")

window_sizes = np.unique(
    np.linspace(min_window_size, max_window_size, n_window_sizes, dtype=int)
)

print(f"Window sizes to test: {window_sizes}")


# =========================
# RANDOM SAMPLING FUNCTION
# =========================
def sample_random_windows_porosity(mask, window_size, n_samples, rng, avoid_duplicates=True):
    """
    Randomly sample square windows and compute porosity for each.
    
    Parameters
    ----------
    mask : 2D numpy array
        Binary pore mask, 1 = pore, 0 = solid
    window_size : int
        Side length of square window
    n_samples : int
        Number of random samples
    rng : numpy random generator
        Random number generator
    avoid_duplicates : bool
        Whether to avoid repeated top-left coordinates
    
    Returns
    -------
    porosities : list of float
        Porosity for each sampled window
    coords : list of tuple
        Top-left coordinates (row, col) of sampled windows
    """
    h, w = mask.shape

    if window_size > h or window_size > w:
        raise ValueError("Window size exceeds image dimensions.")

    max_row = h - window_size
    max_col = w - window_size

    total_possible = (max_row + 1) * (max_col + 1)

    if avoid_duplicates:
        n_samples = min(n_samples, total_possible)

    porosities = []
    coords = []

    used = set()

    attempts = 0
    max_attempts = max(n_samples * 20, 1000)

    while len(porosities) < n_samples and attempts < max_attempts:
        r = rng.integers(0, max_row + 1)
        c = rng.integers(0, max_col + 1)

        if avoid_duplicates and (r, c) in used:
            attempts += 1
            continue

        used.add((r, c))

        window = mask[r:r + window_size, c:c + window_size]
        porosity = window.mean()

        porosities.append(porosity)
        coords.append((r, c))
        attempts += 1

    return porosities, coords


# =========================
# RUN REV TEST
# =========================
rng = np.random.default_rng(random_seed)

all_window_sizes = []
all_porosities = []
all_coords = []

stats = []

for ws in window_sizes:
    porosities, coords = sample_random_windows_porosity(
        pore_mask,
        window_size=ws,
        n_samples=samples_per_size,
        rng=rng,
        avoid_duplicates=avoid_duplicate_locations
    )

    all_window_sizes.extend([ws] * len(porosities))
    all_porosities.extend(porosities)
    all_coords.extend(coords)

    mean_poro = np.mean(porosities)
    std_poro = np.std(porosities)
    cov_poro = std_poro / mean_poro if mean_poro > 0 else np.nan

    stats.append({
        "window_size": ws,
        "n_samples": len(porosities),
        "mean_porosity": mean_poro,
        "std_porosity": std_poro,
        "cov_porosity": cov_poro
    })

# Convert to arrays for easier plotting
all_window_sizes = np.array(all_window_sizes)
all_porosities = np.array(all_porosities)

mean_sizes = np.array([d["window_size"] for d in stats])
mean_porosities = np.array([d["mean_porosity"] for d in stats])
std_porosities = np.array([d["std_porosity"] for d in stats])
cov_porosities = np.array([d["cov_porosity"] for d in stats])


# =========================
# PLOT 1: ALL SAMPLES
# =========================
plt.figure(figsize=(8, 6))
plt.scatter(all_window_sizes, all_porosities, s=12, alpha=0.35)
plt.axhline(global_porosity, linestyle="--", linewidth=1.5, label=f"Global porosity = {global_porosity:.4f}")
plt.xlabel("Window size (pixels)")
plt.ylabel("Porosity")
plt.title("Porosity vs. sampling window size")
plt.legend()
plt.tight_layout()
plt.show()


# =========================
# PLOT 2: MEAN ± STD
# =========================
plt.figure(figsize=(8, 6))
plt.errorbar(mean_sizes, mean_porosities, yerr=std_porosities, fmt='o-', capsize=4)
plt.axhline(global_porosity, linestyle="--", linewidth=1.5, label=f"Global porosity = {global_porosity:.4f}")
plt.xlabel("Window size (pixels)")
plt.ylabel("Porosity")
plt.title("Mean porosity ± std vs. window size")
plt.legend()
plt.tight_layout()
plt.show()


# =========================
# PLOT 3: Coefficient of variation
# =========================
plt.figure(figsize=(8, 6))
plt.plot(mean_sizes, cov_porosities, 'o-')
plt.xlabel("Window size (pixels)")
plt.ylabel("Coefficient of variation (std / mean)")
plt.title("Porosity variability vs. window size")
plt.tight_layout()
plt.show()


# =========================
# PRINT SUMMARY
# =========================
print("\nSummary statistics:")
print(f"{'Window':>10} {'Samples':>10} {'Mean phi':>12} {'Std phi':>12} {'COV':>12}")
for d in stats:
    print(
        f"{d['window_size']:>10d} "
        f"{d['n_samples']:>10d} "
        f"{d['mean_porosity']:>12.6f} "
        f"{d['std_porosity']:>12.6f} "
        f"{d['cov_porosity']:>12.6f}"
    )