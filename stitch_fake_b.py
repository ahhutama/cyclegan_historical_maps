"""
stitch_fake_b.py
----------------
Reconstructs CycleGAN fake_B output patches into per-sheet GeoTIFFs
(one GeoTIFF per sheet: sheet2, sheet3, sheet4).

Context:
  - Domain A (input):  Styled synthetic BGT PNGs, tiled into 512x512 patches
  - Domain B (target): Historical Rotterdam 1897 GeoTIFFs (EPSG:3857)
  - fake_B:            CycleGAN-translated patches (BGT stylized as historical map)

Stitching strategy:
  - Stride was 256 during tiling (50% overlap), producing overlapping patches.
  - Only non-overlapping patches are used: keep patches where y % 512 == 0
    AND x % 512 == 0. These form a clean, gapless, non-redundant grid.
  - Patches are placed at their encoded (y, x) pixel origins on a canvas
    matching the original synthetic BGT PNG dimensions.

Georeferencing:
  - The synthetic BGT PNG shares the same geographic bounding box (EPSG:3857)
    as its corresponding historical GeoTIFF per sheet.
  - Geotransform is derived from: historical bbox + synthetic PNG pixel dimensions.
  - Output CRS: EPSG:3857 (WGS 84 / Pseudo-Mercator), same as historical GeoTIFFs.

PRE-REQUISITE:
  - You must have run CycleGAN test.py (inference) on ALL patches:
      - testA  (sheet4): already done in your first run
      - trainA (sheet2 + sheet3): needs a separate inference run
  - See the NOTE at the bottom of this file for the recommended test.py commands.

Output:
  - fake_historical_sheet2.tif
  - fake_historical_sheet3.tif
  - fake_historical_sheet4.tif
"""

import re
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_bounds
from rasterio.crs import CRS
from tqdm import tqdm


# ============================================================
# >>> USER CONFIGURATION -- edit before running
# ============================================================

# Directory where CycleGAN test.py saved the fake_B PNG results.
# Based on your confirmed folder structure, the path pattern is:
#   ./results/{name}/test_{epoch}/images/
# Change the epoch number below to match which checkpoint you want to reconstruct.
EPOCH = 6
RESULTS_DIR = Path(rf"./results/rotterdam1897_cyclegan/test_{EPOCH}/images")                                    # path to testA patches (Sheet 4 only)
# RESULTS_DIR = Path(rf"./results/rotterdam1897_cyclegan_trainA/rotterdam1897_cyclegan/test_{EPOCH}/images")    # path to trainA patches (Sheet 2 + Sheet 3)

# Output directory for reconstructed GeoTIFFs.
OUTPUT_DIR = Path(r"./results/reconstructed")

# Patch size used during tiling (must match tile_patches.py PATCH_SIZE).
PATCH_SIZE = 512

# The suffix CycleGAN appends to output filenames for the translated image.
# With --model test, output files are typically named: {input_stem}_fake.png
# Check your RESULTS_DIR: look for files ending in _fake.png or _fake_B.png
FAKE_SUFFIX = "_fake"

# Per-sheet configuration:
#   synthetic_width, synthetic_height : pixel dimensions of the original synthetic
#                                       BGT PNG that was tiled into trainA/testA.
#   bbox                              : (xmin, ymin, xmax, ymax) in EPSG:3857.
#                                       Taken from gdalinfo of the corresponding
#                                       historical GeoTIFF (same bbox as synthetic PNG).
SHEET_CONFIG = {
    "sheet2": {
        "src_folder":       "trainA",
        "synthetic_width":   7144,
        "synthetic_height": 10874,
        # From gdalinfo_sheet2.txt corner coordinates
        "bbox": (493610.918, 6782005.332, 498540.930, 6789508.438),
    },
    "sheet3": {
        "src_folder":       "trainA",
        "synthetic_width":   7131,
        "synthetic_height": 10870,
        # From gdalinfo_sheet3.txt corner coordinates
        "bbox": (497144.053, 6782712.529, 502064.760, 6790213.509),
    },
    "sheet4": {
        "src_folder":       "testA",
        "synthetic_width":   7057,
        "synthetic_height": 10830,
        # From gdalinfo_sheet4.txt corner coordinates
        "bbox": (500672.609, 6783443.678, 505542.105, 6790916.830),
    },
}

CRS_EPSG = 3857

# ============================================================
# END OF USER CONFIGURATION
# ============================================================


def parse_patch_filename(stem: str, fake_suffix: str):
    """
    Parse sheet name and (y, x) pixel origin from a fake_B patch filename.

    Expected stem format after stripping fake_suffix:
        "{sheet_name}_{y:05d}_{x:05d}"
    Example: "sheet4_00256_00512_fake" -> ("sheet4", 256, 512)

    Returns (sheet_name, y, x) or None if parsing fails.
    """
    if not stem.endswith(fake_suffix):
        return None
    stem_clean = stem[: -len(fake_suffix)]

    match = re.match(r"^(sheet\d+)_(\d{5})_(\d{5})$", stem_clean)
    if not match:
        return None

    sheet = match.group(1)
    y = int(match.group(2))
    x = int(match.group(3))
    return sheet, y, x


def is_non_overlapping(y: int, x: int, patch_size: int) -> bool:
    """
    Returns True only for patches that form a non-overlapping grid.

    With STRIDE=256 and PATCH_SIZE=512, patch origins are at:
        0, 256, 512, 768, 1024, ...
    Keeping only those divisible by PATCH_SIZE (512) gives:
        0, 512, 1024, ...  (no overlap, no gap)
    """
    return (y % patch_size == 0) and (x % patch_size == 0)


def stitch_sheet(
    patches: list,
    canvas_height: int,
    canvas_width: int,
) -> np.ndarray:
    """
    Place non-overlapping patches onto a blank (black) canvas at their
    (y, x) pixel origins. Edge patches are clipped to canvas boundaries.

    Returns: HxWx3 uint8 NumPy array.
    """
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

    for y, x, patch in patches:
        # Clip patch if it extends beyond canvas edge
        y_end = min(y + PATCH_SIZE, canvas_height)
        x_end = min(x + PATCH_SIZE, canvas_width)
        ph = y_end - y   # effective patch height after clipping
        pw = x_end - x   # effective patch width after clipping
        canvas[y:y_end, x:x_end] = patch[:ph, :pw]

    return canvas


def write_geotiff(
    array: np.ndarray,
    output_path: Path,
    bbox: tuple,
    crs_epsg: int,
) -> None:
    """
    Write a HxWx3 uint8 array as a georeferenced GeoTIFF.

    The geotransform is derived from the geographic bounding box (bbox)
    and the pixel dimensions of the array (array.shape). This ensures
    the correct pixel size even though synthetic PNG and historical GeoTIFF
    have slightly different pixel counts despite the same bbox.

    Args:
        array     : HxWx3 uint8 image array
        output_path : destination .tif file path
        bbox      : (xmin, ymin, xmax, ymax) in the target CRS
        crs_epsg  : EPSG code of the target CRS
    """
    height, width = array.shape[:2]
    xmin, ymin, xmax, ymax = bbox

    # Derived pixel size:
    #   pixel_width  = (xmax - xmin) / width
    #   pixel_height = (ymax - ymin) / height  (negative in rasterio convention)
    transform = from_bounds(xmin, ymin, xmax, ymax, width, height)
    crs = CRS.from_epsg(crs_epsg)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype=np.uint8,
        crs=crs,
        transform=transform,
        compress="lzw",    # lossless compression; change to "jpeg" if file size matters
        tiled=True,
        blockxsize=512,
        blockysize=512,
    ) as dst:
        # rasterio expects (band_index, H, W) -> bands are 1-indexed
        for band_idx in range(3):
            dst.write(array[:, :, band_idx], band_idx + 1)

    print(f"  Written: {output_path}")
    print(f"  Size   : {width} x {height} px  |  CRS: EPSG:{crs_epsg}")
    print(f"  Bbox   : {xmin:.3f}, {ymin:.3f}, {xmax:.3f}, {ymax:.3f}")


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Collect all fake_B patches from results folder ---
    all_patch_files = list(RESULTS_DIR.glob(f"*{FAKE_SUFFIX}.png"))
    print(f"\nFound {len(all_patch_files)} total fake_B patches in:\n  {RESULTS_DIR}\n")

    if not all_patch_files:
        print("ERROR: No patches found.")
        print("  - Verify RESULTS_DIR path.")
        print("  - Verify FAKE_SUFFIX matches your CycleGAN output filenames.")
        print("    (Check your results folder: do files end in _fake.png or _fake_B.png?)")
        return

    # --- Step 2: Parse filenames, filter non-overlapping, group by sheet ---
    sheet_patches: dict = {s: [] for s in SHEET_CONFIG}
    count_skipped_parse    = 0
    count_skipped_overlap  = 0
    count_loaded           = 0

    print("Parsing and filtering patches...")
    for patch_path in tqdm(all_patch_files, unit="patch"):
        parsed = parse_patch_filename(patch_path.stem, FAKE_SUFFIX)

        if parsed is None or parsed[0] not in SHEET_CONFIG:
            count_skipped_parse += 1
            continue

        sheet, y, x = parsed

        if not is_non_overlapping(y, x, PATCH_SIZE):
            count_skipped_overlap += 1
            continue

        # Load patch as RGB array
        patch_arr = np.array(Image.open(patch_path).convert("RGB"))
        sheet_patches[sheet].append((y, x, patch_arr))
        count_loaded += 1

    print(f"\nFilter summary:")
    print(f"  Loaded (non-overlapping)  : {count_loaded}")
    print(f"  Skipped (overlap)         : {count_skipped_overlap}")
    print(f"  Skipped (parse / unknown) : {count_skipped_parse}")

    # --- Step 3: Stitch and write one GeoTIFF per sheet ---
    for sheet, patches in sheet_patches.items():
        cfg = SHEET_CONFIG[sheet]
        print(f"\n[{sheet}] {len(patches)} non-overlapping patches to stitch")
        print(f"  Canvas size : {cfg['synthetic_width']} x {cfg['synthetic_height']} px")

        if not patches:
            print(f"  WARNING: No patches found for {sheet}.")
            print(f"  Have you run test.py inference on {cfg['src_folder']} patches?")
            continue

        canvas = stitch_sheet(
            patches,
            canvas_height=cfg["synthetic_height"],
            canvas_width=cfg["synthetic_width"],
        )

        out_path = OUTPUT_DIR / f"epoch{EPOCH}_fake_historical_{sheet}.tif"
        write_geotiff(canvas, out_path, cfg["bbox"], CRS_EPSG)

    print("\n=== Done ===")
    print(f"Output GeoTIFFs written to: {OUTPUT_DIR.resolve()}")
    print("You can now open these in QGIS to verify spatial alignment")
    print("against the original historical GeoTIFFs or a basemap.")


if __name__ == "__main__":
    main()


# ============================================================
# NOTE: Running test.py inference on ALL patches (train + test)
# ============================================================
#
# Your first run only processed testA (sheet4, 610 patches).
# To stitch sheet2 and sheet3 as well, run inference on trainA:
#
#   Step 1 - Run inference on testA (sheet4) -- already done for epoch 30.
#            To run on a different epoch (e.g. epoch 14), change --epoch:
#
#     python test.py \
#       --dataroot ./datasets/rotterdam1897/testA \
#       --name rotterdam1897_cyclegan \
#       --model test --model_suffix _A \
#       --dataset_mode single \
#       --preprocess scale_width \
#       --no_dropout --norm instance --netG resnet_9blocks \
#       --epoch 30 --num_test 9999
#
#   Step 2 - Run inference on trainA (sheet2 + sheet3, 1876 patches):
#
#     python test.py \
#       --dataroot ./datasets/rotterdam1897/trainA \
#       --name rotterdam1897_cyclegan_trainA \
#       --model test --model_suffix _A \
#       --dataset_mode single \
#       --preprocess scale_width \
#       --no_dropout --norm instance --netG resnet_9blocks \
#       --epoch 30 --num_test 9999
#
#   Note: Use a different --name for the trainA run (e.g. rotterdam1897_cyclegan_trainA)
#         so results are saved to:
#           ./results/rotterdam1897_cyclegan_trainA/test_{epoch}/images/
#         Then either update RESULTS_DIR to that folder, or copy all fake patches
#         from both images/ folders into one folder before running this script.
#         so results are saved to a separate folder and do not overwrite testA results.
#         Then update RESULTS_DIR in this script to point to the correct images/ folder
#         for each run, OR merge both images/ folders into one before running this script.
# ============================================================