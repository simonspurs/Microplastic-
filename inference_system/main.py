from io import open_code
import pandas as pd
import os
import numpy as np
import cv2

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from math import sqrt
from loguru import logger
from skimage import io, color, measure, morphology
from skimage.filters import (
    try_all_threshold,
    threshold_otsu,
    threshold_yen,
    gaussian,
    threshold_sauvola,
    threshold_triangle,
    median,
)
from skimage.measure._regionprops import RegionProperties
from skimage.measure._find_contours import find_contours
from skimage.measure._marching_cubes_lewiner import marching_cubes
from scipy.spatial.distance import pdist


def feret_diameter_min(self):
    identity_convex_hull = np.pad(
        self.image_convex, 2, mode="constant", constant_values=0
    )
    if self._ndim == 2:
        coordinates = np.vstack(
            find_contours(identity_convex_hull, 0.5, fully_connected="high")
        )
    elif self._ndim == 3:
        coordinates, _, _, _ = marching_cubes(identity_convex_hull, level=0.5)
    distances = pdist(coordinates * self._spacing, "sqeuclidean")
    # return distance
    return sqrt(np.mean(distances))


setattr(RegionProperties, "feret_diameter_min", property(feret_diameter_min))

threshold_map = {
    "None": None,
    "Yen": threshold_yen,
    "Sauvola": threshold_sauvola,
    "Triangle": threshold_triangle,
    "Otsu": threshold_otsu,
}

filter_map = {
    "None": None,
    "Gaussian": gaussian,
    "Median": median,
}


ROOT = "tmp"
PROPLIST = [
    "Area",
    "equivalent_diameter",  # Added... verify if it works
    "orientation",  # Added, verify if it works. Angle btwn x-axis and major axis.
    "MajorAxisLength",
    "MinorAxisLength",
    "Perimeter",
    "MinIntensity",
    "MeanIntensity",
    "MaxIntensity",
    "feret_diameter_max",
    "feret_diameter_min",
]
os.makedirs(ROOT, exist_ok=True)


def save_region_plot(regions, image, dest):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image)
    i = 1

    for region in regions:
        # draw rectangle around segmented coins
        minr, minc, maxr, maxc = region.bbox
        rect = mpatches.Rectangle(
            (minc, minr),
            maxc - minc,
            maxr - minr,
            fill=False,
            edgecolor="red",
            linewidth=2,
        )
        ax.add_patch(rect)
        plt.text(minc, minr, f"{i}")
        i += 1

    ax.set_axis_off()
    plt.tight_layout()
    image_name = "region_bbox.png"
    path = os.path.join(dest, image_name)
    logger.info(f"Saving the region bboc image to {path}")
    plt.savefig(path)


def save_img(root: str, img: np.ndarray, prefix="thresh", ext: str = "tif"):
    filename = f"{prefix}.{ext}"
    dest_folder = os.path.join(ROOT, root)
    path = os.path.join(dest_folder, filename)
    logger.info(f"Writing the image to {path}")
    cv2.imwrite(filename=path, img=img)
    logger.debug(os.listdir(path=dest_folder))


def custom_features(region_data):
    max_feret = region_data["feret_diameter_max"]
    min_feret = region_data["feret_diameter_min"] or 1
    area = region_data["Area"]

    ratio_feret = max_feret / min_feret
    product_feret_area = (max_feret * min_feret) / area
    region_data["ration_feret"] = ratio_feret
    region_data["product_feret_area"] = product_feret_area
    return region_data


def regions_to_df(regions, config: dict, **kwargs):
    pixels_to_um = config.get("pixels_to_um", 5.03)
    grain_number = 1
    datas = []
    for region_props in regions:
        region_data = {"grain_number": grain_number, "label": ""}
        for i, prop in enumerate(PROPLIST):
            if prop == "Area":
                to_print = (
                    region_props[prop] * pixels_to_um**2
                )  # Convert pixel square to um square
            elif prop == "orientation":
                to_print = (
                    region_props[prop] * 57.2958
                )  # Convert to degrees from radians
            elif prop.find("Intensity") < 0:  # Any prop without Intensity in its name
                to_print = region_props[prop] * pixels_to_um
            else:
                to_print = region_props[
                    prop
                ]  # Reamining props, basically the ones with Intensity in its name

            region_data[prop] = to_print

        region_data = custom_features(region_data)
        grain_number += 1
        datas.append(region_data)
    df = pd.DataFrame(datas)
    return df


def apply_filtering(img, config):
    filter_name: str = config.get("filter_func", "Gaussian")
    filter_func = filter_map.get(filter_name, gaussian)
    logger.info(f"Applying filtering {filter_func.__name__}")
    # ret, thresh_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    filter_img = filter_func(image=img)
    return filter_img


def apply_thresholding(img, config):
    thresh_name: str = config.get("threshold_func", "Sauvola")
    thresh_func = threshold_map.get(thresh_name, threshold_sauvola)
    logger.info(f"Applying thresholding {thresh_func.__name__}")
    # ret, thresh_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ret = thresh_func(image=img)
    thresh_img = np.asarray(img < ret, np.uint8)
    thresh_img = thresh_img * 255
    return thresh_img


def apply_opening(
    thresh_img: np.ndarray,
    config: dict,
) -> np.ndarray:
    opening_kernel_size: int = config.get("opening", {}).get("kernel_size", 3)
    opening_iteration: int = config.get("opening", {}).get("iteration", 2)
    kernel = np.ones((opening_kernel_size, opening_kernel_size), np.uint8)
    opening = cv2.morphologyEx(
        thresh_img, cv2.MORPH_OPEN, kernel, iterations=opening_iteration
    )
    opening = opening.astype(np.uint8)
    return opening


def get_sure_bg(
    open_img: np.ndarray,
    config: dict,
) -> np.ndarray:

    dilate_kernel_size: int = config.get("dilate", {}).get("kernel_size", 3)
    dilate_iteration: int = config.get("dilate", {}).get("iteration", 5)
    kernel = np.ones((dilate_kernel_size, dilate_kernel_size), np.uint8)
    sure_bg = cv2.dilate(open_img, kernel, iterations=dilate_iteration)
    return sure_bg


def get_sure_fg(open_img: np.ndarray, config: dict) -> np.ndarray:
    mask_size = config.get("distance_mask_size", 3)
    dist_transform = cv2.distanceTransform(open_img, cv2.DIST_L2, mask_size)
    _, sure_fg = cv2.threshold(dist_transform, 0.2 * dist_transform.max(), 255, 0)
    # ret3 = threshold_yen(image=dist_transform)
    # print(ret3)
    # sure_fg = np.asarray(dist_transform > ret3, np.uint8)
    sure_fg = np.uint8(sure_fg)
    return sure_fg


def process_image(image: np.ndarray, filename: str, config: dict) -> list:
    logger.info(f"Procesing file {filename}")
    img = color.rgb2gray(image)
    thresh_img = apply_thresholding(img, config=config)
    save_img(root=filename, img=thresh_img, prefix="thresh")

    # opening
    open_img = apply_opening(thresh_img, config=config)
    save_img(root=filename, img=open_img, prefix="opening")
    # sure bg
    sure_bg = get_sure_bg(open_img, config=config)
    save_img(root=filename, img=sure_bg, prefix="sure_bg")

    # SURE FG
    sure_fg = get_sure_fg(open_img, config=config)
    save_img(root=filename, img=sure_fg, prefix="sure_fg")

    # UNKNOWN
    unknown = cv2.subtract(sure_bg, sure_fg)
    ## we do not know about those white pixels

    _, markers = cv2.connectedComponents(sure_bg)
    markers = markers + 10
    markers[unknown == 255] = 0

    # Using Watershed
    markers = cv2.watershed(image, markers)
    # The boundary region will be marked -1
    # https://docs.opencv.org/3.3.1/d7/d1b/group__imgproc__misc.html#ga3267243e4d3f95165d55a618c65ac6e1
    img2 = color.label2rgb(markers, bg_label=0)
    markers = morphology.remove_small_objects(markers)
    labels = measure.label(markers)

    logger.info(labels)

    save_img(root=filename, img=img2, prefix="watershed", ext="png")

    # regions = measure.regionprops(markers, intensity_image=image)
    regions = measure.regionprops(labels, intensity_image=image)

    logger.info(f"Number of regions found {len(regions)}")
    return regions


def classify_regions(df: pd.DataFrame) -> pd.DataFrame:
    """
    assigns the `label` to the regions based on the custom logic

    for each individual region,
        if ration_feret > 2.0 or product_feret_area > 4.0, then the object is classified as a fiber.
    """
    if df.empty:
        return df
    for idx, row in df.iterrows():
        if row["ration_feret"] > 2.0 or row["product_feret_area"] > 4.0:
            df.at[idx, "label"] = "fiber"
    return df


if __name__ == "__main__":
    filename = (
        "/Users/felladog/Desktop/workspace/air_work/Quant/data/Phortse 2 (0-5_/1.tif"
    )

    # Initial configuration
    config = {
        "pixels_to_um": 5.03,
        "threshold_func": "Sauvola",
        "filter_func": "Gaussian",
        "opening": {"no_opening": False, "kernel_size": 3, "iteration": 2},
        "dilate": {"kernel_size": 3, "iteration": 5},
        "distance_mask_size": 3,  # 3 or 5 or 0
    }
    img_name = filename.split("/")[-1]
    img_name = img_name.replace(".", "_")
    img_folder = os.path.join(ROOT, img_name)
    os.makedirs(img_folder, exist_ok=True)
    img = cv2.imread(filename)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img is None:
        logger.error("Failed to read the image")
        exit()
    regions = process_image(img, filename=img_name, config=config)

    save_region_plot(regions=regions, image=img, dest=img_folder)

    df = regions_to_df(regions, config=config)
    csv_dest = os.path.join(img_folder, "data.csv")
    logger.info(f"writing the regions df to {csv_dest}")
    df.to_csv(csv_dest, index=False)
