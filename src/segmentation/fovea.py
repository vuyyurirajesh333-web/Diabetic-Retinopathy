import cv2
import numpy as np


def locate_fovea(img_bgr: np.ndarray, disc_center: tuple, disc_radius: int) -> tuple:
    """
    Approximate fovea location as a dark region temporal to the optic disc.
    For simplicity, we assume temporal is to the left of the disc.
    This should be replaced with a real detector later.
    """
    if disc_center is None:
        return None

    cx, cy = disc_center
    # Fovea is typically 2.5 disc diameters temporal (left for right eye, right for left eye)
    # We'll assume temporal is left (common in many datasets).
    fovea_x = cx - int(2.5 * disc_radius)
    fovea_y = cy  # roughly same horizontal level

    # Refine: look for darkest region around that location
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    search_radius = disc_radius
    roi = gray[max(0, fovea_y - search_radius): fovea_y + search_radius,
               max(0, fovea_x - search_radius): fovea_x + search_radius]
    if roi.size == 0:
        return (fovea_x, fovea_y)

    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(roi)
    return (fovea_x - search_radius + min_loc[0], fovea_y - search_radius + min_loc[1])