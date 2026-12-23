import numpy as np


def define_anatomical_regions(disc_center: tuple, fovea_center: tuple):
    """
    Define the four quadrants based on the line from optic disc to fovea (horizontal axis)
    and a perpendicular line through the disc (vertical axis).
    Returns a function that maps a pixel coordinate (x, y) to a region label.
    """
    if disc_center is None or fovea_center is None:
        # Fallback: use image center as disc and assume horizontal/vertical axes
        return lambda x, y: "unknown"

    dx, dy = disc_center
    fx, fy = fovea_center

    # Vector from disc to fovea (points temporal)
    vec_temporal = np.array([fx - dx, fy - dy], dtype=float)
    norm = np.linalg.norm(vec_temporal)
    if norm == 0:
        # Fovea same as disc? fallback
        return lambda x, y: "unknown"
    vec_temporal /= norm  # unit vector temporal

    # Perpendicular vector (superior direction, assuming right-hand coordinate system)
    vec_superior = np.array([-vec_temporal[1], vec_temporal[0]])

    def get_region(x, y):
        # Vector from disc to point
        vec_point = np.array([x - dx, y - dy])
        # Project onto temporal/superior axes
        temporal_comp = np.dot(vec_point, vec_temporal)
        superior_comp = np.dot(vec_point, vec_superior)

        if temporal_comp >= 0 and superior_comp >= 0:
            return "superior-temporal"
        elif temporal_comp >= 0 and superior_comp < 0:
            return "inferior-temporal"
        elif temporal_comp < 0 and superior_comp >= 0:
            return "superior-nasal"
        else:
            return "inferior-nasal"

    return get_region