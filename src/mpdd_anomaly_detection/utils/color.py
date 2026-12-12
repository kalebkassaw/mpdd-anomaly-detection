import colorsys


def rgb_to_cv2_hsv(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Converts RGB to HSV for use in OpenCV.

    :param rgb: (tuple[int]) red/green/blue values
    :return: (tuple[int, int, int])
    """
    r, g, b = rgb
    r_norm, g_norm, b_norm = r / 255.0, g / 255.0, b / 255.0
    h, s, v = colorsys.rgb_to_hsv(r_norm, g_norm, b_norm)

    h = int(179 * h)
    s = int(255 * s)
    v = int(255 * v)
    return h, s, v
