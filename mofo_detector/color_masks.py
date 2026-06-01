import cv2
import numpy as np


def remover_cores_normais_frutas(hsv):
    vermelho_laranja_1 = cv2.inRange(
        hsv,
        np.array([0, 45, 70]),
        np.array([35, 255, 255])
    )

    vermelho_2 = cv2.inRange(
        hsv,
        np.array([160, 45, 70]),
        np.array([180, 255, 255])
    )

    return cv2.bitwise_or(vermelho_laranja_1, vermelho_2)
