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


def remover_cores_marrons_chocolate(hsv):
    marrom_1 = cv2.inRange(
        hsv,
        np.array([5, 25, 20]),
        np.array([30, 255, 190])
    )

    marrom_2 = cv2.inRange(
        hsv,
        np.array([0, 20, 15]),
        np.array([22, 255, 150])
    )

    chocolate_escuro = cv2.inRange(
        hsv,
        np.array([0, 10, 0]),
        np.array([35, 255, 115])
    )

    marrom = cv2.bitwise_or(marrom_1, marrom_2)
    marrom = cv2.bitwise_or(marrom, chocolate_escuro)

    return marrom
