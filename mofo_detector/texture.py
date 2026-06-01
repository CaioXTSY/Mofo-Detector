import cv2
import numpy as np


def calcular_textura_local(imagem_cinza):
    imagem_float = imagem_cinza.astype(np.float32)

    media = cv2.GaussianBlur(imagem_float, (9, 9), 0)
    media_quad = cv2.GaussianBlur(imagem_float ** 2, (9, 9), 0)

    variancia = media_quad - media ** 2
    variancia = np.maximum(variancia, 0)

    desvio = np.sqrt(variancia)

    textura = cv2.normalize(
        desvio,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return textura.astype(np.uint8)
