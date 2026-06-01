import cv2
import numpy as np

from mofo_detector.color_masks import remover_cores_normais_frutas
from mofo_detector.filters import filtrar_componentes_mofo
from mofo_detector.morphology import aplicar_morfologia
from mofo_detector.texture import calcular_textura_local


def criar_mascara_mofo(imagem_bgr, mascara_alimento):
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)

    textura = calcular_textura_local(cinza)

    verde = cv2.inRange(
        hsv,
        np.array([38, 18, 25]),
        np.array([108, 255, 255])
    )

    azul = cv2.inRange(
        hsv,
        np.array([78, 10, 30]),
        np.array([155, 255, 255])
    )

    cinza_frio = cv2.inRange(
        hsv,
        np.array([70, 0, 50]),
        np.array([155, 95, 255])
    )

    textura_media = cv2.inRange(textura, 8, 255)
    cinza_frio_texturizado = cv2.bitwise_and(cinza_frio, textura_media)

    mascara = cv2.bitwise_or(verde, azul)
    mascara = cv2.bitwise_or(mascara, cinza_frio_texturizado)

    cores_quentes = remover_cores_normais_frutas(hsv)

    mascara = cv2.bitwise_and(mascara, cv2.bitwise_not(cores_quentes))
    mascara = cv2.bitwise_and(mascara, mascara, mask=mascara_alimento)

    mascara = aplicar_morfologia(
        mascara,
        tamanho_kernel=3,
        abrir=False,
        fechar=True
    )

    return mascara


def segmentar_mofo(imagem_bgr, mascara_alimento, config):
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)
    textura = calcular_textura_local(cinza)

    mascara_candidata = criar_mascara_mofo(
        imagem_bgr,
        mascara_alimento
    )

    mascara_mofo = filtrar_componentes_mofo(
        mascara_candidata,
        mascara_alimento,
        config
    )

    mascara_mofo = aplicar_morfologia(
        mascara_mofo,
        tamanho_kernel=config.kernel_mofo,
        abrir=False,
        fechar=True
    )

    return mascara_mofo, textura, mascara_candidata
