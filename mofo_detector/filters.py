import cv2
import numpy as np

from mofo_detector.color_masks import remover_cores_marrons_chocolate
from mofo_detector.texture import calcular_textura_local


def filtrar_componentes_mofo(mascara_mofo, mascara_alimento, config):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara_mofo,
        connectivity=8
    )

    saida = np.zeros_like(mascara_mofo)

    area_alimento = max(np.count_nonzero(mascara_alimento), 1)
    area_max = int(area_alimento * config.area_max_frac_alimento)

    for i in range(1, num_labels):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area < config.area_min_componente:
            continue

        if area > area_max:
            continue

        menor_lado = max(1, min(w, h))
        maior_lado = max(w, h)
        alongamento = maior_lado / menor_lado

        if alongamento > 10 and area > 350:
            continue

        saida[labels == i] = 255

    return saida


def filtrar_falsos_positivos_artificiais(imagem_bgr, mascara_mofo):
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)
    textura = calcular_textura_local(cinza)

    marrom_chocolate = remover_cores_marrons_chocolate(hsv)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara_mofo,
        connectivity=8
    )

    saida = np.zeros_like(mascara_mofo)

    for i in range(1, num_labels):
        componente = (labels == i).astype(np.uint8) * 255
        area = stats[i, cv2.CC_STAT_AREA]

        pixels_hsv = hsv[componente > 0]
        pixels_textura = textura[componente > 0]
        pixels_marrom = marrom_chocolate[componente > 0]

        if len(pixels_hsv) == 0:
            continue

        h_medio = float(np.mean(pixels_hsv[:, 0]))
        s_medio = float(np.mean(pixels_hsv[:, 1]))
        v_medio = float(np.mean(pixels_hsv[:, 2]))
        textura_media = float(np.mean(pixels_textura))
        frac_marrom = float(np.mean(pixels_marrom > 0))

        eh_verde_azul_mofo = (
            (35 <= h_medio <= 115 and s_medio >= 10) or
            (75 <= h_medio <= 155 and s_medio >= 8)
        )

        if eh_verde_azul_mofo and frac_marrom < 0.40:
            saida[componente > 0] = 255
            continue

        if frac_marrom > 0.55:
            continue

        if area < 1000 and s_medio > 105 and v_medio > 140:
            continue

        if area < 1000 and s_medio < 30 and v_medio > 180 and textura_media < 22:
            continue

        saida[componente > 0] = 255

    return saida
