import cv2
import numpy as np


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
