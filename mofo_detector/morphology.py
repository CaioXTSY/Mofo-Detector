import cv2
import numpy as np


def kernel_elipse(tamanho):
    tamanho = int(tamanho)

    if tamanho % 2 == 0:
        tamanho += 1

    tamanho = max(tamanho, 3)

    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (tamanho, tamanho)
    )


def aplicar_morfologia(mascara, tamanho_kernel=5, abrir=True, fechar=True):
    kernel = kernel_elipse(tamanho_kernel)
    saida = mascara.copy()

    if abrir:
        saida = cv2.morphologyEx(saida, cv2.MORPH_OPEN, kernel)

    if fechar:
        saida = cv2.morphologyEx(saida, cv2.MORPH_CLOSE, kernel)

    return saida


def preencher_buracos(mascara):
    fundo = np.where(mascara == 0, 255, 0).astype(np.uint8)
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(
        fundo,
        connectivity=8
    )

    preenchida = mascara.copy()

    for i in range(1, num_labels):
        componente = labels == i
        toca_borda = (
            np.any(componente[0, :])
            or np.any(componente[-1, :])
            or np.any(componente[:, 0])
            or np.any(componente[:, -1])
        )

        if not toca_borda:
            preenchida[componente] = 255

    return preenchida


def manter_componentes_por_area(mascara, min_area=100, max_area=None):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara,
        connectivity=8
    )

    saida = np.zeros_like(mascara)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        if max_area is not None and area > max_area:
            continue

        saida[labels == i] = 255

    return saida
