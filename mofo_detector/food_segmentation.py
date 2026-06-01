import cv2
import numpy as np

from mofo_detector.morphology import (
    aplicar_morfologia,
    manter_componentes_por_area,
    preencher_buracos,
)


def segmentar_alimento_grabcut(imagem_bgr, config):
    h, w = imagem_bgr.shape[:2]

    margem_x = int(w * config.margem_grabcut)
    margem_y = int(h * config.margem_grabcut)

    rect = (
        margem_x,
        margem_y,
        w - 2 * margem_x,
        h - 2 * margem_y
    )

    mask = np.zeros((h, w), np.uint8)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        imagem_bgr,
        mask,
        rect,
        bgd_model,
        fgd_model,
        config.iteracoes_grabcut,
        cv2.GC_INIT_WITH_RECT
    )

    mascara_alimento = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    mascara_alimento = aplicar_morfologia(
        mascara_alimento,
        config.kernel_alimento,
        abrir=True,
        fechar=True
    )

    mascara_alimento = preencher_buracos(mascara_alimento)

    area_total = h * w
    min_area = int(area_total * 0.01)

    mascara_alimento = manter_componentes_por_area(
        mascara_alimento,
        min_area=min_area
    )

    return mascara_alimento
