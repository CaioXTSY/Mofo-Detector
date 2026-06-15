"""Remove o fundo e cria a máscara do alimento."""

from threading import Lock

import cv2
import numpy as np
from rembg import new_session, remove

from mofo_detector.preprocessamento import (
    aplicar_morfologia,
    manter_componentes_por_area,
    preencher_buracos,
)


_REMBG_SESSION = None
_REMBG_LOCK = Lock()


def _sessao_rembg():
    global _REMBG_SESSION

    if _REMBG_SESSION is None:
        with _REMBG_LOCK:
            if _REMBG_SESSION is None:
                _REMBG_SESSION = new_session("u2net")

    return _REMBG_SESSION


def _remover_fundo_rembg(imagem_bgr, config):
    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
    imagem_sem_fundo = remove(imagem_rgb, session=_sessao_rembg())

    if imagem_sem_fundo.ndim != 3 or imagem_sem_fundo.shape[2] < 4:
        raise RuntimeError("O rembg não retornou uma imagem com canal alpha.")

    alpha = imagem_sem_fundo[:, :, 3]
    mascara = np.where(alpha >= config.limiar_alpha_fundo, 255, 0).astype(np.uint8)

    area_frac = np.count_nonzero(mascara) / mascara.size
    if area_frac < 0.005 or area_frac > 0.95:
        raise RuntimeError("O rembg produziu uma máscara de primeiro plano inválida.")

    return mascara


def _remover_componentes_na_borda(mascara, margem_frac):
    h, w = mascara.shape
    mx, my = max(int(w * margem_frac), 1), max(int(h * margem_frac), 1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara,
        connectivity=8
    )
    saida = np.zeros_like(mascara)

    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        toca_borda = x <= mx or y <= my or x + cw >= w - mx or y + ch >= h - my

        if not toca_borda:
            saida[labels == i] = 255

    return saida


def segmentar_alimento(imagem_bgr, config):
    h, w = imagem_bgr.shape[:2]
    mascara = _remover_fundo_rembg(imagem_bgr, config)

    mascara = aplicar_morfologia(mascara, config.kernel_alimento)
    mascara = preencher_buracos(mascara)
    mascara_sem_borda = _remover_componentes_na_borda(
        mascara,
        config.margem_fundo_frac
    )

    area_original = np.count_nonzero(mascara)
    area_sem_borda = np.count_nonzero(mascara_sem_borda)

    if area_original > 0 and area_sem_borda / area_original >= 0.20:
        mascara = mascara_sem_borda

    return manter_componentes_por_area(
        mascara,
        min_area=int(h * w * 0.01)
    )
