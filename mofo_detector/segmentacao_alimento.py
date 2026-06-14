"""Remove o fundo e cria a máscara do alimento."""

from threading import Lock

import cv2
import numpy as np
from rembg import new_session, remove

from mofo_detector.preprocessamento import (
    ajustar_k,
    aplicar_morfologia,
    manter_componentes_por_area,
    normalizar_canais,
    preencher_buracos,
    prever_clusters,
    treinar_gmm,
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


def _features(imagem_bgr):
    h, w = imagem_bgr.shape[:2]
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2LAB)
    yy, xx = np.indices((h, w), dtype=np.float32)

    return normalizar_canais(
        hsv[:, :, 0] / 179.0,
        hsv[:, :, 1] / 255.0,
        hsv[:, :, 2] / 255.0,
        lab[:, :, 1] / 255.0,
        lab[:, :, 2] / 255.0,
        xx / max(w - 1, 1),
        yy / max(h - 1, 1),
    ).reshape(-1, 7)


def _centro_e_borda(h, w):
    yy, xx = np.indices((h, w))
    centro = (((xx - w / 2) / max(w * 0.36, 1)) ** 2
              + ((yy - h / 2) / max(h * 0.36, 1)) ** 2) <= 1

    mx, my = max(int(w * 0.08), 1), max(int(h * 0.08), 1)
    borda = np.zeros((h, w), dtype=bool)
    borda[:my, :] = borda[-my:, :] = True
    borda[:, :mx] = borda[:, -mx:] = True

    return centro.reshape(-1), borda.reshape(-1)


def _clusters_alimento(labels, h, w, k):
    centro, borda = _centro_e_borda(h, w)
    escolhidos = []

    for cluster in range(k):
        idx = labels == cluster
        area = np.mean(idx)

        if not np.any(idx) or area < 0.003 or area > 0.90:
            continue

        centro_frac = np.mean(centro[idx])
        borda_frac = np.mean(borda[idx])

        if centro_frac > 0.18 and borda_frac < 0.38:
            escolhidos.append(cluster)

    if escolhidos:
        return escolhidos

    scores = [
        np.mean(centro[labels == c]) - np.mean(borda[labels == c])
        if np.any(labels == c) else -np.inf
        for c in range(k)
    ]
    return [int(np.argmax(scores))]


def _remover_fundo_rembg(imagem_bgr, mascara_gmm, config):
    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
    imagem_sem_fundo = remove(imagem_rgb, session=_sessao_rembg())

    if imagem_sem_fundo.ndim != 3 or imagem_sem_fundo.shape[2] < 4:
        return mascara_gmm

    alpha = imagem_sem_fundo[:, :, 3]
    mascara = np.where(alpha >= config.limiar_alpha_fundo, 255, 0).astype(np.uint8)

    area_frac = np.count_nonzero(mascara) / mascara.size
    if area_frac < 0.005 or area_frac > 0.95:
        return mascara_gmm

    area_gmm = np.count_nonzero(mascara_gmm)
    area_rembg = np.count_nonzero(mascara)

    if area_gmm == 0:
        return mascara

    intersecao = np.count_nonzero((mascara > 0) & (mascara_gmm > 0))
    cobertura_gmm = intersecao / area_gmm
    cobertura_rembg = intersecao / max(area_rembg, 1)

    if cobertura_gmm < 0.45 or cobertura_rembg < 0.45:
        return cv2.bitwise_or(mascara, mascara_gmm)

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


def segmentar_alimento_gmm(imagem_bgr, config):
    h, w = imagem_bgr.shape[:2]
    samples = _features(imagem_bgr)
    k = ajustar_k(config.gmm_k_alimento, len(samples))
    gmm = treinar_gmm(samples, k, config.gmm_max_pixels_treino)

    if gmm is None:
        return np.zeros((h, w), dtype=np.uint8)

    labels = prever_clusters(gmm, samples)
    clusters = _clusters_alimento(labels, h, w, k)
    mascara_gmm = np.isin(labels, clusters).reshape(h, w).astype(np.uint8) * 255
    mascara = _remover_fundo_rembg(imagem_bgr, mascara_gmm, config)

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
