import cv2
import numpy as np

from mofo_detector.gmm import ajustar_k, normalizar_canais, prever_clusters, treinar_gmm
from mofo_detector.morphology import (
    aplicar_morfologia,
    manter_componentes_por_area,
    preencher_buracos,
)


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


def segmentar_alimento_gmm(imagem_bgr, config):
    h, w = imagem_bgr.shape[:2]
    samples = _features(imagem_bgr)
    k = ajustar_k(config.gmm_k_alimento, len(samples))
    gmm = treinar_gmm(samples, k, config.gmm_max_pixels_treino)

    if gmm is None:
        return np.zeros((h, w), dtype=np.uint8)

    labels = prever_clusters(gmm, samples)
    clusters = _clusters_alimento(labels, h, w, k)
    mascara = np.isin(labels, clusters).reshape(h, w).astype(np.uint8) * 255

    mascara = aplicar_morfologia(mascara, config.kernel_alimento)
    mascara = preencher_buracos(mascara)

    return manter_componentes_por_area(
        mascara,
        min_area=int(h * w * 0.01)
    )
