import cv2
import numpy as np

from mofo_detector.morphology import (
    aplicar_morfologia,
    manter_componentes_por_area,
    preencher_buracos,
)


def _criar_features_gmm_alimento(imagem_bgr):
    h, w = imagem_bgr.shape[:2]
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2LAB)

    yy, xx = np.indices((h, w), dtype=np.float32)

    features = np.dstack(
        (
            hsv[:, :, 0].astype(np.float32) / 179.0,
            hsv[:, :, 1].astype(np.float32) / 255.0,
            hsv[:, :, 2].astype(np.float32) / 255.0,
            lab[:, :, 1].astype(np.float32) / 255.0,
            lab[:, :, 2].astype(np.float32) / 255.0,
            xx / max(w - 1, 1),
            yy / max(h - 1, 1),
        )
    )

    return features.reshape(-1, features.shape[-1]).astype(np.float32)


def _treinar_gmm(samples, k, max_pixels):
    if len(samples) < k:
        return None

    if len(samples) > max_pixels:
        indices = np.linspace(
            0,
            len(samples) - 1,
            max_pixels,
            dtype=np.int32
        )
        treino = samples[indices]
    else:
        treino = samples

    gmm = cv2.ml.EM_create()
    gmm.setClustersNumber(k)
    gmm.setCovarianceMatrixType(cv2.ml.EM_COV_MAT_DIAGONAL)
    gmm.setTermCriteria(
        (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            80,
            0.01
        )
    )

    sucesso, _, _, _ = gmm.trainEM(treino)

    if not sucesso:
        return None

    return gmm


def _prever_clusters(gmm, samples, tamanho_lote=50000):
    labels = np.empty(len(samples), dtype=np.int32)

    for inicio in range(0, len(samples), tamanho_lote):
        fim = min(inicio + tamanho_lote, len(samples))
        _, probabilidades = gmm.predict(samples[inicio:fim])
        labels[inicio:fim] = np.argmax(probabilidades, axis=1)

    return labels


def _mascaras_referencia(h, w):
    yy, xx = np.indices((h, w))
    cx = (w - 1) / 2
    cy = (h - 1) / 2
    rx = max(w * 0.36, 1)
    ry = max(h * 0.36, 1)

    centro = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1

    borda = np.zeros((h, w), dtype=bool)
    margem_x = max(int(w * 0.08), 1)
    margem_y = max(int(h * 0.08), 1)
    borda[:margem_y, :] = True
    borda[-margem_y:, :] = True
    borda[:, :margem_x] = True
    borda[:, -margem_x:] = True

    return centro.reshape(-1), borda.reshape(-1)


def _selecionar_clusters_alimento(labels, h, w, k):
    centro, borda = _mascaras_referencia(h, w)
    area_total = h * w
    centro_base = np.mean(centro)
    borda_base = np.mean(borda)
    clusters = []

    for cluster in range(k):
        idx = labels == cluster
        area = int(np.count_nonzero(idx))

        if area == 0:
            continue

        area_frac = area / area_total

        if area_frac < 0.003 or area_frac > 0.90:
            continue

        centro_frac = np.mean(centro[idx])
        borda_frac = np.mean(borda[idx])
        enriquecimento_centro = centro_frac / max(centro_base, 1e-6)
        enriquecimento_borda = borda_frac / max(borda_base, 1e-6)
        score = enriquecimento_centro - enriquecimento_borda

        if score > 0.20 or (centro_frac > 0.18 and borda_frac < 0.38):
            clusters.append(cluster)

    if clusters:
        return clusters

    melhor_cluster = None
    melhor_score = -np.inf

    for cluster in range(k):
        idx = labels == cluster

        if not np.any(idx):
            continue

        score = np.mean(centro[idx]) - np.mean(borda[idx])

        if score > melhor_score:
            melhor_score = score
            melhor_cluster = cluster

    if melhor_cluster is None:
        return []

    return [melhor_cluster]


def segmentar_alimento_gmm(imagem_bgr, config):
    h, w = imagem_bgr.shape[:2]
    samples = _criar_features_gmm_alimento(imagem_bgr)
    k = min(max(2, config.gmm_k_alimento), len(samples))

    gmm = _treinar_gmm(samples, k, config.gmm_max_pixels_treino)

    if gmm is None:
        return np.zeros((h, w), dtype=np.uint8)

    labels = _prever_clusters(gmm, samples)
    clusters_alimento = _selecionar_clusters_alimento(labels, h, w, k)

    mascara_alimento = np.isin(
        labels,
        clusters_alimento
    ).reshape(h, w).astype(np.uint8) * 255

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
