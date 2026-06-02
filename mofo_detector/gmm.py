import cv2
import numpy as np


def normalizar_canais(*canais):
    return np.dstack(canais).astype(np.float32)


def treinar_gmm(samples, k, max_pixels):
    if len(samples) < k:
        return None

    treino = samples
    if len(samples) > max_pixels:
        idx = np.linspace(0, len(samples) - 1, max_pixels, dtype=np.int32)
        treino = samples[idx]

    gmm = cv2.ml.EM_create()
    gmm.setClustersNumber(k)
    gmm.setCovarianceMatrixType(cv2.ml.EM_COV_MAT_DIAGONAL)
    gmm.setTermCriteria(
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 0.01)
    )

    sucesso, _, _, _ = gmm.trainEM(treino)
    return gmm if sucesso else None


def prever_clusters(gmm, samples, tamanho_lote=50000):
    labels = np.empty(len(samples), dtype=np.int32)

    for inicio in range(0, len(samples), tamanho_lote):
        fim = min(inicio + tamanho_lote, len(samples))
        _, probs = gmm.predict(samples[inicio:fim])
        labels[inicio:fim] = np.argmax(probs, axis=1)

    return labels


def ajustar_k(k, total):
    return min(max(2, k), total)
