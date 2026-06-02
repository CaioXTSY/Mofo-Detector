import cv2
import numpy as np

from mofo_detector.color_masks import remover_cores_normais_frutas
from mofo_detector.filters import filtrar_componentes_mofo
from mofo_detector.morphology import aplicar_morfologia
from mofo_detector.texture import calcular_textura_local


def _criar_features_gmm(imagem_bgr, textura):
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2LAB)

    features = np.dstack(
        (
            hsv[:, :, 0].astype(np.float32) / 179.0,
            hsv[:, :, 1].astype(np.float32) / 255.0,
            hsv[:, :, 2].astype(np.float32) / 255.0,
            lab[:, :, 1].astype(np.float32) / 255.0,
            lab[:, :, 2].astype(np.float32) / 255.0,
            textura.astype(np.float32) / 255.0,
        )
    )

    return hsv, features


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


def _cluster_tem_aparencia_mofo(hsv_cluster, textura_cluster, config):
    h = float(np.mean(hsv_cluster[:, 0]))
    s = float(np.mean(hsv_cluster[:, 1]))
    v = float(np.mean(hsv_cluster[:, 2]))
    textura = float(np.mean(textura_cluster))

    verde_azulado = 38 <= h <= 155 and s >= 10 and v >= 25
    cinza_frio = 70 <= h <= 155 and s <= 105 and v >= 45
    texturizado = textura >= config.gmm_textura_min

    return (verde_azulado and texturizado) or (cinza_frio and texturizado)


def criar_mascara_mofo_gmm(imagem_bgr, mascara_alimento, config):
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)
    textura = calcular_textura_local(cinza)

    _, features = _criar_features_gmm(imagem_bgr, textura)

    pixels_alimento = mascara_alimento > 0
    samples = features[pixels_alimento].astype(np.float32)

    if len(samples) == 0:
        return np.zeros_like(mascara_alimento)

    k = min(max(2, config.gmm_k_mofo), len(samples))
    gmm = _treinar_gmm(samples, k, config.gmm_max_pixels_treino)

    if gmm is None:
        return np.zeros_like(mascara_alimento)

    labels = _prever_clusters(gmm, samples)
    hsv_pixels = hsv[pixels_alimento]
    textura_pixels = textura[pixels_alimento]

    mascara_pixels = np.zeros(len(samples), dtype=np.uint8)

    for cluster in range(k):
        idx = labels == cluster

        if not np.any(idx):
            continue

        if _cluster_tem_aparencia_mofo(
            hsv_pixels[idx],
            textura_pixels[idx],
            config
        ):
            mascara_pixels[idx] = 255

    mascara = np.zeros_like(mascara_alimento)
    mascara[pixels_alimento] = mascara_pixels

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


def criar_mascara_mofo(imagem_bgr, mascara_alimento, config=None):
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

    mascara_candidata = criar_mascara_mofo_gmm(
        imagem_bgr,
        mascara_alimento,
        config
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
