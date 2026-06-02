import cv2
import numpy as np

from mofo_detector.color_masks import remover_cores_normais_frutas
from mofo_detector.filters import filtrar_componentes_mofo
from mofo_detector.gmm import ajustar_k, normalizar_canais, prever_clusters, treinar_gmm
from mofo_detector.morphology import aplicar_morfologia
from mofo_detector.texture import calcular_textura_local


def _features(imagem_bgr, textura):
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2LAB)

    features = normalizar_canais(
        hsv[:, :, 0] / 179.0,
        hsv[:, :, 1] / 255.0,
        hsv[:, :, 2] / 255.0,
        lab[:, :, 1] / 255.0,
        lab[:, :, 2] / 255.0,
        textura / 255.0,
    )

    return hsv, features


def _parece_mofo(hsv_pixels, textura_pixels, config):
    h = float(np.mean(hsv_pixels[:, 0]))
    s = float(np.mean(hsv_pixels[:, 1]))
    v = float(np.mean(hsv_pixels[:, 2]))
    textura = float(np.mean(textura_pixels))

    verde_azulado = 38 <= h <= 155 and s >= 10 and v >= 25
    cinza_frio = 70 <= h <= 155 and s <= 105 and v >= 45

    return (verde_azulado or cinza_frio) and textura >= config.gmm_textura_min


def criar_mascara_mofo_gmm(imagem_bgr, mascara_alimento, config):
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)
    textura = calcular_textura_local(cinza)
    hsv, features = _features(imagem_bgr, textura)

    dentro_alimento = mascara_alimento > 0
    samples = features[dentro_alimento].astype(np.float32)

    if len(samples) == 0:
        return np.zeros_like(mascara_alimento)

    k = ajustar_k(config.gmm_k_mofo, len(samples))
    gmm = treinar_gmm(samples, k, config.gmm_max_pixels_treino)

    if gmm is None:
        return np.zeros_like(mascara_alimento)

    labels = prever_clusters(gmm, samples)
    hsv_pixels = hsv[dentro_alimento]
    textura_pixels = textura[dentro_alimento]
    mascara_pixels = np.zeros(len(samples), dtype=np.uint8)

    for cluster in range(k):
        idx = labels == cluster

        if np.any(idx) and _parece_mofo(hsv_pixels[idx], textura_pixels[idx], config):
            mascara_pixels[idx] = 255

    mascara = np.zeros_like(mascara_alimento)
    mascara[dentro_alimento] = mascara_pixels
    mascara = cv2.bitwise_and(mascara, cv2.bitwise_not(remover_cores_normais_frutas(hsv)))

    return aplicar_morfologia(mascara, tamanho_kernel=3, abrir=False, fechar=True)


def segmentar_mofo(imagem_bgr, mascara_alimento, config):
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)
    textura = calcular_textura_local(cinza)
    mascara_candidata = criar_mascara_mofo_gmm(imagem_bgr, mascara_alimento, config)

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
