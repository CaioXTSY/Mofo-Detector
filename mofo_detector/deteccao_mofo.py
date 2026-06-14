"""Detecta e refina regiões suspeitas de mofo."""

import cv2
import numpy as np

from mofo_detector.preprocessamento import (
    ajustar_k,
    aplicar_morfologia,
    normalizar_canais,
    prever_clusters,
    treinar_gmm,
)


def calcular_textura_local(imagem_cinza):
    imagem_float = imagem_cinza.astype(np.float32)
    media = cv2.GaussianBlur(imagem_float, (9, 9), 0)
    media_quadratica = cv2.GaussianBlur(imagem_float ** 2, (9, 9), 0)
    variancia = np.maximum(media_quadratica - media ** 2, 0)
    desvio = np.sqrt(variancia)
    textura = cv2.normalize(desvio, None, 0, 255, cv2.NORM_MINMAX)
    return textura.astype(np.uint8)


def remover_cores_normais_frutas(hsv):
    vermelho_laranja = cv2.inRange(
        hsv,
        np.array([0, 45, 70]),
        np.array([35, 255, 255]),
    )
    vermelho = cv2.inRange(
        hsv,
        np.array([160, 45, 70]),
        np.array([180, 255, 255]),
    )
    return cv2.bitwise_or(vermelho_laranja, vermelho)


def filtrar_componentes_mofo(mascara_mofo, mascara_alimento, config):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara_mofo,
        connectivity=8,
    )
    saida = np.zeros_like(mascara_mofo)
    area_alimento = max(np.count_nonzero(mascara_alimento), 1)
    area_maxima = int(area_alimento * config.area_max_frac_alimento)

    for indice in range(1, num_labels):
        largura = stats[indice, cv2.CC_STAT_WIDTH]
        altura = stats[indice, cv2.CC_STAT_HEIGHT]
        area = stats[indice, cv2.CC_STAT_AREA]

        if area < config.area_min_componente or area > area_maxima:
            continue

        alongamento = max(largura, altura) / max(1, min(largura, altura))
        if alongamento > 10 and area > 350:
            continue

        saida[labels == indice] = 255

    return saida


def _validar_entradas(imagem_bgr, mascara_alimento):
    if imagem_bgr is None:
        raise ValueError("imagem_bgr não pode ser None.")

    if mascara_alimento is None:
        raise ValueError("mascara_alimento não pode ser None.")

    if imagem_bgr.ndim != 3 or imagem_bgr.shape[2] != 3:
        raise ValueError("imagem_bgr deve ser uma imagem BGR com 3 canais.")

    if mascara_alimento.ndim != 2:
        raise ValueError("mascara_alimento deve ser uma máscara 2D.")

    if imagem_bgr.shape[:2] != mascara_alimento.shape[:2]:
        raise ValueError(
            "mascara_alimento deve ter o mesmo tamanho espacial de imagem_bgr."
        )

    if imagem_bgr.dtype != np.uint8:
        imagem_bgr = np.clip(imagem_bgr, 0, 255).astype(np.uint8)

    if mascara_alimento.dtype != np.uint8:
        mascara_alimento = np.clip(mascara_alimento, 0, 255).astype(np.uint8)

    mascara_alimento = np.where(mascara_alimento > 0, 255, 0).astype(np.uint8)

    return imagem_bgr, mascara_alimento


def _normalizar_textura(textura, shape):
    if textura is None:
        raise ValueError("textura não pode ser None.")

    if textura.ndim != 2:
        raise ValueError("textura deve ser uma imagem 2D.")

    if textura.shape[:2] != shape[:2]:
        raise ValueError("textura deve ter o mesmo tamanho espacial da imagem.")

    if textura.dtype != np.uint8:
        textura = np.nan_to_num(textura, nan=0.0, posinf=255.0, neginf=0.0)
        textura = np.clip(textura, 0, 255).astype(np.uint8)

    return textura


def _obter_attr(config, nome, padrao):
    return getattr(config, nome, padrao)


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

    return hsv, lab, features


def _erodir_mascara_alimento(mascara_alimento, tamanho_kernel=3, iteracoes=1):
    if tamanho_kernel <= 1 or iteracoes <= 0:
        return mascara_alimento.copy()

    kernel = np.ones((tamanho_kernel, tamanho_kernel), dtype=np.uint8)
    mascara_interna = cv2.erode(mascara_alimento, kernel, iterations=iteracoes)

    if np.count_nonzero(mascara_interna) == 0:
        return mascara_alimento.copy()

    return mascara_interna


def _regras_mofo_pixels(hsv_pixels, textura_pixels, config):
    h = hsv_pixels[:, 0].astype(np.float32)
    s = hsv_pixels[:, 1].astype(np.float32)
    v = hsv_pixels[:, 2].astype(np.float32)
    textura = textura_pixels.astype(np.float32)

    textura_min = max(float(_obter_attr(config, "gmm_textura_min", 12)), 12.0)

    textura_media = float(np.mean(textura)) if len(textura) else 0.0
    textura_mediana = float(np.median(textura)) if len(textura) else 0.0
    textura_p75 = float(np.percentile(textura, 75)) if len(textura) else 0.0
    textura_p90 = float(np.percentile(textura, 90)) if len(textura) else 0.0

    textura_alta = textura >= textura_min
    textura_muito_alta = textura >= textura_min * 1.4

    mofo_verde = (
        (h >= 45) & (h <= 95) &
        (s >= 18) & (s <= 210) &
        (v >= 30) & (v <= 235) &
        textura_alta
    )

    mofo_azulado = (
        (h > 95) & (h <= 130) &
        (s >= 15) & (s <= 190) &
        (v >= 35) & (v <= 230) &
        textura_alta
    )

    mofo_cinza_frio = (
        (h >= 65) & (h <= 135) &
        (s <= 95) &
        (v >= 45) & (v <= 225) &
        textura_alta
    )

    mofo_branco = (
        (s <= 65) &
        (v >= 120) & (v <= 245) &
        textura_muito_alta
    )

    mofo_escuro = (
        (v <= 75) &
        (s <= 85) &
        textura_muito_alta
    )

    brilho_forte = (
        (v >= 245) &
        (s <= 55)
    )

    sombra_lisa = (
        (v <= 65) &
        (textura < textura_min)
    )

    suspeita = (
        mofo_verde |
        mofo_azulado |
        mofo_cinza_frio |
        mofo_branco |
        mofo_escuro
    )

    suspeita = suspeita & ~brilho_forte & ~sombra_lisa

    stats = {
        "textura_min": textura_min,
        "textura_media": textura_media,
        "textura_mediana": textura_mediana,
        "textura_p75": textura_p75,
        "textura_p90": textura_p90,
        "frac_mofo_verde": float(np.mean(mofo_verde)) if len(h) else 0.0,
        "frac_mofo_azulado": float(np.mean(mofo_azulado)) if len(h) else 0.0,
        "frac_mofo_cinza_frio": float(np.mean(mofo_cinza_frio)) if len(h) else 0.0,
        "frac_mofo_branco": float(np.mean(mofo_branco)) if len(h) else 0.0,
        "frac_mofo_escuro": float(np.mean(mofo_escuro)) if len(h) else 0.0,
        "frac_brilho_forte": float(np.mean(brilho_forte)) if len(h) else 0.0,
        "frac_sombra_lisa": float(np.mean(sombra_lisa)) if len(h) else 0.0,
        "frac_suspeita": float(np.mean(suspeita)) if len(h) else 0.0,
    }

    return suspeita, stats


def _parece_mofo(hsv_pixels, textura_pixels, config):
    if hsv_pixels is None or textura_pixels is None:
        return False

    if len(hsv_pixels) == 0:
        return False

    suspeita, stats = _regras_mofo_pixels(hsv_pixels, textura_pixels, config)

    textura_min = stats["textura_min"]

    tem_textura = (
        stats["textura_p75"] >= textura_min or
        stats["textura_mediana"] >= textura_min * 0.85 or
        stats["textura_p90"] >= textura_min * 1.25
    )

    score = (
        1.10 * stats["frac_mofo_verde"] +
        1.05 * stats["frac_mofo_azulado"] +
        0.95 * stats["frac_mofo_cinza_frio"] +
        1.15 * stats["frac_mofo_branco"] +
        0.75 * stats["frac_mofo_escuro"] +
        0.45 * stats["frac_suspeita"]
    )

    score -= 0.50 * stats["frac_brilho_forte"]
    score -= 0.35 * stats["frac_sombra_lisa"]

    score_min = float(_obter_attr(config, "gmm_score_mofo_min", 0.16))
    frac_suspeita_min = float(_obter_attr(config, "gmm_frac_suspeita_min", 0.12))

    return bool(
        tem_textura and
        stats["frac_suspeita"] >= frac_suspeita_min and
        score >= score_min
    )


def _mascara_mofo_direta(hsv, textura, mascara_alimento, mascara_cores_normais, config):
    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    textura = textura.astype(np.float32)

    textura_min = max(float(_obter_attr(config, "gmm_textura_min", 12)), 12.0)

    textura_alta = textura >= textura_min
    textura_muito_alta = textura >= textura_min * 1.4

    mofo_verde = (
        (h >= 45) & (h <= 95) &
        (s >= 20) & (s <= 210) &
        (v >= 30) & (v <= 235) &
        textura_alta
    )

    mofo_azulado = (
        (h > 95) & (h <= 130) &
        (s >= 16) & (s <= 190) &
        (v >= 35) & (v <= 230) &
        textura_alta
    )

    mofo_cinza_frio = (
        (h >= 65) & (h <= 135) &
        (s <= 90) &
        (v >= 45) & (v <= 225) &
        textura_alta
    )

    mofo_branco = (
        (s <= 65) &
        (v >= 120) & (v <= 245) &
        textura_muito_alta
    )

    mofo_escuro = (
        (v <= 75) &
        (s <= 85) &
        textura_muito_alta
    )

    brilho_forte = (
        (v >= 245) &
        (s <= 55)
    )

    sombra_lisa = (
        (v <= 65) &
        (textura < textura_min)
    )

    suspeita = (
        mofo_verde |
        mofo_azulado |
        mofo_cinza_frio |
        mofo_branco |
        mofo_escuro
    )

    suspeita = suspeita & ~brilho_forte & ~sombra_lisa

    mascara = np.zeros_like(mascara_alimento, dtype=np.uint8)
    mascara[(mascara_alimento > 0) & suspeita] = 255

    mascara = cv2.bitwise_and(
        mascara,
        cv2.bitwise_not(mascara_cores_normais)
    )

    return aplicar_morfologia(
        mascara,
        tamanho_kernel=3,
        abrir=True,
        fechar=True
    )


def _remover_componentes_muito_pequenos(mascara, area_min=6):
    if area_min <= 1:
        return mascara

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara,
        connectivity=8
    )

    saida = np.zeros_like(mascara)

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]

        if area >= area_min:
            saida[labels == label] = 255

    return saida


def criar_mascara_mofo_gmm(
    imagem_bgr,
    mascara_alimento,
    textura,
    config,
    debug=False
):
    imagem_bgr, mascara_alimento = _validar_entradas(
        imagem_bgr,
        mascara_alimento
    )

    textura = _normalizar_textura(textura, imagem_bgr.shape)

    hsv, lab, features = _features(imagem_bgr, textura)

    erosao_kernel = int(_obter_attr(config, "kernel_erosao_alimento", 3))
    erosao_iter = int(_obter_attr(config, "iteracoes_erosao_alimento", 1))

    mascara_interna = _erodir_mascara_alimento(
        mascara_alimento,
        tamanho_kernel=erosao_kernel,
        iteracoes=erosao_iter
    )

    mascara_cores_normais = remover_cores_normais_frutas(hsv)

    dentro_alimento = mascara_interna > 0
    samples = features[dentro_alimento].astype(np.float32)

    mascara_gmm = np.zeros_like(mascara_alimento, dtype=np.uint8)

    if len(samples) > 0:
        k = ajustar_k(
            int(_obter_attr(config, "gmm_k_mofo", 4)),
            len(samples)
        )

        gmm = treinar_gmm(
            samples,
            k,
            int(_obter_attr(config, "gmm_max_pixels_treino", 20000))
        )

        if gmm is not None:
            labels = prever_clusters(gmm, samples)

            hsv_pixels = hsv[dentro_alimento]
            textura_pixels = textura[dentro_alimento]
            mascara_pixels = np.zeros(len(samples), dtype=np.uint8)

            for cluster in np.unique(labels):
                idx = labels == cluster

                if not np.any(idx):
                    continue

                if _parece_mofo(
                    hsv_pixels[idx],
                    textura_pixels[idx],
                    config
                ):
                    mascara_pixels[idx] = 255

            mascara_gmm[dentro_alimento] = mascara_pixels

            mascara_gmm = cv2.bitwise_and(
                mascara_gmm,
                cv2.bitwise_not(mascara_cores_normais)
            )

    mascara_direta = _mascara_mofo_direta(
        hsv=hsv,
        textura=textura,
        mascara_alimento=mascara_interna,
        mascara_cores_normais=mascara_cores_normais,
        config=config
    )

    mascara_candidata = cv2.bitwise_or(mascara_gmm, mascara_direta)

    area_min_pre = int(_obter_attr(config, "area_min_pre_mofo", 6))
    mascara_candidata = _remover_componentes_muito_pequenos(
        mascara_candidata,
        area_min=area_min_pre
    )

    mascara_candidata = aplicar_morfologia(
        mascara_candidata,
        tamanho_kernel=3,
        abrir=False,
        fechar=True
    )

    if debug:
        return {
            "mascara_candidata": mascara_candidata,
            "mascara_gmm": mascara_gmm,
            "mascara_direta": mascara_direta,
            "mascara_interna_alimento": mascara_interna,
            "mascara_cores_normais": mascara_cores_normais,
            "textura": textura,
            "hsv": hsv,
            "lab": lab,
        }

    return mascara_candidata


def segmentar_mofo(
    imagem_bgr,
    mascara_alimento,
    config,
    debug=False
):
    imagem_bgr, mascara_alimento = _validar_entradas(
        imagem_bgr,
        mascara_alimento
    )

    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)
    textura = calcular_textura_local(cinza)
    textura = _normalizar_textura(textura, imagem_bgr.shape)

    resultado_gmm = criar_mascara_mofo_gmm(
        imagem_bgr=imagem_bgr,
        mascara_alimento=mascara_alimento,
        textura=textura,
        config=config,
        debug=debug
    )

    if debug:
        mascara_candidata = resultado_gmm["mascara_candidata"]
    else:
        mascara_candidata = resultado_gmm

    mascara_mofo = filtrar_componentes_mofo(
        mascara_candidata,
        mascara_alimento,
        config
    )

    kernel_final = int(_obter_attr(config, "kernel_mofo", 3))

    mascara_mofo = aplicar_morfologia(
        mascara_mofo,
        tamanho_kernel=kernel_final,
        abrir=False,
        fechar=True
    )

    mascara_mofo = cv2.bitwise_and(mascara_mofo, mascara_alimento)

    if debug:
        resultado_gmm.update({
            "mascara_mofo": mascara_mofo,
            "mascara_alimento": mascara_alimento,
            "mascara_candidata_final": mascara_candidata,
        })

        return resultado_gmm

    return mascara_mofo, textura, mascara_candidata
