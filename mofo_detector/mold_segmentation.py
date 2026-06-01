import cv2
import numpy as np

from mofo_detector.color_masks import (
    remover_cores_marrons_chocolate,
    remover_cores_normais_frutas,
)
from mofo_detector.filters import (
    filtrar_componentes_mofo,
    filtrar_falsos_positivos_artificiais,
)
from mofo_detector.morphology import aplicar_morfologia, kernel_elipse
from mofo_detector.texture import calcular_textura_local


def criar_mascara_nucleo_mofo(imagem_bgr, mascara_alimento):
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

    nucleo = cv2.bitwise_or(verde, azul)
    nucleo = cv2.bitwise_or(nucleo, cinza_frio_texturizado)

    cores_quentes = remover_cores_normais_frutas(hsv)
    marrons = remover_cores_marrons_chocolate(hsv)

    nucleo = cv2.bitwise_and(nucleo, cv2.bitwise_not(cores_quentes))
    nucleo = cv2.bitwise_and(nucleo, cv2.bitwise_not(marrons))

    nucleo = cv2.bitwise_and(nucleo, nucleo, mask=mascara_alimento)

    nucleo = aplicar_morfologia(
        nucleo,
        tamanho_kernel=3,
        abrir=False,
        fechar=True
    )

    return nucleo


def criar_mascara_candidata_halo(imagem_bgr, mascara_alimento):
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)

    textura = calcular_textura_local(cinza)

    halo_claro = cv2.inRange(
        hsv,
        np.array([0, 0, 80]),
        np.array([180, 125, 255])
    )

    halo_esverdeado = cv2.inRange(
        hsv,
        np.array([35, 5, 45]),
        np.array([115, 210, 255])
    )

    halo_azulado = cv2.inRange(
        hsv,
        np.array([75, 5, 45]),
        np.array([155, 210, 255])
    )

    candidato = cv2.bitwise_or(halo_claro, halo_esverdeado)
    candidato = cv2.bitwise_or(candidato, halo_azulado)

    mascara_textura = cv2.inRange(textura, 2, 255)
    candidato = cv2.bitwise_and(candidato, mascara_textura)

    cores_quentes = remover_cores_normais_frutas(hsv)
    marrons = remover_cores_marrons_chocolate(hsv)

    candidato = cv2.bitwise_and(candidato, cv2.bitwise_not(cores_quentes))
    candidato = cv2.bitwise_and(candidato, cv2.bitwise_not(marrons))

    candidato = cv2.bitwise_and(candidato, candidato, mask=mascara_alimento)

    return candidato


def reconstruir_por_dilatacao(seed, mascara_limite, kernel_size=7, iteracoes=10):
    kernel = kernel_elipse(kernel_size)
    atual = seed.copy()

    for _ in range(iteracoes):
        dilatada = cv2.dilate(atual, kernel, iterations=1)
        nova = cv2.bitwise_and(dilatada, mascara_limite)

        if np.array_equal(nova, atual):
            break

        atual = nova

    return atual


def expandir_mofo_para_halo(imagem_bgr, mascara_nucleo, mascara_alimento, config):
    if np.count_nonzero(mascara_nucleo) == 0:
        return mascara_nucleo

    candidato_halo = criar_mascara_candidata_halo(
        imagem_bgr,
        mascara_alimento
    )

    kernel_zona = kernel_elipse(35)

    zona_proxima = cv2.dilate(
        mascara_nucleo,
        kernel_zona,
        iterations=1
    )

    zona_proxima = cv2.bitwise_and(
        zona_proxima,
        zona_proxima,
        mask=mascara_alimento
    )

    halo_perto = cv2.bitwise_and(
        candidato_halo,
        zona_proxima
    )

    mascara_limite = cv2.bitwise_or(
        mascara_nucleo,
        halo_perto
    )

    expandida = reconstruir_por_dilatacao(
        seed=mascara_nucleo,
        mascara_limite=mascara_limite,
        kernel_size=config.kernel_expansao_halo,
        iteracoes=config.iteracoes_expansao_halo
    )

    expandida = aplicar_morfologia(
        expandida,
        tamanho_kernel=config.kernel_mofo,
        abrir=False,
        fechar=True
    )

    expandida = cv2.bitwise_or(expandida, mascara_nucleo)

    return expandida


def segmentar_mofo(imagem_bgr, mascara_alimento, config):
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)
    textura = calcular_textura_local(cinza)

    nucleo = criar_mascara_nucleo_mofo(
        imagem_bgr,
        mascara_alimento
    )

    nucleo_filtrado = filtrar_componentes_mofo(
        nucleo,
        mascara_alimento,
        config
    )

    mascara_expandida = expandir_mofo_para_halo(
        imagem_bgr,
        nucleo_filtrado,
        mascara_alimento,
        config
    )

    mascara_mofo = cv2.bitwise_or(
        nucleo_filtrado,
        mascara_expandida
    )

    mascara_mofo = filtrar_componentes_mofo(
        mascara_mofo,
        mascara_alimento,
        config
    )

    mascara_mofo = filtrar_falsos_positivos_artificiais(
        imagem_bgr,
        mascara_mofo
    )

    mascara_mofo = aplicar_morfologia(
        mascara_mofo,
        tamanho_kernel=config.kernel_mofo,
        abrir=False,
        fechar=True
    )

    mascara_mofo = cv2.bitwise_or(
        mascara_mofo,
        nucleo_filtrado
    )

    return mascara_mofo, textura, nucleo_filtrado
