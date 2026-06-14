"""Configura e prepara imagens, GMM e operações morfológicas."""

import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ConfigDetector:
    largura_maxima: int = 900
    pasta_resultados: str = "resultados"
    kernel_alimento: int = 9
    kernel_mofo: int = 3
    kernel_erosao_alimento: int = 3
    iteracoes_erosao_alimento: int = 1
    area_min_componente: int = 30
    area_min_pre_mofo: int = 6
    area_max_frac_alimento: float = 0.45
    gmm_k_alimento: int = 5
    gmm_k_mofo: int = 4
    gmm_max_pixels_treino: int = 20000
    gmm_textura_min: int = 12
    gmm_score_mofo_min: float = 0.16
    gmm_frac_suspeita_min: float = 0.12
    margem_fundo_frac: float = 0.05
    limiar_alpha_fundo: int = 16


def criar_pasta(caminho):
    os.makedirs(caminho, exist_ok=True)


def listar_imagens(caminho):
    extensoes = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    if os.path.isfile(caminho):
        return [caminho]

    imagens = [
        os.path.join(caminho, nome)
        for nome in os.listdir(caminho)
        if nome.lower().endswith(extensoes)
    ]
    return sorted(imagens)


def redimensionar_imagem(imagem, largura_maxima):
    altura, largura = imagem.shape[:2]

    if largura <= largura_maxima:
        return imagem.copy()

    escala = largura_maxima / largura
    nova_altura = int(altura * escala)
    return cv2.resize(
        imagem,
        (largura_maxima, nova_altura),
        interpolation=cv2.INTER_AREA,
    )


def normalizar_canais(*canais):
    return np.dstack(canais).astype(np.float32)


def ajustar_k(k, total):
    return min(max(2, k), total)


def treinar_gmm(samples, k, max_pixels):
    if len(samples) < k:
        return None

    treino = samples
    if len(samples) > max_pixels:
        indices = np.linspace(0, len(samples) - 1, max_pixels, dtype=np.int32)
        treino = samples[indices]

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
        _, probabilidades = gmm.predict(samples[inicio:fim])
        labels[inicio:fim] = np.argmax(probabilidades, axis=1)

    return labels


def kernel_elipse(tamanho):
    tamanho = int(tamanho)
    if tamanho % 2 == 0:
        tamanho += 1
    tamanho = max(tamanho, 3)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamanho, tamanho))


def aplicar_morfologia(mascara, tamanho_kernel=5, abrir=True, fechar=True):
    kernel = kernel_elipse(tamanho_kernel)
    saida = mascara.copy()

    if abrir:
        saida = cv2.morphologyEx(saida, cv2.MORPH_OPEN, kernel)
    if fechar:
        saida = cv2.morphologyEx(saida, cv2.MORPH_CLOSE, kernel)

    return saida


def preencher_buracos(mascara):
    fundo = np.where(mascara == 0, 255, 0).astype(np.uint8)
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(
        fundo,
        connectivity=8,
    )
    preenchida = mascara.copy()

    for indice in range(1, num_labels):
        componente = labels == indice
        toca_borda = (
            np.any(componente[0, :])
            or np.any(componente[-1, :])
            or np.any(componente[:, 0])
            or np.any(componente[:, -1])
        )
        if not toca_borda:
            preenchida[componente] = 255

    return preenchida


def manter_componentes_por_area(mascara, min_area=100, max_area=None):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mascara,
        connectivity=8,
    )
    saida = np.zeros_like(mascara)

    for indice in range(1, num_labels):
        area = stats[indice, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        saida[labels == indice] = 255

    return saida
