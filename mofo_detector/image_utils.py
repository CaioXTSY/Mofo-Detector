import os

import cv2


def criar_pasta(caminho):
    os.makedirs(caminho, exist_ok=True)


def redimensionar_imagem(imagem, largura_maxima):
    h, w = imagem.shape[:2]

    if w <= largura_maxima:
        return imagem.copy()

    escala = largura_maxima / w
    nova_altura = int(h * escala)

    return cv2.resize(
        imagem,
        (largura_maxima, nova_altura),
        interpolation=cv2.INTER_AREA
    )


def listar_imagens(caminho):
    extensoes = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    if os.path.isfile(caminho):
        return [caminho]

    imagens = []

    for nome in os.listdir(caminho):
        if nome.lower().endswith(extensoes):
            imagens.append(os.path.join(caminho, nome))

    imagens.sort()

    return imagens
