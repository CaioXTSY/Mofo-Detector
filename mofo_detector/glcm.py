import cv2
import numpy as np

try:
    from skimage.feature import graycomatrix, graycoprops
except ImportError:
    from skimage.feature import greycomatrix as graycomatrix
    from skimage.feature import greycoprops as graycoprops


def extrair_glcm(imagem_bgr, mascara_mofo):
    cinza = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2GRAY)

    if np.count_nonzero(mascara_mofo) == 0:
        return {
            "contraste_glcm": 0.0,
            "homogeneidade_glcm": 0.0,
            "energia_glcm": 0.0,
            "correlacao_glcm": 0.0
        }

    coords = cv2.findNonZero(mascara_mofo)

    if coords is None:
        return {
            "contraste_glcm": 0.0,
            "homogeneidade_glcm": 0.0,
            "energia_glcm": 0.0,
            "correlacao_glcm": 0.0
        }

    x, y, w, h = cv2.boundingRect(coords)

    recorte = cinza[y:y+h, x:x+w]
    recorte_mask = mascara_mofo[y:y+h, x:x+w]

    pixels_validos = recorte[recorte_mask > 0]

    if len(pixels_validos) < 20:
        return {
            "contraste_glcm": 0.0,
            "homogeneidade_glcm": 0.0,
            "energia_glcm": 0.0,
            "correlacao_glcm": 0.0
        }

    media = int(np.mean(pixels_validos))

    recorte_limpo = recorte.copy()
    recorte_limpo[recorte_mask == 0] = media

    recorte_quantizado = np.clip(
        recorte_limpo // 32,
        0,
        7
    ).astype(np.uint8)

    glcm = graycomatrix(
        recorte_quantizado,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=8,
        symmetric=True,
        normed=True
    )

    return {
        "contraste_glcm": float(np.mean(graycoprops(glcm, "contrast"))),
        "homogeneidade_glcm": float(np.mean(graycoprops(glcm, "homogeneity"))),
        "energia_glcm": float(np.mean(graycoprops(glcm, "energy"))),
        "correlacao_glcm": float(np.mean(graycoprops(glcm, "correlation")))
    }


def contar_manchas(mascara_mofo):
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        mascara_mofo,
        connectivity=8
    )

    manchas = 0

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 0:
            manchas += 1

    return manchas
