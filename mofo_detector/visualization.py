import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from threading import Lock


_PLOT_LOCK = Lock()


def gerar_overlay(imagem_bgr, mascara_mofo):
    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)

    overlay = imagem_rgb.copy()
    overlay[mascara_mofo > 0] = [255, 0, 0]

    resultado = cv2.addWeighted(
        imagem_rgb,
        0.70,
        overlay,
        0.30,
        0
    )

    contornos, _ = cv2.findContours(
        mascara_mofo,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        resultado,
        contornos,
        -1,
        (255, 255, 0),
        2
    )

    return resultado


def salvar_visualizacao(
    imagem_bgr,
    mascara_alimento,
    mascara_mofo,
    textura,
    mascara_candidata,
    resultado,
    caminho_saida
):
    with _PLOT_LOCK:
        imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
        overlay = gerar_overlay(imagem_bgr, mascara_mofo)

        plt.figure(figsize=(18, 10))

        plt.subplot(2, 4, 1)
        plt.imshow(imagem_rgb)
        plt.title("Imagem original")
        plt.axis("off")

        plt.subplot(2, 4, 2)
        plt.imshow(mascara_alimento, cmap="gray", vmin=0, vmax=255)
        plt.title("Máscara do alimento")
        plt.axis("off")

        plt.subplot(2, 4, 3)
        plt.imshow(mascara_candidata, cmap="gray", vmin=0, vmax=255)
        plt.title("Máscara candidata")
        plt.axis("off")

        plt.subplot(2, 4, 4)
        plt.imshow(mascara_mofo, cmap="gray", vmin=0, vmax=255)
        plt.title("Mofo final")
        plt.axis("off")

        plt.subplot(2, 4, 5)
        plt.imshow(textura, cmap="gray", vmin=0, vmax=255)
        plt.title("Mapa de textura local")
        plt.axis("off")

        plt.subplot(2, 4, 6)
        plt.imshow(overlay)
        plt.title("Regiões suspeitas destacadas")
        plt.axis("off")

        texto = (
            f"Classificação: {resultado.classificacao}\n"
            f"Área suspeita/imagem: {resultado.area_suspeita_pct_imagem:.2f}%\n"
            f"Área suspeita/alimento: {resultado.area_suspeita_pct_alimento:.2f}%\n"
            f"Área alimento/imagem: {resultado.area_alimento_pct_imagem:.2f}%\n"
            f"Nº manchas: {resultado.numero_manchas}\n\n"
            f"GLCM contraste: {resultado.contraste_glcm:.4f}\n"
            f"GLCM homogeneidade: {resultado.homogeneidade_glcm:.4f}\n"
            f"GLCM energia: {resultado.energia_glcm:.4f}\n"
            f"GLCM correlação: {resultado.correlacao_glcm:.4f}"
        )

        plt.subplot(2, 4, 7)
        plt.text(0.02, 0.95, texto, fontsize=12, va="top")
        plt.axis("off")

        plt.suptitle(
            f"Resultado: {resultado.classificacao}",
            fontsize=16,
            fontweight="bold"
        )

        plt.tight_layout()
        plt.savefig(caminho_saida, dpi=160)
        plt.close()
