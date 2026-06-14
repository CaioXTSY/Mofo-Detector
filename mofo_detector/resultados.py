"""Executa o pipeline e gera visualizações, métricas e CSV."""

import argparse
import os
from dataclasses import asdict, dataclass

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from mofo_detector.caracteristicas_classificacao import (
    classificar_mofo,
    contar_manchas,
    extrair_glcm,
)
from mofo_detector.deteccao_mofo import segmentar_mofo
from mofo_detector.preprocessamento import (
    ConfigDetector,
    criar_pasta,
    listar_imagens,
    redimensionar_imagem,
)
from mofo_detector.segmentacao_alimento import segmentar_alimento_gmm


@dataclass
class ResultadoMofo:
    imagem: str
    classificacao: str
    area_suspeita_pct_imagem: float
    area_suspeita_pct_alimento: float
    area_alimento_pct_imagem: float
    numero_manchas: int
    contraste_glcm: float
    homogeneidade_glcm: float
    energia_glcm: float
    correlacao_glcm: float


def gerar_overlay(imagem_bgr, mascara_mofo):
    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
    overlay = imagem_rgb.copy()
    overlay[mascara_mofo > 0] = [255, 0, 0]
    resultado = cv2.addWeighted(imagem_rgb, 0.70, overlay, 0.30, 0)

    contornos, _ = cv2.findContours(
        mascara_mofo,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(resultado, contornos, -1, (255, 255, 0), 2)
    return resultado


def salvar_visualizacao(
    imagem_bgr,
    mascara_alimento,
    mascara_mofo,
    textura,
    mascara_candidata,
    resultado,
    caminho_saida,
):
    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
    overlay = gerar_overlay(imagem_bgr, mascara_mofo)
    plt.figure(figsize=(18, 10))

    paineis = [
        (imagem_rgb, "Imagem original", None),
        (mascara_alimento, "Máscara do alimento", "gray"),
        (mascara_candidata, "Máscara candidata", "gray"),
        (mascara_mofo, "Mofo final", "gray"),
        (textura, "Mapa de textura local", "gray"),
        (overlay, "Regiões suspeitas destacadas", None),
    ]

    for indice, (imagem, titulo, mapa_cor) in enumerate(paineis, start=1):
        plt.subplot(2, 4, indice)
        if mapa_cor:
            plt.imshow(imagem, cmap=mapa_cor, vmin=0, vmax=255)
        else:
            plt.imshow(imagem)
        plt.title(titulo)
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
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=160)
    plt.close()


def analisar_imagem(caminho_imagem, config):
    imagem_original = cv2.imread(caminho_imagem)

    if imagem_original is None:
        raise FileNotFoundError(f"Não foi possível carregar: {caminho_imagem}")

    imagem = redimensionar_imagem(
        imagem_original,
        config.largura_maxima
    )

    mascara_alimento = segmentar_alimento_gmm(
        imagem,
        config
    )

    mascara_mofo, textura, mascara_candidata = segmentar_mofo(
        imagem,
        mascara_alimento,
        config
    )

    area_imagem = imagem.shape[0] * imagem.shape[1]
    area_alimento = max(np.count_nonzero(mascara_alimento), 1)
    area_mofo = np.count_nonzero(mascara_mofo)

    area_suspeita_pct_imagem = (area_mofo / area_imagem) * 100
    area_suspeita_pct_alimento = (area_mofo / area_alimento) * 100
    area_alimento_pct_imagem = (area_alimento / area_imagem) * 100

    numero_manchas = contar_manchas(mascara_mofo)

    glcm = extrair_glcm(imagem, mascara_mofo)

    classificacao = classificar_mofo(
        area_suspeita_pct_alimento,
        numero_manchas,
        glcm,
        mascara_mofo
    )

    resultado = ResultadoMofo(
        imagem=os.path.basename(caminho_imagem),
        classificacao=classificacao,
        area_suspeita_pct_imagem=area_suspeita_pct_imagem,
        area_suspeita_pct_alimento=area_suspeita_pct_alimento,
        area_alimento_pct_imagem=area_alimento_pct_imagem,
        numero_manchas=numero_manchas,
        contraste_glcm=glcm["contraste_glcm"],
        homogeneidade_glcm=glcm["homogeneidade_glcm"],
        energia_glcm=glcm["energia_glcm"],
        correlacao_glcm=glcm["correlacao_glcm"]
    )

    criar_pasta(config.pasta_resultados)

    nome_base = os.path.splitext(os.path.basename(caminho_imagem))[0]

    caminho_saida = os.path.join(
        config.pasta_resultados,
        f"resultado_{nome_base}.png"
    )

    salvar_visualizacao(
        imagem,
        mascara_alimento,
        mascara_mofo,
        textura,
        mascara_candidata,
        resultado,
        caminho_saida
    )

    return resultado, caminho_saida


def executar(caminho_entrada, config):
    criar_pasta(config.pasta_resultados)

    imagens = listar_imagens(caminho_entrada)

    if not imagens:
        raise ValueError("Nenhuma imagem encontrada.")

    resultados = []

    print("\n===== INICIANDO ANÁLISE =====\n")

    for caminho in imagens:
        print(f"Analisando: {caminho}")

        resultado, saida = analisar_imagem(caminho, config)

        resultados.append(asdict(resultado))

        print(f"Classificação: {resultado.classificacao}")
        print(f"Área suspeita/alimento: {resultado.area_suspeita_pct_alimento:.2f}%")
        print(f"Área alimento/imagem: {resultado.area_alimento_pct_imagem:.2f}%")
        print(f"Nº manchas: {resultado.numero_manchas}")
        print(f"Resultado salvo em: {saida}")
        print("-" * 60)

    df = pd.DataFrame(resultados)

    caminho_csv = os.path.join(
        config.pasta_resultados,
        "resultados_mofo.csv"
    )

    df.to_csv(caminho_csv, index=False, encoding="utf-8-sig")

    print("\n===== FINALIZADO =====")
    print(f"CSV salvo em: {caminho_csv}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Detector de mofo em alimentos usando GMM, remoção de fundo, "
            "textura, morfologia e GLCM."
        )
    )
    parser.add_argument("entrada", help="Imagem ou pasta de imagens.")
    parser.add_argument("--saida", default="resultados", help="Pasta de saída.")
    parser.add_argument(
        "--largura",
        type=int,
        default=900,
        help="Largura máxima da imagem.",
    )
    parser.add_argument(
        "--area-min",
        type=int,
        default=30,
        help="Área mínima das manchas detectadas.",
    )
    parser.add_argument(
        "--gmm-k",
        type=int,
        default=5,
        help="Número de componentes do GMM para segmentar mofo.",
    )
    parser.add_argument(
        "--gmm-k-alimento",
        type=int,
        default=5,
        help="Número de componentes do GMM para segmentar alimento.",
    )
    args = parser.parse_args()

    config = ConfigDetector(
        largura_maxima=args.largura,
        pasta_resultados=args.saida,
        area_min_componente=args.area_min,
        gmm_k_alimento=args.gmm_k_alimento,
        gmm_k_mofo=args.gmm_k,
    )
    executar(args.entrada, config)
