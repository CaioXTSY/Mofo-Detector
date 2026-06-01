import os
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd

from mofo_detector.classification import classificar_mofo
from mofo_detector.food_segmentation import segmentar_alimento_grabcut
from mofo_detector.glcm import contar_manchas, extrair_glcm
from mofo_detector.image_utils import criar_pasta, listar_imagens, redimensionar_imagem
from mofo_detector.models import ResultadoMofo
from mofo_detector.mold_segmentation import segmentar_mofo
from mofo_detector.visualization import salvar_visualizacao


def analisar_imagem(caminho_imagem, config):
    imagem_original = cv2.imread(caminho_imagem)

    if imagem_original is None:
        raise FileNotFoundError(f"Não foi possível carregar: {caminho_imagem}")

    imagem = redimensionar_imagem(
        imagem_original,
        config.largura_maxima
    )

    mascara_alimento = segmentar_alimento_grabcut(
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
