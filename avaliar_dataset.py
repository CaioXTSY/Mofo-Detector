"""Avalia o detector no Dataset e salva resultados para o painel Flask."""

import argparse
import os
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from mofo_detector.caracteristicas_classificacao import (
    classificar_mofo,
    contar_manchas,
    extrair_glcm,
)
from mofo_detector.deteccao_mofo import segmentar_mofo
from mofo_detector.preprocessamento import ConfigDetector, redimensionar_imagem
from mofo_detector.resultados import ResultadoMofo, gerar_overlay
from mofo_detector.segmentacao_alimento import segmentar_alimento


RAIZ = Path(__file__).resolve().parent
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif"}
CLASSE_COM_MOFO = "com_mofo"
CLASSE_SEM_MOFO = "sem_mofo"


def normalizar_nome(nome):
    return (
        nome.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ã", "a")
        .replace("ç", "c")
    )


def rotulo_real(caminho, pasta_dataset):
    relativo = caminho.relative_to(pasta_dataset)
    classe = normalizar_nome(relativo.parts[0])

    if "sem" in classe:
        return CLASSE_SEM_MOFO
    if "com" in classe:
        return CLASSE_COM_MOFO

    raise ValueError(f"Nao foi possivel inferir rotulo real: {caminho}")


def rotulo_previsto(classificacao, modo_positivo="qualquer_suspeita"):
    if modo_positivo == "possivel":
        if classificacao == "ALIMENTO COM POSSÍVEL MOFO":
            return CLASSE_COM_MOFO
        return CLASSE_SEM_MOFO

    if classificacao == "SEM MOFO APARENTE":
        return CLASSE_SEM_MOFO
    return CLASSE_COM_MOFO


def tipo_erro(real, previsto):
    if real == CLASSE_COM_MOFO and previsto == CLASSE_COM_MOFO:
        return "VP"
    if real == CLASSE_SEM_MOFO and previsto == CLASSE_SEM_MOFO:
        return "VN"
    if real == CLASSE_SEM_MOFO and previsto == CLASSE_COM_MOFO:
        return "FP"
    return "FN"


def listar_imagens_dataset(pasta_dataset):
    return sorted(
        caminho
        for caminho in pasta_dataset.rglob("*")
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES
    )


def caminho_relativo_web(caminho, pasta_saida):
    return caminho.relative_to(pasta_saida).as_posix()


def calcular_metricas(contagens):
    vp = contagens["VP"]
    vn = contagens["VN"]
    fp = contagens["FP"]
    fn = contagens["FN"]
    total = vp + vn + fp + fn

    def dividir(a, b):
        return float(a / b) if b else 0.0

    precisao = dividir(vp, vp + fp)
    recall = dividir(vp, vp + fn)

    return {
        "total": total,
        "vp": vp,
        "vn": vn,
        "fp": fp,
        "fn": fn,
        "acuracia": dividir(vp + vn, total),
        "precisao": precisao,
        "recall": recall,
        "f1_score": dividir(2 * precisao * recall, precisao + recall),
    }


def salvar_json(caminho, conteudo):
    caminho.write_text(
        json.dumps(conteudo, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def carregar_imagem(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if imagem is not None:
        return imagem

    with Image.open(caminho) as pil:
        rgb = pil.convert("RGB")
        return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def escrever_texto(imagem, texto, origem, escala=0.7, cor=(23, 74, 54)):
    cv2.putText(
        imagem,
        texto,
        origem,
        cv2.FONT_HERSHEY_SIMPLEX,
        escala,
        cor,
        2,
        cv2.LINE_AA,
    )


def com_titulo(imagem, titulo):
    if imagem.ndim == 2:
        imagem = cv2.cvtColor(imagem, cv2.COLOR_GRAY2BGR)
    topo = np.full((46, imagem.shape[1], 3), 245, dtype=np.uint8)
    escrever_texto(topo, titulo, (12, 31), escala=0.72)
    return np.vstack([topo, imagem])


def ajustar_altura(imagem, altura):
    escala = altura / imagem.shape[0]
    largura = max(int(imagem.shape[1] * escala), 1)
    return cv2.resize(imagem, (largura, altura), interpolation=cv2.INTER_AREA)


def salvar_painel(
    imagem,
    mascara_alimento,
    mascara_candidata,
    mascara_mofo,
    resultado,
    caminho_saida,
):
    overlay_rgb = gerar_overlay(imagem, mascara_mofo)
    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    textura_info = np.full((imagem.shape[0], 360, 3), 255, dtype=np.uint8)
    linhas = [
        f"Classificacao:",
        resultado.classificacao,
        "",
        f"Area suspeita/alimento: {resultado.area_suspeita_pct_alimento:.2f}%",
        f"Area alimento/imagem: {resultado.area_alimento_pct_imagem:.2f}%",
        f"Manchas: {resultado.numero_manchas}",
        "",
        f"Contraste: {resultado.contraste_glcm:.4f}",
        f"Energia: {resultado.energia_glcm:.4f}",
    ]

    y = 34
    for linha in linhas:
        escrever_texto(textura_info, linha, (18, y), escala=0.58)
        y += 32

    altura = 280
    paineis = [
        com_titulo(ajustar_altura(imagem, altura), "Original"),
        com_titulo(ajustar_altura(mascara_alimento, altura), "Alimento"),
        com_titulo(ajustar_altura(mascara_candidata, altura), "Candidata"),
        com_titulo(ajustar_altura(mascara_mofo, altura), "Final"),
        com_titulo(ajustar_altura(overlay_bgr, altura), "Overlay"),
        com_titulo(ajustar_altura(textura_info, altura), "Valores"),
    ]
    painel = cv2.hconcat(paineis)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(caminho_saida), painel):
        raise OSError(f"Nao foi possivel salvar: {caminho_saida}")


def analisar_imagem_avaliacao(
    caminho,
    indice,
    total,
    pasta_dataset,
    pasta_saida,
    config,
    modo_positivo,
):
    real = rotulo_real(caminho, pasta_dataset)
    inicio = time.perf_counter()

    try:
        imagem_original = carregar_imagem(caminho)
        if imagem_original is None:
            raise FileNotFoundError(f"Nao foi possivel carregar: {caminho}")

        imagem = redimensionar_imagem(imagem_original, config.largura_maxima)
        mascara_alimento = segmentar_alimento(imagem, config)
        mascara_mofo, textura, mascara_candidata = segmentar_mofo(
            imagem,
            mascara_alimento,
            config,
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
            mascara_mofo,
        )
        resultado = ResultadoMofo(
            imagem=caminho.name,
            classificacao=classificacao,
            area_suspeita_pct_imagem=area_suspeita_pct_imagem,
            area_suspeita_pct_alimento=area_suspeita_pct_alimento,
            area_alimento_pct_imagem=area_alimento_pct_imagem,
            numero_manchas=numero_manchas,
            contraste_glcm=glcm["contraste_glcm"],
            homogeneidade_glcm=glcm["homogeneidade_glcm"],
            energia_glcm=glcm["energia_glcm"],
            correlacao_glcm=glcm["correlacao_glcm"],
        )
        previsto = rotulo_previsto(resultado.classificacao, modo_positivo)
        erro = tipo_erro(real, previsto)
        nome_saida = f"{indice:04d}_{caminho.stem}.png"
        caminho_visualizacao = pasta_saida / "imagens" / nome_saida
        salvar_painel(
            imagem,
            mascara_alimento,
            mascara_candidata,
            mascara_mofo,
            resultado,
            caminho_visualizacao,
        )

        return {
            **asdict(resultado),
            "id": indice,
            "arquivo": caminho.name,
            "caminho_original": caminho.relative_to(RAIZ).as_posix(),
            "rotulo_real": real,
            "rotulo_previsto": previsto,
            "resultado_confusao": erro,
            "acertou": real == previsto,
            "tempo_s": time.perf_counter() - inicio,
            "visualizacao": caminho_relativo_web(caminho_visualizacao, pasta_saida),
        }
    except Exception as exc:
        return {
            "id": indice,
            "arquivo": caminho.name,
            "caminho_original": caminho.relative_to(RAIZ).as_posix(),
            "rotulo_real": real,
            "rotulo_previsto": "erro",
            "resultado_confusao": "ERRO",
            "acertou": False,
            "erro": str(exc),
            "tempo_s": time.perf_counter() - inicio,
            "visualizacao": None,
        }


def avaliar_dataset(
    pasta_dataset,
    pasta_saida,
    limite=None,
    workers=None,
    modo_positivo="qualquer_suspeita",
):
    pasta_dataset = pasta_dataset.resolve()
    pasta_saida = pasta_saida.resolve()
    pasta_imagens = pasta_saida / "imagens"

    if pasta_saida.exists():
        shutil.rmtree(pasta_saida)
    pasta_imagens.mkdir(parents=True, exist_ok=True)

    imagens = listar_imagens_dataset(pasta_dataset)
    if limite:
        imagens = imagens[:limite]

    config = ConfigDetector(pasta_resultados=str(pasta_imagens))
    workers = workers or (os.cpu_count() or 4)
    workers = max(1, int(workers))
    casos = []
    inicio_total = time.perf_counter()

    print(f"Processando {len(imagens)} imagens com {workers} threads.")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futuros = [
            executor.submit(
                analisar_imagem_avaliacao,
                caminho,
                indice,
                len(imagens),
                pasta_dataset,
                pasta_saida,
                config,
                modo_positivo,
            )
            for indice, caminho in enumerate(imagens, start=1)
        ]

        for concluido, futuro in enumerate(as_completed(futuros), start=1):
            caso = futuro.result()
            casos.append(caso)
            print(
                f"[{concluido}/{len(imagens)}] "
                f"{caso['arquivo']} -> {caso['resultado_confusao']}"
            )

    casos.sort(key=lambda item: item["id"])
    contagens = {
        "VP": sum(1 for caso in casos if caso["resultado_confusao"] == "VP"),
        "VN": sum(1 for caso in casos if caso["resultado_confusao"] == "VN"),
        "FP": sum(1 for caso in casos if caso["resultado_confusao"] == "FP"),
        "FN": sum(1 for caso in casos if caso["resultado_confusao"] == "FN"),
    }

    metricas = calcular_metricas(contagens)
    classes = {
        classe: int(sum(1 for caso in casos if caso["rotulo_real"] == classe))
        for classe in (CLASSE_COM_MOFO, CLASSE_SEM_MOFO)
    }
    resumo = {
        "dataset": pasta_dataset.relative_to(RAIZ).as_posix(),
        "saida": pasta_saida.relative_to(RAIZ).as_posix(),
        "gerado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tempo_total_s": time.perf_counter() - inicio_total,
        "workers": workers,
        "modo_positivo": modo_positivo,
        "classes": classes,
        "metricas": metricas,
        "matriz_confusao": {
            "real_com_mofo": {
                "previsto_com_mofo": contagens["VP"],
                "previsto_sem_mofo": contagens["FN"],
            },
            "real_sem_mofo": {
                "previsto_com_mofo": contagens["FP"],
                "previsto_sem_mofo": contagens["VN"],
            },
        },
        "casos": casos,
    }

    salvar_json(pasta_saida / "avaliacao.json", resumo)
    pd.DataFrame(casos).to_csv(
        pasta_saida / "avaliacao.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return resumo


def main():
    parser = argparse.ArgumentParser(
        description="Avalia o detector no Dataset e salva JSON para o painel Flask."
    )
    parser.add_argument("--dataset", default="Dataset", help="Pasta do dataset.")
    parser.add_argument(
        "--saida",
        default="resultados_avaliacao",
        help="Pasta onde os resultados serao salvos.",
    )
    parser.add_argument(
        "--limite",
        type=int,
        default=None,
        help="Opcional: avalia apenas as primeiras N imagens.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Numero de threads. Padrao: todos os nucleos detectados.",
    )
    parser.add_argument(
        "--modo-positivo",
        choices=["qualquer_suspeita", "possivel"],
        default="qualquer_suspeita",
        help=(
            "Como converter as tres classes para binario: "
            "'qualquer_suspeita' conta suspeita leve como positivo; "
            "'possivel' conta apenas ALIMENTO COM POSSÍVEL MOFO."
        ),
    )
    args = parser.parse_args()

    resumo = avaliar_dataset(
        RAIZ / args.dataset,
        RAIZ / args.saida,
        limite=args.limite,
        workers=args.workers,
        modo_positivo=args.modo_positivo,
    )
    metricas = resumo["metricas"]
    print("\n===== RESUMO =====")
    print(f"Total: {metricas['total']}")
    print(f"VP: {metricas['vp']} | VN: {metricas['vn']} | FP: {metricas['fp']} | FN: {metricas['fn']}")
    print(f"Acuracia: {metricas['acuracia']:.3f}")
    print(f"Precisao: {metricas['precisao']:.3f}")
    print(f"Recall: {metricas['recall']:.3f}")
    print(f"F1-score: {metricas['f1_score']:.3f}")
    print(f"JSON: {Path(args.saida) / 'avaliacao.json'}")


if __name__ == "__main__":
    main()
