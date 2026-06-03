import argparse

from mofo_detector.config import ConfigDetector
from mofo_detector.pipeline import executar


def main():
    parser = argparse.ArgumentParser(
        description="Detector de mofo em alimentos usando GMM, remoção de fundo, textura, morfologia e GLCM."
    )

    parser.add_argument(
        "entrada",
        help="Imagem ou pasta de imagens."
    )

    parser.add_argument(
        "--saida",
        default="resultados",
        help="Pasta de saída."
    )

    parser.add_argument(
        "--largura",
        type=int,
        default=900,
        help="Largura máxima da imagem."
    )

    parser.add_argument(
        "--area-min",
        type=int,
        default=30,
        help="Área mínima das manchas detectadas."
    )

    parser.add_argument(
        "--gmm-k",
        type=int,
        default=5,
        help="Número de componentes do GMM para segmentar mofo."
    )

    parser.add_argument(
        "--gmm-k-alimento",
        type=int,
        default=5,
        help="Número de componentes do GMM para segmentar alimento."
    )

    args = parser.parse_args()

    config = ConfigDetector(
        largura_maxima=args.largura,
        pasta_resultados=args.saida,
        area_min_componente=args.area_min,
        gmm_k_alimento=args.gmm_k_alimento,
        gmm_k_mofo=args.gmm_k
    )

    executar(args.entrada, config)
