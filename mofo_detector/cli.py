import argparse

from mofo_detector.config import ConfigDetector
from mofo_detector.pipeline import executar


def main():
    parser = argparse.ArgumentParser(
        description="Detector de mofo em alimentos usando GrabCut, HSV, morfologia, expansão controlada e GLCM."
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
        "--expansao",
        type=int,
        default=10,
        help="Número de iterações para expandir o mofo para o halo claro/cinza."
    )

    parser.add_argument(
        "--kernel-expansao",
        type=int,
        default=7,
        help="Kernel usado na expansão do halo."
    )

    args = parser.parse_args()

    config = ConfigDetector(
        largura_maxima=args.largura,
        pasta_resultados=args.saida,
        area_min_componente=args.area_min,
        iteracoes_expansao_halo=args.expansao,
        kernel_expansao_halo=args.kernel_expansao
    )

    executar(args.entrada, config)
