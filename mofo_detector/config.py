from dataclasses import dataclass


@dataclass
class ConfigDetector:
    largura_maxima: int = 900
    pasta_resultados: str = "resultados"
    margem_grabcut: float = 0.04
    iteracoes_grabcut: int = 5
    kernel_alimento: int = 9
    kernel_mofo: int = 5
    iteracoes_expansao_halo: int = 10
    kernel_expansao_halo: int = 7
    area_min_componente: int = 30
    area_max_frac_alimento: float = 0.45
