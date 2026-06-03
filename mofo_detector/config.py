from dataclasses import dataclass

@dataclass
class ConfigDetector:
    largura_maxima: int = 900
    pasta_resultados: str = "resultados"
    kernel_alimento: int = 9
    kernel_mofo: int = 5
    area_min_componente: int = 30
    area_max_frac_alimento: float = 0.45
    gmm_k_alimento: int = 5
    gmm_k_mofo: int = 5
    gmm_max_pixels_treino: int = 120000
    gmm_textura_min: int = 8
    iteracoes_remocao_fundo: int = 5
    margem_fundo_frac: float = 0.05
