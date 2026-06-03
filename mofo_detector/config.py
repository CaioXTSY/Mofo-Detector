from dataclasses import dataclass

@dataclass
class ConfigDetector:
    largura_maxima: int = 900
    pasta_resultados: str = "resultados"
    kernel_alimento: int = 9
    kernel_mofo: int = 3
    kernel_erosao_alimento: int = 3
    iteracoes_erosao_alimento: int = 1
    area_min_componente: int = 30
    area_min_pre_mofo: int = 6
    area_max_frac_alimento: float = 0.45
    gmm_k_alimento: int = 5
    gmm_k_mofo: int = 4
    gmm_max_pixels_treino: int = 20000
    gmm_textura_min: int = 12
    gmm_score_mofo_min: float = 0.16
    gmm_frac_suspeita_min: float = 0.12
    margem_fundo_frac: float = 0.05
    limiar_alpha_fundo: int = 16
    
