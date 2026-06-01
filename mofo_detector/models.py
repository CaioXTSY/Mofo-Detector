from dataclasses import dataclass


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
