import numpy as np

def classificar_mofo(area_pct_alimento, numero_manchas, glcm_features, mascara_mofo):
    contraste = glcm_features["contraste_glcm"]
    energia = glcm_features["energia_glcm"]

    if np.count_nonzero(mascara_mofo) == 0:
        return "SEM MOFO APARENTE"

    if area_pct_alimento < 0.30:
        if area_pct_alimento >= 0.20 and numero_manchas >= 1:
            return "SUSPEITA LEVE DE MOFO"

        if contraste > 0.06 and numero_manchas >= 3:
            return "SUSPEITA LEVE DE MOFO"

        return "SEM MOFO APARENTE"

    if 0.30 <= area_pct_alimento < 1.20:
        if contraste > 0.025 or numero_manchas >= 2:
            return "SUSPEITA LEVE DE MOFO"
        return "SEM MOFO APARENTE"

    if area_pct_alimento >= 1.20:
        if contraste > 0.02 or energia < 0.985 or numero_manchas >= 1:
            return "ALIMENTO COM POSSÍVEL MOFO"
        return "SUSPEITA LEVE DE MOFO"

    return "SEM MOFO APARENTE"
