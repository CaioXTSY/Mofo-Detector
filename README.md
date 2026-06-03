# Mofo Detector

Detector simples de mofo em imagens de alimentos usando visão computacional clássica.

## Instalação

```bash
pip install -r requirements.txt
```

## Como usar

Analisar uma imagem:

```bash
python mofo.py caminho/para/imagem.jpg
```

Analisar uma pasta:

```bash
python mofo.py caminho/para/pasta --saida resultados
```

Parâmetros úteis:

```bash
python mofo.py imagem.jpg --largura 900 --area-min 30 --gmm-k-alimento 5 --gmm-k 5
```

## Pipeline

1. A imagem é carregada e redimensionada.
2. O alimento recebe uma máscara inicial com GMM usando cor em HSV/LAB e posição dos pixels.
3. A máscara do alimento é refinada com remoção de fundo pela biblioteca `rembg`, usando o canal alfa retornado como máscara.
4. Dentro da área do alimento, outro GMM separa regiões candidatas a mofo usando cor e textura local.
5. A máscara candidata passa por pós-processamento:
   - remoção de cores quentes comuns em frutas;
   - morfologia;
   - filtro por área e formato dos componentes.
6. O sistema calcula métricas:
   - área suspeita;
   - área do alimento;
   - número de manchas;
   - textura GLCM.
7. A classificação final é feita por regras:
   - `SEM MOFO APARENTE`;
   - `SUSPEITA LEVE DE MOFO`;
   - `ALIMENTO COM POSSÍVEL MOFO`.

## Saídas

Os resultados são salvos na pasta configurada, por padrão `resultados/`:

- imagens com máscaras, overlay e métricas;
- `resultados_mofo.csv` com os dados de cada imagem.

## Estrutura

- `mofo.py`: ponto de entrada.
- `mofo_detector/cli.py`: argumentos de linha de comando.
- `mofo_detector/pipeline.py`: fluxo principal da análise.
- `mofo_detector/food_segmentation.py`: segmentação do alimento com GMM e remoção de fundo via `rembg`.
- `mofo_detector/mold_segmentation.py`: segmentação de mofo com GMM.
- `mofo_detector/glcm.py`: extração de textura.
- `mofo_detector/classification.py`: regras de classificação.
