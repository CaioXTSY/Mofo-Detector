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

1. **Pré-processamento:** carregamento, redimensionamento, configuração e funções compartilhadas de GMM e morfologia.
2. **Remoção do fundo e segmentação do alimento:** máscara inicial com GMM usando HSV, LAB e posição, refinada com `rembg`.
3. **Detecção e pós-processamento do mofo:** análise de cor e textura, seleção de regiões suspeitas e remoção de falsos positivos.
4. **Extração de características e classificação:** área, número de manchas, GLCM e classificação baseada em regras.
5. **Apresentação dos resultados:** geração das figuras, métricas, CSV e interface de linha de comando.

## Saídas

Os resultados são salvos na pasta configurada, por padrão `resultados/`:

- imagens com máscaras, overlay e métricas;
- `resultados_mofo.csv` com os dados de cada imagem.

## Estrutura

- `mofo.py`: ponto de entrada mínimo que inicia o programa.
- `mofo_detector/preprocessamento.py`: etapa 1.
- `mofo_detector/segmentacao_alimento.py`: etapa 2.
- `mofo_detector/deteccao_mofo.py`: etapa 3.
- `mofo_detector/caracteristicas_classificacao.py`: etapa 4.
- `mofo_detector/resultados.py`: etapa 5 e coordenação do pipeline.

