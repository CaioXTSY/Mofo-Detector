"""Servidor Flask para visualizar a avaliacao do detector."""

import json
import os
from pathlib import Path

from flask import Flask, abort, render_template_string, request, send_from_directory


RAIZ = Path(__file__).resolve().parent
PASTA_RESULTADOS = RAIZ / os.environ.get("PASTA_AVALIACAO", "resultados_avaliacao")
JSON_AVALIACAO = PASTA_RESULTADOS / "avaliacao.json"

app = Flask(__name__)


TEMPLATE = """
<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Painel de Avaliação - Detector de Mofo</title>
  <style>
    :root {
      --bg: #f5f8f4;
      --card: #ffffff;
      --dark: #174a36;
      --muted: #60716a;
      --line: #d2ded5;
      --green: #84b96f;
      --orange: #e39443;
      --red: #d85c5c;
      --blue: #5b93ad;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: #213b31;
      font-family: Arial, Helvetica, sans-serif;
    }
    header {
      padding: 28px 36px 18px;
      background: #eef5ee;
      border-bottom: 1px solid var(--line);
    }
    h1 {
      margin: 0 0 8px;
      color: var(--dark);
      font-size: 30px;
    }
    .sub {
      color: var(--muted);
      font-size: 14px;
    }
    main { padding: 24px 36px 40px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
    }
    .metric-label {
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 8px;
    }
    .metric-value {
      color: var(--dark);
      font-size: 28px;
      font-weight: 800;
    }
    .two-cols {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
      margin-bottom: 18px;
    }
    h2 {
      margin: 0 0 14px;
      color: var(--dark);
      font-size: 20px;
    }
    .matrix {
      display: grid;
      grid-template-columns: 140px repeat(2, 1fr);
      gap: 8px;
      align-items: stretch;
    }
    .matrix div {
      border-radius: 12px;
      padding: 12px;
      text-align: center;
      background: #eef4ee;
      font-weight: 700;
    }
    .matrix .head { color: var(--dark); background: #dcebd8; }
    .matrix .ok { background: #dbeed4; }
    .matrix .bad { background: #f7d9d6; }
    .matrix small {
      display: block;
      margin-top: 4px;
      color: var(--muted);
      font-weight: 400;
    }
    .bars { display: grid; gap: 12px; }
    .bar-row {
      display: grid;
      grid-template-columns: 90px 1fr 58px;
      gap: 10px;
      align-items: center;
    }
    .bar-bg {
      height: 16px;
      border-radius: 999px;
      overflow: hidden;
      background: #e8eee9;
    }
    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--green), var(--dark));
    }
    .filters {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin: 14px 0 18px;
    }
    .filters a {
      text-decoration: none;
      color: var(--dark);
      border: 1px solid var(--line);
      background: white;
      padding: 8px 12px;
      border-radius: 999px;
      font-size: 13px;
    }
    .filters a.active {
      background: var(--dark);
      color: white;
      border-color: var(--dark);
    }
    .cases {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(330px, 1fr));
      gap: 16px;
    }
    .case img {
      width: 100%;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: #f2f2f2;
      cursor: zoom-in;
      transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .case img:hover {
      transform: translateY(-1px);
      box-shadow: 0 10px 28px rgba(23, 74, 54, 0.16);
    }
    .case-title {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: center;
      margin-bottom: 10px;
    }
    .case-title strong {
      color: var(--dark);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .badge {
      border-radius: 999px;
      color: white;
      padding: 5px 9px;
      font-size: 12px;
      font-weight: 800;
      min-width: 38px;
      text-align: center;
    }
    .VP, .VN { background: var(--green); }
    .FP { background: var(--orange); }
    .FN, .ERRO { background: var(--red); }
    .meta {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.55;
      margin-top: 10px;
    }
    .note {
      margin-top: 14px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }
    .zoom-modal {
      position: fixed;
      inset: 0;
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 50;
      padding: 28px;
      background: rgba(12, 31, 24, 0.82);
    }
    .zoom-modal.open { display: flex; }
    .zoom-content {
      width: min(96vw, 1600px);
      max-height: 94vh;
      background: white;
      border-radius: 18px;
      padding: 14px;
      box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
    }
    .zoom-header {
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: center;
      padding: 4px 4px 12px;
      color: var(--dark);
      font-weight: 800;
    }
    .zoom-close {
      border: 0;
      border-radius: 999px;
      padding: 8px 12px;
      color: white;
      background: var(--dark);
      font-weight: 800;
      cursor: pointer;
    }
    .zoom-image {
      display: block;
      width: 100%;
      max-height: calc(94vh - 78px);
      object-fit: contain;
      border-radius: 12px;
      background: #f2f2f2;
    }
    @media (max-width: 900px) {
      .grid, .two-cols { grid-template-columns: 1fr; }
      main, header { padding-left: 18px; padding-right: 18px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Painel de Avaliação do Detector de Mofo</h1>
    <div class="sub">
      Dataset: {{ dados.dataset }} · Gerado em: {{ dados.gerado_em }} ·
      {{ metricas.total }} imagens · Modo positivo: {{ dados.modo_positivo or "qualquer_suspeita" }}
    </div>
  </header>

  <main>
    <section class="grid">
      <div class="card">
        <div class="metric-label">Acurácia</div>
        <div class="metric-value">{{ pct(metricas.acuracia) }}</div>
      </div>
      <div class="card">
        <div class="metric-label">Precisão</div>
        <div class="metric-value">{{ pct(metricas.precisao) }}</div>
      </div>
      <div class="card">
        <div class="metric-label">Recall</div>
        <div class="metric-value">{{ pct(metricas.recall) }}</div>
      </div>
      <div class="card">
        <div class="metric-label">F1-score</div>
        <div class="metric-value">{{ pct(metricas.f1_score) }}</div>
      </div>
    </section>

    <section class="two-cols">
      <div class="card">
        <h2>Matriz de confusão</h2>
        <div class="matrix">
          <div></div>
          <div class="head">Previsto com mofo</div>
          <div class="head">Previsto sem mofo</div>
          <div class="head">Real com mofo</div>
          <div class="ok">{{ metricas.vp }}<small>VP</small></div>
          <div class="bad">{{ metricas.fn }}<small>FN</small></div>
          <div class="head">Real sem mofo</div>
          <div class="bad">{{ metricas.fp }}<small>FP</small></div>
          <div class="ok">{{ metricas.vn }}<small>VN</small></div>
        </div>
      </div>

      <div class="card">
        <h2>Métricas</h2>
        <div class="bars">
          {% for nome, valor in barras %}
          <div class="bar-row">
            <strong>{{ nome }}</strong>
            <div class="bar-bg">
              <div class="bar-fill" style="width: {{ (valor * 100)|round(1) }}%"></div>
            </div>
            <span>{{ pct(valor) }}</span>
          </div>
          {% endfor %}
        </div>
        <div class="note">
          Positivo = imagem com mofo. FP indica imagem sem mofo marcada como suspeita.
          FN indica imagem com mofo classificada como sem mofo aparente.
          No modo "possivel", somente "ALIMENTO COM POSSÍVEL MOFO" entra como positivo.
        </div>
      </div>
    </section>

    <section class="card">
      <h2>Casos para inspeção</h2>
      <div class="filters">
        {% for chave, label in filtros %}
          <a href="/?filtro={{ chave }}" class="{{ 'active' if filtro == chave else '' }}">
            {{ label }} ({{ contagens_filtro[chave] }})
          </a>
        {% endfor %}
      </div>
      <div class="cases">
        {% for caso in casos %}
        <article class="card case">
          <div class="case-title">
            <strong title="{{ caso.arquivo }}">{{ caso.arquivo }}</strong>
            <span class="badge {{ caso.resultado_confusao }}">{{ caso.resultado_confusao }}</span>
          </div>
          {% if caso.visualizacao %}
            <img
              src="/arquivos/{{ caso.visualizacao }}"
              alt="Resultado {{ caso.arquivo }}"
              data-zoom-title="{{ caso.arquivo }} · {{ caso.resultado_confusao }}"
            >
          {% else %}
            <div class="meta">Sem visualização: {{ caso.erro }}</div>
          {% endif %}
          <div class="meta">
            Real: {{ label_classe(caso.rotulo_real) }} ·
            Previsto: {{ label_classe(caso.rotulo_previsto) }}<br>
            Classificação: {{ caso.classificacao or "-" }}<br>
            Área suspeita/alimento:
            {{ "%.2f"|format(caso.area_suspeita_pct_alimento or 0) }}% ·
            Manchas: {{ caso.numero_manchas or 0 }}<br>
            GLCM contraste: {{ "%.4f"|format(caso.contraste_glcm or 0) }} ·
            energia: {{ "%.4f"|format(caso.energia_glcm or 0) }}
          </div>
        </article>
        {% endfor %}
      </div>
    </section>
  </main>
  <div class="zoom-modal" id="zoomModal" aria-hidden="true">
    <div class="zoom-content" role="dialog" aria-modal="true" aria-label="Visualização ampliada">
      <div class="zoom-header">
        <span id="zoomTitle">Resultado</span>
        <button class="zoom-close" type="button" id="zoomClose">Fechar</button>
      </div>
      <img class="zoom-image" id="zoomImage" src="" alt="">
    </div>
  </div>
  <script>
    const modal = document.getElementById('zoomModal');
    const zoomImage = document.getElementById('zoomImage');
    const zoomTitle = document.getElementById('zoomTitle');
    const closeButton = document.getElementById('zoomClose');

    function openZoom(img) {
      zoomImage.src = img.src;
      zoomImage.alt = img.alt;
      zoomTitle.textContent = img.dataset.zoomTitle || img.alt || 'Resultado';
      modal.classList.add('open');
      modal.setAttribute('aria-hidden', 'false');
      document.body.style.overflow = 'hidden';
    }

    function closeZoom() {
      modal.classList.remove('open');
      modal.setAttribute('aria-hidden', 'true');
      zoomImage.src = '';
      document.body.style.overflow = '';
    }

    document.querySelectorAll('.case img').forEach((img) => {
      img.addEventListener('click', () => openZoom(img));
    });
    closeButton.addEventListener('click', closeZoom);
    modal.addEventListener('click', (event) => {
      if (event.target === modal) closeZoom();
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && modal.classList.contains('open')) closeZoom();
    });
  </script>
</body>
</html>
"""


def carregar_dados():
    if not JSON_AVALIACAO.exists():
        abort(
            404,
            description=(
                "avaliacao.json nao encontrado. Rode: "
                "python avaliar_dataset.py --dataset Dataset"
            ),
        )
    return json.loads(JSON_AVALIACAO.read_text(encoding="utf-8"))


def pct(valor):
    return f"{valor * 100:.1f}%"


def label_classe(valor):
    return {
        "com_mofo": "Com mofo",
        "sem_mofo": "Sem mofo",
        "erro": "Erro",
    }.get(valor, valor)


@app.route("/")
def index():
    dados = carregar_dados()
    filtro = request.args.get("filtro", "todos")
    casos = dados["casos"]

    filtros = [
        ("todos", "Todos"),
        ("erros", "Erros"),
        ("FP", "Falsos positivos"),
        ("FN", "Falsos negativos"),
        ("VP", "Acertos com mofo"),
        ("VN", "Acertos sem mofo"),
    ]
    contagens_filtro = {
        "todos": len(casos),
        "erros": sum(1 for caso in casos if not caso.get("acertou")),
        "FP": sum(1 for caso in casos if caso.get("resultado_confusao") == "FP"),
        "FN": sum(1 for caso in casos if caso.get("resultado_confusao") == "FN"),
        "VP": sum(1 for caso in casos if caso.get("resultado_confusao") == "VP"),
        "VN": sum(1 for caso in casos if caso.get("resultado_confusao") == "VN"),
    }

    if filtro == "erros":
        casos_filtrados = [caso for caso in casos if not caso.get("acertou")]
    elif filtro in {"FP", "FN", "VP", "VN"}:
        casos_filtrados = [
            caso for caso in casos if caso.get("resultado_confusao") == filtro
        ]
    else:
        filtro = "todos"
        casos_filtrados = casos

    metricas = dados["metricas"]
    barras = [
        ("Acurácia", metricas["acuracia"]),
        ("Precisão", metricas["precisao"]),
        ("Recall", metricas["recall"]),
        ("F1", metricas["f1_score"]),
    ]

    return render_template_string(
        TEMPLATE,
        dados=dados,
        metricas=metricas,
        barras=barras,
        casos=casos_filtrados,
        filtros=filtros,
        filtro=filtro,
        contagens_filtro=contagens_filtro,
        pct=pct,
        label_classe=label_classe,
    )


@app.route("/arquivos/<path:caminho>")
def arquivos(caminho):
    return send_from_directory(PASTA_RESULTADOS, caminho)


if __name__ == "__main__":
    app.run(debug=True)
