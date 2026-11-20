# Experimento B: Mitigación de Homogeneización Algorítmica en Sistemas de Recomendación

Este repositorio contiene la implementación, el benchmark experimental y la validación estadística de una estrategia de mitigación de la homogeneización y cámaras de eco en sistemas de recomendación basados en filtrado colaborativo por usuarios (*User-Based Collaborative Filtering*).

El proyecto evalúa el compromiso (*trade-off*) entre la precisión tradicional del recomendador y la diversificación/serendipia de las recomendaciones mediante un mecanismo de re-ranking con penalización cuadrática por similitud de perfil.

---

## Tabla de Contenidos

1. [Descripción General](#descripción-general)
2. [Estructura del Repositorio](#estructura-del-repositorio)
3. [Mecanismo de Mitigación](#mecanismo-de-mitigación)
4. [Métricas Evaluadas](#métricas-evaluadas)
5. [Requisitos Previos](#requisitos-previos)
6. [Instalación](#instalación)
7. [Ejecución del Experimento](#ejecución-del-experimento)
8. [Resumen Ejecutivo de Resultados](#resumen-ejecutivo-de-resultados)
9. [Reporte Completo de Resultados](#reporte-completo-de-resultados)

---

## Descripción General

Los sistemas de recomendación colaborativos estándar optimizan métricas de precisión explotando patrones de consumo previos. Si bien esto maximiza la relevancia inmediata percibida, suele generar dos efectos adversos documentados:

1. **Homogeneización del consumo**: sobreexposición de ítems pertenecientes a los mismos géneros o categorías ya consumidos.
2. **Degradación de la serendipia**: reducción sistemática de hallazgos novedosos pero potencialmente relevantes fuera de la zona de confort del usuario.

El **Experimento B** implementa un modelo de vecinos más cercanos (*k-Nearest Neighbors*) sobre una matriz usuario-ítem dispersa y aplica un re-escalado dinámico mediante un parámetro de penalización $\lambda \ge 0$.

---

## Estructura del Repositorio

```text
experimento-B/
├── data/
│   ├── movies.csv             # Catálogo de películas (movieId, title, genres)
│   └── ratings.csv            # Valoraciones históricas (userId, movieId, rating, timestamp)
├── results/
│   ├── resultados_experimento.csv          # Métricas promedio por valor de lambda
│   └── comparaciones_estadisticas.csv      # Contrastes de Wilcoxon pareados vs. baseline
├── src/
│   ├── data.py                # Carga, saneamiento, particionado train/test e indexación
│   ├── recommender.py         # Matriz dispersa CSR, NeighborModel, perfilado y re-ranking
│   ├── metrics.py             # Fórmulas de precisión, ranking, cobertura y diversidad
│   ├── evaluation.py          # Pipeline de evaluación por usuario y contrastes estadísticos
│   └── experiment.py          # Orquestador del benchmark paramétrico
├── main.py                    # Punto de entrada de ejecución del benchmark
├── requirements.txt           # Dependencias del proyecto
├── RESULTS.md                 # Registro técnico y análisis detallado del experimento
└── README.md                  # Documentación principal del repositorio
```

---

## Mecanismo de Mitigación

El pipeline opera en dos etapas:

1. **Puntaje Colaborativo Base**:
   Para un usuario $u$, se identifican sus $N$ vecinos más similares mediante similitud coseno sobre la matriz de ratings normalizada en norma $L_2$. El puntaje inicial de un ítem $i$ no visto se define como:
   $$\text{score}_{\text{base}}(u, i) = \sum_{v \in \mathcal{N}(u)} \text{sim}(u, v) \cdot r_{v, i}$$

2. **Normalización Min-Max y Re-ranking**:
   Los puntajes base se normalizan a la escala $[0, 1]$. Posteriormente se aplica la función de penalización cuadrática con respecto a la similitud de género entre el ítem y el perfil histórico del usuario $\text{sim}_{\text{género}}(i, \mathcal{P}_u)$:
   $$\text{score}_{\text{final}}(u, i) = \text{score}_{\text{norm}}(u, i) - \lambda \cdot \left(\text{sim}_{\text{género}}(i, \mathcal{P}_u)\right)^2$$

- **$\lambda = 0.0$ (Baseline)**: recomendador colaborativo estándar sin penalización.
- **$\lambda > 0.0$ (Mitigación)**: penaliza progresivamente aquellos ítems que saturan las preferencias ya dominantes del usuario, favoreciendo ítems de alta afinidad colaborativa pertenecientes a géneros periféricos o complementarios.

---

## Métricas Evaluadas

- **Precisión y Ranking**:
  - `Hit Rate@K`: proporción de usuarios con al menos un acierto relevante en el top-$K$.
  - `Precision@K`: proporción de recomendaciones en el top-$K$ que resultaron relevantes.
  - `Recall@K`: proporción de ítems relevantes en el test set recuperados dentro del top-$K$.
  - `NDCG@K`: ganancia acumulada descontada normalizada, ponderando la posición del ranking.
- **Diversidad, Novedad y Exploración**:
  - `Intra-List Diversity (ILD)`: distancia media de Jaccard entre los géneros de los ítems recomendados dentro de la lista.
  - `Serendipity@K`: distancia complementaria ($1 - \text{similitud}$) entre las recomendaciones y el perfil de consumo histórico del usuario.
  - `Novelty`: auto-información esperada basada en la popularidad global inversa ($-\log_2 P(i)$).
  - `Catalog Coverage`: fracción del catálogo total explorada al menos una vez en las recomendaciones agregadas.

---

## Requisitos Previos

- Python 3.10 o superior (probado en Python 3.11).
- Administrador de paquetes `pip`.

---

## Instalación

1. **Clonar o descargar el repositorio**:
   ```bash
   git clone <URL_DEL_REPOSITORIO>
   cd experimento-B
   ```

2. **Crear y activar un entorno virtual**:
   - En Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - En Windows (Command Prompt):
     ```cmd
     python -m venv .venv
     .venv\Scripts\activate.bat
     ```
   - En Linux / macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar dependencias**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Ejecución del Experimento

Para ejecutar el experimento completo con los parámetros predeterminados:

```bash
python main.py
```

### Configuración de Parámetros

Los parámetros del benchmark pueden ajustarse directamente en `main.py` (líneas 22-34):

| Parámetro | Valor por defecto | Descripción |
|---|---|---|
| `K` | `10` | Longitud de la lista de recomendación evaluada |
| `NEIGHBOR_COUNT` | `50` | Número de vecinos considerados en el vecindario colaborativo |
| `EVALUATION_USERS` | `1000` | Número de usuarios del conjunto de prueba evaluados |
| `LAMBDA_VALUES` | `[0.0, 0.25, 0.5, 1.0, 2.0]` | Valores del factor de penalización evaluados |

La ejecución actualizará automáticamente los archivos de resultados en el directorio `results/`.

---

## Resumen Ejecutivo de Resultados

A continuación se presentan los resultados consolidados para una muestra representativa de 1.000 usuarios con $K=10$:

| $\lambda$ | Hit Rate@10 | Precision@10 | Recall@10 | NDCG@10 | Diversidad (ILD) | Serendipia@10 | Novedad | Cobertura |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.00** *(Baseline)* | **0.9430** | **0.4155** | **0.1555** | **0.3682** | 0.7817 | 0.4746 | 9.5138 | 1.15% |
| **0.25** | 0.9390 | 0.3975 | 0.1498 | 0.3453 | 0.8119 | 0.5367 | 9.4745 | 1.04% |
| **0.50** | 0.9240 | 0.3715 | 0.1385 | 0.3156 | 0.8271 | 0.5885 | 9.4843 | 0.95% |
| **1.00** | 0.8870 | 0.3179 | 0.1185 | 0.2635 | 0.8324 | 0.6593 | 9.5456 | 0.89% |
| **2.00** | 0.8080 | 0.2423 | 0.0840 | 0.1995 | **0.8324** | **0.7386** | **9.7073** | 0.92% |

### Conclusiones Principales

1. **Efecto de la Mitigación**: La introducción del término de penalización cuadrática logra aumentos sistemáticos y estadísticamente significativos ($p < 10^{-140}$) en **Serendipia** (de 0.4746 a 0.7386) y en **Diversidad intra-lista** (de 0.7817 a 0.8324).
2. **Punto de Operación Óptimo ($\lambda = 0.25$)**: Mantiene un `Hit Rate@10` prácticamente indistinguible del baseline (93.9% vs. 94.3%, $p = 0.285$, no significativo) mientras incrementa la serendipia en un **+13.1%** ($p < 10^{-148}$) y la diversidad intra-lista en un **+3.9%** ($p < 10^{-79}$).
3. **Regímenes Altos ($\lambda \ge 1.0$)**: Se observa una penalización pronunciada en la precisión (caída del 41.7% en NDCG@10 para $\lambda=2.0$), lo que delimita la frontera de Pareto del modelo.

---

## Reporte Completo de Resultados

Para consultar el análisis estadístico inferencial completo (pruebas de rangos con signo de Wilcoxon, valores p, tablas por métrica y discusión del trade-off), revise:

👉 **[Registro Detallado del Experimento (RESULTS.md)](RESULTS.md)**
