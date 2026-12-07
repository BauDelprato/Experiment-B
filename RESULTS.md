# Registro y Análisis de Resultados del Experimento B

Este documento contiene el registro formal, metodológico y estadístico de las simulaciones realizadas en el **Experimento B: Mitigación de Homogeneización Algorítmica en Sistemas de Recomendación Colaborativos**.

---

## 1. Metodología Experimental

### 1.1. Dataset
- **Fuente**: MovieLens 25M Dataset (`ml-25m`).
- **Transacciones totales**: 25.000.095 valoraciones explícitas en escala 0.5 a 5.0 estrellas.
- **Entidades**: 162.541 usuarios únicos y 62.423 películas registradas en el catálogo (59.047 con al menos una valoración).
- **Partición**: 80% entrenamiento (20.000.076 ratings) y 20% prueba (5.000.019 ratings), particionado aleatorio con semilla fija (`random_state=42`) para garantizar reproducibilidad.

### 1.2. Protocolo de Evaluación
- **Conjunto de prueba**: Un ítem se considera **relevante** para un usuario si su rating en el conjunto de prueba es $\ge 4.0$.
- **Muestra evaluada**: 1.000 usuarios con interacciones válidas en el conjunto de prueba.
- **Longitud del ranking**: $K = 10$ recomendaciones por usuario.
- **Tamaño de vecindario ($k$-NN)**: 50 vecinos más cercanos calculados mediante similitud coseno en espacio normalizado $L_2$.

### 1.3. Esquema de Re-ranking
Para cada candidato $i$ generado por los vecinos del usuario $u$:
$$\text{score}_{\text{final}}(u, i) = \text{score}_{\text{norm}}(u, i) - \lambda \cdot \left(\text{sim}_{\text{género}}(i, \mathcal{P}_u)\right)^2$$
donde $\mathcal{P}_u$ representa el vector de distribución de preferencias de género de $u$ construido con los ratings positivos de entrenamiento ($r \ge 3.0$), normalizado en norma euclídea.

Se evaluaron 5 regímenes de penalización:
- $\lambda = 0.00$ (Control / Baseline colaborativo puro).
- $\lambda = 0.25$ (Mitigación moderada).
- $\lambda = 0.50$ (Mitigación media).
- $\lambda = 1.00$ (Mitigación fuerte).
- $\lambda = 2.00$ (Mitigación agresiva).

---

## 2. Resultados Globales por Métrica

Valores medios calculados sobre los 1.000 usuarios de evaluación:

| $\lambda$ | Hit Rate@10 | Precision@10 | Recall@10 | NDCG@10 | ILD (Diversidad) | Serendipia@10 | Novedad | Cobertura |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.00** *(Baseline)* | **0.9430** | **0.4155** | **0.1555** | **0.3682** | 0.7817 | 0.4746 | 9.5138 | 0.0115 (1.15%) |
| **0.25** | 0.9390 | 0.3975 | 0.1498 | 0.3453 | 0.8119 | 0.5367 | 9.4745 | 0.0104 (1.04%) |
| **0.50** | 0.9240 | 0.3715 | 0.1385 | 0.3156 | 0.8271 | 0.5885 | 9.4843 | 0.0095 (0.95%) |
| **1.00** | 0.8870 | 0.3179 | 0.1185 | 0.2635 | 0.8324 | 0.6593 | 9.5456 | 0.0089 (0.89%) |
| **2.00** | 0.8080 | 0.2423 | 0.0840 | 0.1995 | **0.8324** | **0.7386** | **9.7073** | 0.0092 (0.92%) |

---

## 3. Contraste de Hipótesis y Significancia Estadística

Para verificar que las variaciones observadas no se deban al azar, se aplicó la **prueba de rangos con signo de Wilcoxon pareada** (*paired Wilcoxon signed-rank test*) para cada usuario individual entre el baseline ($\lambda = 0.0$) y cada condición de mitigación.

Nivel de significancia adoptado: $\alpha = 0.05$.

### 3.1. Comparación: Baseline ($\lambda = 0.0$) vs. Mitigación $\lambda = 0.25$

| Métrica | Estadístico $W$ | Valor $p$ | Significativo ($\alpha=0.05$) | Interpretación |
|---|:---:|:---:|:---:|---|
| **Hit Rate** | 37.5 | $2.85 \times 10^{-1}$ | **No** | No hay pérdida medible de acierto general en el top 10. |
| **Precision** | 25,986.0 | $3.28 \times 10^{-11}$ | **Sí** | Descenso leve y controlado en precisión (-4.3%). |
| **Recall** | 28,866.0 | $1.00 \times 10^{-7}$ | **Sí** | Descenso leve en cobertura de relevantes (-3.6%). |
| **NDCG** | 114,339.5 | $3.20 \times 10^{-25}$ | **Sí** | Reordenamiento de ítems en las primeras posiciones. |
| **Diversidad (ILD)** | 56,872.0 | $1.32 \times 10^{-80}$ | **Sí** | Aumento sustancial en variedad intra-lista. |
| **Novedad** | 150,776.5 | $2.82 \times 10^{-13}$ | **Sí** | Variación detectable en popularidad de ítems. |
| **Serendipia** | 234.0 | $6.95 \times 10^{-149}$ | **Sí** | Incremento masivo de recomendaciones no redundantes. |

### 3.2. Comparación: Baseline ($\lambda = 0.0$) vs. Mitigación $\lambda = 0.50$

| Métrica | Estadístico $W$ | Valor $p$ | Significativo ($\alpha=0.05$) | Interpretación |
|---|:---:|:---:|:---:|---|
| **Hit Rate** | 119.0 | $9.41 \times 10^{-4}$ | **Sí** | Caída estadísticamente detectable pero moderada (-2.0%). |
| **Precision** | 38,688.5 | $1.10 \times 10^{-28}$ | **Sí** | Reducción de precisión esperada por mayor exploración. |
| **Recall** | 42,350.0 | $5.32 \times 10^{-24}$ | **Sí** | Reducción de recall proporcional. |
| **NDCG** | 89,848.5 | $1.20 \times 10^{-50}$ | **Sí** | Impacto sensible en la posición de ítems obvios. |
| **Diversidad (ILD)** | 66,054.5 | $3.58 \times 10^{-87}$ | **Sí** | Aumento muy marcado de diversidad intra-lista (+5.8%). |
| **Novedad** | 213,002.0 | $1.01 \times 10^{-3}$ | **Sí** | Desplazamiento de distribución de popularidad. |
| **Serendipia** | 16.0 | $9.76 \times 10^{-163}$ | **Sí** | Aumento de +24.0% respecto al baseline. |

### 3.3. Comparación: Baseline ($\lambda = 0.0$) vs. Mitigación $\lambda = 1.00$

| Métrica | Estadístico $W$ | Valor $p$ | Significativo ($\alpha=0.05$) | Interpretación |
|---|:---:|:---:|:---:|---|
| **Hit Rate** | 337.5 | $7.52 \times 10^{-11}$ | **Sí** | Caída significativa de usuarios satisfechos en top 10. |
| **Precision** | 28,109.0 | $2.77 \times 10^{-69}$ | **Sí** | Caída de 23.5% en la tasa de recomendaciones relevantes. |
| **Recall** | 33,286.5 | $1.53 \times 10^{-61}$ | **Sí** | Pérdida de captura de ítems test. |
| **NDCG** | 55,813.0 | $1.62 \times 10^{-87}$ | **Sí** | Penalización severa en métricas de ranking. |
| **Diversidad (ILD)** | 85,366.0 | $1.34 \times 10^{-72}$ | **Sí** | Incremento de diversidad se estabiliza cerca del techo (0.832). |
| **Novedad** | 202,512.0 | $1.74 \times 10^{-7}$ | **Sí** | Mayor presencia de películas menos frecuentes. |
| **Serendipia** | 1.0 | $4.86 \times 10^{-165}$ | **Sí** | Aumento de +38.9% respecto al baseline. |

### 3.4. Comparación: Baseline ($\lambda = 0.0$) vs. Mitigación $\lambda = 2.00$

| Métrica | Estadístico $W$ | Valor $p$ | Significativo ($\alpha=0.05$) | Interpretación |
|---|:---:|:---:|:---:|---|
| **Hit Rate** | 693.0 | $9.87 \times 10^{-28}$ | **Sí** | Caída a 80.8% de hit rate. |
| **Precision** | 13,603.5 | $1.03 \times 10^{-113}$ | **Sí** | Disminución de precisión al 0.2423 (-41.7%). |
| **Recall** | 19,692.0 | $1.34 \times 10^{-104}$ | **Sí** | Disminución drástica del recall. |
| **NDCG** | 27,762.0 | $1.71 \times 10^{-120}$ | **Sí** | Fuerte degradación del ranking relevante. |
| **Diversidad (ILD)** | 100,292.5 | $1.50 \times 10^{-60}$ | **Sí** | Saturación del índice de diversidad (0.8324). |
| **Novedad** | 110,874.0 | $1.49 \times 10^{-52}$ | **Sí** | Novedad máxima registrada (9.7073). |
| **Serendipia** | 0.0 | $3.33 \times 10^{-165}$ | **Sí** | Serendipia máxima registrada (0.7386, +55.6%). |

---

## 4. Discusión Técnica y Análisis de Trade-off

### 4.1. Análisis de la Curva de Compensación (Trade-off)
La relación entre precisión tradicional y serendipia exhibe un comportamiento cóncavo característico de la frontera de Pareto en recomendación multiobjetivo:

1. **Régimen de Mitigación Eficiente ($\lambda \in [0.0, 0.25]$)**:
   - El aumento en la serendipia (+13.1%) y diversidad (+3.9%) se obtiene con un costo insignificante en capacidad de acierto (`Hit Rate` permanece en 93.9%, sin diferencia estadísticamente significativa con $p=0.285$).
   - La precisión desciende ligeramente de 0.4155 a 0.3975, lo que representa una relación costo-beneficio altamente favorable en entornos donde la retención de usuarios depende de evitar la fatiga por recomendación repetitiva.

2. **Régimen de Saturación de Diversidad ($\lambda \ge 0.50$)**:
   - La diversidad intra-lista (`ILD`) experimenta rendimientos decrecientes y se satura en torno a $\approx 0.832$ a partir de $\lambda = 1.0$.
   - En contraste, la penalización a la precisión y al ranking (`NDCG`) se acelera exponencialmente: `NDCG` cae de 0.3682 a 0.1995 en $\lambda=2.0$ (-45.8%).

### 4.2. Recomendación para Producción
En función del objetivo del sistema:
- **Prioridad Máxima de Conversión Inmediata**: Utilizar $\lambda = 0.00$ o $\lambda \le 0.10$.
- **Objetivo de Retención a Largo Plazo y Descubrimiento**: Seleccionar $\lambda = 0.25$. Ofrece el mejor balance empírico, maximizando la exploración sin degradar la probabilidad de que el usuario encuentre contenido de su agrado.
- **Modos de Exploración / "Descubrimiento Semanal"**: Configurar $\lambda = 0.50$ exclusivamente en interfaces o playlists orientadas al descubrimiento explícito.

---

## 5. Trazabilidad de Archivos

Los datos tabulares brutos generados por este benchmark se preservan en:
- `results/resultados_experimento.csv`: Tabla con todas las métricas promedio por valor de $\lambda$.
- `results/comparaciones_estadisticas.csv`: Tabla con los resultados de las pruebas estadísticas de Wilcoxon.
