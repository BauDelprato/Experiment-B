from src.data import (
    cargar_ratings,
    cargar_peliculas,
    separar_datos,
    crear_indices
)

from src.recommender import (
    crear_matriz_usuario_item,
    ModeloVecinos
)

from src.experiment import (
    ejecutar_experimento
)


# ==================================================
# CONFIGURACIÓN DEL EXPERIMENTO
# ==================================================

K = 10

CANTIDAD_VECINOS = 50

USUARIOS_EVALUACION = 1000

LAMBDA_VALORES = [
    0.0,
    0.25,
    0.5,
    1.0,
    2.0
]


# ==================================================
# 1. CARGAR DATASET
# ==================================================

ratings = cargar_ratings()
peliculas = cargar_peliculas()


print("=" * 70)
print("EXPERIMENTO B")
print("SIMULACIÓN ALGORÍTMICA Y MITIGACIÓN")
print("=" * 70)


print("\nDATASET")
print("-" * 70)

print(
    f"Ratings totales: {len(ratings):,}"
)

print(
    f"Usuarios:        "
    f"{ratings['user_id'].nunique():,}"
)

print(
    f"Películas:       "
    f"{ratings['item_id'].nunique():,}"
)


# ==================================================
# 2. TRAIN / TEST
# ==================================================

train, test = separar_datos(
    ratings
)


print("\nDIVISIÓN TRAIN / TEST")
print("-" * 70)

print(
    f"Training: {len(train):,}"
)

print(
    f"Testing:  {len(test):,}"
)


# ==================================================
# 3. MATRIZ USUARIO-PELÍCULA
# ==================================================

(
    matriz,
    usuarios,
    peliculas_ids
) = crear_matriz_usuario_item(
    train
)


print("\nMATRIZ USUARIO-PELÍCULA")
print("-" * 70)

print(
    f"Usuarios:            "
    f"{matriz.shape[0]:,}"
)

print(
    f"Películas:           "
    f"{matriz.shape[1]:,}"
)

print(
    f"Ratings almacenados: "
    f"{matriz.nnz:,}"
)


# ==================================================
# 4. PREPARAR ÍNDICES
# ==================================================

print("\nPREPARANDO ÍNDICES...")
print("-" * 70)

(
    ratings_por_usuario,
    peliculas_por_usuario
) = crear_indices(
    train
)


# ==================================================
# 5. MODELO DE VECINOS
# ==================================================

print("\nPREPARANDO MODELO DE VECINOS...")
print("-" * 70)

modelo_vecinos = ModeloVecinos(
    matriz=matriz,
    cantidad_vecinos=CANTIDAD_VECINOS
)

print(
    f"Vecinos considerados: "
    f"{CANTIDAD_VECINOS}"
)


# ==================================================
# 6. EJECUTAR EXPERIMENTO
# ==================================================

print("\nEJECUTANDO EXPERIMENTOS")
print("-" * 70)

(
    resultados,
    comparaciones,
    resultados_detallados
) = ejecutar_experimento(
    train=train,
    test=test,
    matriz=matriz,
    usuarios=usuarios,
    modelo_vecinos=modelo_vecinos,
    ratings_por_usuario=ratings_por_usuario,
    peliculas_por_usuario=peliculas_por_usuario,
    peliculas=peliculas,
    cantidad_vecinos=CANTIDAD_VECINOS,
    k=K,
    lambda_valores=LAMBDA_VALORES,
    usuarios_maximos=USUARIOS_EVALUACION
)


# ==================================================
# 7. MOSTRAR RESULTADOS
# ==================================================

print("\n" + "=" * 70)
print("RESULTADOS DEL EXPERIMENTO")
print("=" * 70)

print(
    resultados.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==================================================
# 8. ANÁLISIS ESTADÍSTICO
# ==================================================

print("\n" + "=" * 70)
print("ANÁLISIS ESTADÍSTICO")
print("=" * 70)

if not comparaciones.empty:

    print(
        comparaciones.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nINTERPRETACIÓN")
    print("-" * 70)

    print(
        "p < 0.05  → "
        "diferencia estadísticamente significativa"
    )

    print(
        "p >= 0.05 → "
        "no se detecta diferencia estadísticamente significativa"
    )

else:

    print(
        "No hay comparaciones estadísticas disponibles."
    )


# ==================================================
# 9. GUARDAR RESULTADOS
# ==================================================

resultados.to_csv(
    "results/resultados_experimento.csv",
    index=False
)

comparaciones.to_csv(
    "results/comparaciones_estadisticas.csv",
    index=False
)


print("\nRESULTADOS GUARDADOS")
print("-" * 70)

print(
    "results/resultados_experimento.csv"
)

print(
    "results/comparaciones_estadisticas.csv"
)


# ==================================================
# 10. RESUMEN DEL EXPERIMENTO
# ==================================================

print("\n" + "=" * 70)
print("RESUMEN")
print("=" * 70)

print(
    "Baseline:"
)

print(
    "  Lambda = 0.0"
)

print(
    "  Sin penalización de similitud"
)

print(
    "\nMitigación:"
)

print(
    f"  Lambda evaluados = "
    f"{LAMBDA_VALORES}"
)

print(
    "  Penalización de similitud extrema"
)

print(
    "\nObjetivo:"
)

print(
    "  Evaluar si la mitigación aumenta la "
    "diversidad y serendipia"
)

print(
    "  sin degradar significativamente "
    "la precisión."
)


print("\n" + "=" * 70)
print("FIN DEL EXPERIMENTO")
print("=" * 70)