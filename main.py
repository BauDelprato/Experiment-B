from src.data import (
    load_ratings,
    load_movies,
    split_data,
    create_indices
)

from src.recommender import (
    create_user_item_matrix,
    NeighborModel
)

from src.experiment import (
    run_experiment
)


# ==================================================
# EXPERIMENT CONFIGURATION
# ==================================================

K = 10

NEIGHBOR_COUNT = 50

EVALUATION_USERS = 1000

LAMBDA_VALUES = [
    0.0,
    0.25,
    0.5,
    1.0,
    2.0
]


# ==================================================
# 1. LOAD DATASET
# ==================================================

ratings = load_ratings()
movies = load_movies()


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

train, test = split_data(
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
# 3. USER-ITEM MATRIX
# ==================================================

(
    matrix,
    users,
    movie_ids
) = create_user_item_matrix(
    train
)


print("\nMATRIZ USUARIO-PELÍCULA")
print("-" * 70)

print(
    f"Usuarios:            "
    f"{matrix.shape[0]:,}"
)

print(
    f"Películas:           "
    f"{matrix.shape[1]:,}"
)

print(
    f"Ratings almacenados: "
    f"{matrix.nnz:,}"
)


# ==================================================
# 4. PREPARE INDICES
# ==================================================

print("\nPREPARANDO ÍNDICES...")
print("-" * 70)

(
    ratings_by_user,
    movies_by_user
) = create_indices(
    train
)


# ==================================================
# 5. NEIGHBOR MODEL
# ==================================================

print("\nPREPARANDO MODELO DE VECINOS...")
print("-" * 70)

neighbor_model = NeighborModel(
    matrix=matrix,
    neighbor_count=NEIGHBOR_COUNT
)

print(
    f"Vecinos considerados: "
    f"{NEIGHBOR_COUNT}"
)


# ==================================================
# 6. RUN EXPERIMENT
# ==================================================

print("\nEJECUTANDO EXPERIMENTOS")
print("-" * 70)

(
    results,
    comparisons,
    detailed_results
) = run_experiment(
    train=train,
    test=test,
    matrix=matrix,
    users=users,
    neighbor_model=neighbor_model,
    ratings_by_user=ratings_by_user,
    movies_by_user=movies_by_user,
    movies=movies,
    neighbor_count=NEIGHBOR_COUNT,
    k=K,
    lambda_values=LAMBDA_VALUES,
    max_users=EVALUATION_USERS
)


# ==================================================
# 7. SHOW RESULTS
# ==================================================

print("\n" + "=" * 70)
print("RESULTADOS DEL EXPERIMENTO")
print("=" * 70)

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==================================================
# 8. STATISTICAL ANALYSIS
# ==================================================

print("\n" + "=" * 70)
print("ANÁLISIS ESTADÍSTICO")
print("=" * 70)

if not comparisons.empty:

    print(
        comparisons.to_string(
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
# 9. SAVE RESULTS
# ==================================================

results.to_csv(
    "results/resultados_experimento.csv",
    index=False
)

comparisons.to_csv(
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
# 10. EXPERIMENT SUMMARY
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
    f"{LAMBDA_VALUES}"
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