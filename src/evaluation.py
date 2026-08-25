import numpy as np

from scipy.stats import wilcoxon

from src.metrics import (
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    catalog_coverage,
    intra_list_diversity,
    novelty
)


def preparar_test(test):

    test_por_usuario = {}

    for usuario_id, grupo in test.groupby("user_id"):

        relevantes = {}
        peliculas = set()

        for fila in grupo.itertuples():

            if fila.rating >= 4.0:

                relevantes[fila.item_id] = (
                    fila.rating
                )

                peliculas.add(
                    fila.item_id
                )

        if relevantes:

            test_por_usuario[usuario_id] = {
                "ratings": relevantes,
                "peliculas": peliculas
            }

    return test_por_usuario


def evaluar_modelo(
    usuarios_evaluacion,
    test_por_usuario,
    recomendador,
    k,
    generos_por_pelicula,
    popularidad_peliculas,
    total_ratings,
    cantidad_peliculas_catalogo
):

    resultados = []

    recomendaciones_todas = []

    for usuario_id in usuarios_evaluacion:

        if usuario_id not in test_por_usuario:
            continue

        recomendaciones = recomendador(
            usuario_id,
            k
        )

        if not recomendaciones:
            continue

        datos_test = test_por_usuario[
            usuario_id
        ]

        relevantes = datos_test[
            "peliculas"
        ]

        ratings_relevantes = datos_test[
            "ratings"
        ]

        resultados.append(
            {
                "user_id": usuario_id,
                "hit_rate": hit_rate_at_k(
                    recomendaciones,
                    relevantes,
                    k
                ),
                "precision": precision_at_k(
                    recomendaciones,
                    relevantes,
                    k
                ),
                "recall": recall_at_k(
                    recomendaciones,
                    relevantes,
                    k
                ),
                "ndcg": ndcg_at_k(
                    recomendaciones,
                    ratings_relevantes,
                    k
                ),
                "diversity": intra_list_diversity(
                    recomendaciones,
                    generos_por_pelicula
                ),
                "novelty": novelty(
                    recomendaciones,
                    popularidad_peliculas,
                    total_ratings
                )
            }
        )

        recomendaciones_todas.append(
            recomendaciones
        )

    if not resultados:
        raise ValueError(
            "No se encontraron usuarios suficientes para evaluar."
        )

    hit_rate = np.mean(
        [
            r["hit_rate"]
            for r in resultados
        ]
    )

    precision = np.mean(
        [
            r["precision"]
            for r in resultados
        ]
    )

    recall = np.mean(
        [
            r["recall"]
            for r in resultados
        ]
    )

    ndcg = np.mean(
        [
            r["ndcg"]
            for r in resultados
        ]
    )

    diversity = np.mean(
        [
            r["diversity"]
            for r in resultados
        ]
    )

    novelty_value = np.mean(
        [
            r["novelty"]
            for r in resultados
        ]
    )

    coverage = catalog_coverage(
        recomendaciones_todas,
        cantidad_peliculas_catalogo
    )

    return {
        "usuarios_evaluados": len(resultados),
        "hit_rate": hit_rate,
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "coverage": coverage,
        "diversity": diversity,
        "novelty": novelty_value,
        "por_usuario": resultados
    }


def comparar_estadisticamente(
    baseline,
    mitigado
):

    baseline_ndcg = np.array(
        [
            resultado["ndcg"]
            for resultado
            in baseline["por_usuario"]
        ]
    )

    mitigado_ndcg = np.array(
        [
            resultado["ndcg"]
            for resultado
            in mitigado["por_usuario"]
        ]
    )

    cantidad = min(
        len(baseline_ndcg),
        len(mitigado_ndcg)
    )

    baseline_ndcg = baseline_ndcg[:cantidad]
    mitigado_ndcg = mitigado_ndcg[:cantidad]

    if cantidad < 2:

        return {
            "estadistico": None,
            "p_value": None,
            "significativo": False
        }

    estadistico, p_value = wilcoxon(
        baseline_ndcg,
        mitigado_ndcg
    )

    return {
        "estadistico": estadistico,
        "p_value": p_value,
        "significativo": p_value < 0.05
    }