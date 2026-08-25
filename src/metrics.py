import math
import numpy as np


def hit_rate_at_k(
    recomendaciones,
    relevantes,
    k=10
):

    recomendadas = {
        pelicula_id
        for pelicula_id, _ in recomendaciones[:k]
    }

    if not relevantes:
        return 0.0

    aciertos = len(
        recomendadas.intersection(relevantes)
    )

    return 1.0 if aciertos > 0 else 0.0


def precision_at_k(
    recomendaciones,
    relevantes,
    k=10
):

    recomendadas = {
        pelicula_id
        for pelicula_id, _ in recomendaciones[:k]
    }

    if k == 0:
        return 0.0

    aciertos = len(
        recomendadas.intersection(relevantes)
    )

    return aciertos / k


def recall_at_k(
    recomendaciones,
    relevantes,
    k=10
):

    if not relevantes:
        return 0.0

    recomendadas = {
        pelicula_id
        for pelicula_id, _ in recomendaciones[:k]
    }

    aciertos = len(
        recomendadas.intersection(relevantes)
    )

    return aciertos / len(relevantes)


def ndcg_at_k(
    recomendaciones,
    ratings_relevantes,
    k=10
):

    if not ratings_relevantes:
        return 0.0

    relevancias = []

    for pelicula_id, _ in recomendaciones[:k]:

        rating = ratings_relevantes.get(
            pelicula_id,
            0
        )

        relevancia = max(
            0,
            rating - 3
        )

        relevancias.append(
            relevancia
        )

    dcg = 0.0

    for posicion, relevancia in enumerate(
        relevancias,
        start=1
    ):

        if relevancia > 0:

            dcg += (
                (2 ** relevancia - 1)
                / math.log2(posicion + 1)
            )

    mejores = sorted(
        [
            max(0, rating - 3)
            for rating in ratings_relevantes.values()
        ],
        reverse=True
    )[:k]

    idcg = 0.0

    for posicion, relevancia in enumerate(
        mejores,
        start=1
    ):

        if relevancia > 0:

            idcg += (
                (2 ** relevancia - 1)
                / math.log2(posicion + 1)
            )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def catalog_coverage(
    recomendaciones_por_usuario,
    cantidad_peliculas_catalogo
):

    peliculas_recomendadas = set()

    for recomendaciones in recomendaciones_por_usuario:

        for pelicula_id, _ in recomendaciones:

            peliculas_recomendadas.add(
                pelicula_id
            )

    if cantidad_peliculas_catalogo == 0:
        return 0.0

    return (
        len(peliculas_recomendadas)
        / cantidad_peliculas_catalogo
    )


def intra_list_diversity(
    recomendaciones,
    generos_por_pelicula
):

    peliculas = [
        pelicula_id
        for pelicula_id, _
        in recomendaciones
    ]

    if len(peliculas) < 2:
        return 0.0

    diversidades = []

    for i in range(len(peliculas)):

        generos_a = generos_por_pelicula.get(
            peliculas[i],
            set()
        )

        for j in range(i + 1, len(peliculas)):

            generos_b = generos_por_pelicula.get(
                peliculas[j],
                set()
            )

            union = generos_a.union(generos_b)

            if not union:
                distancia = 0.0

            else:

                interseccion = (
                    generos_a.intersection(
                        generos_b
                    )
                )

                distancia = 1 - (
                    len(interseccion)
                    / len(union)
                )

            diversidades.append(
                distancia
            )

    if not diversidades:
        return 0.0

    return float(
        np.mean(diversidades)
    )


def novelty(
    recomendaciones,
    popularidad_peliculas,
    total_ratings
):

    if not recomendaciones:
        return 0.0

    valores = []

    for pelicula_id, _ in recomendaciones:

        popularidad = (
            popularidad_peliculas.get(
                pelicula_id,
                0
            )
        )

        if popularidad <= 0:
            continue

        probabilidad = (
            popularidad
            / total_ratings
        )

        valores.append(
            -math.log2(probabilidad)
        )

    if not valores:
        return 0.0

    return float(
        np.mean(valores)
    )