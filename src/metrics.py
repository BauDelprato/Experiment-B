import math
import numpy as np


def hit_rate_at_k(
    recommendations,
    relevant_movies,
    k=10
):

    recommended_movies = {
        movie_id
        for movie_id, _ in recommendations[:k]
    }

    if not relevant_movies:
        return 0.0

    hits = len(
        recommended_movies.intersection(
            relevant_movies
        )
    )

    return 1.0 if hits > 0 else 0.0


def precision_at_k(
    recommendations,
    relevant_movies,
    k=10
):

    recommended_movies = {
        movie_id
        for movie_id, _ in recommendations[:k]
    }

    if k == 0:
        return 0.0

    hits = len(
        recommended_movies.intersection(
            relevant_movies
        )
    )

    return hits / k


def recall_at_k(
    recommendations,
    relevant_movies,
    k=10
):

    if not relevant_movies:
        return 0.0

    recommended_movies = {
        movie_id
        for movie_id, _ in recommendations[:k]
    }

    hits = len(
        recommended_movies.intersection(
            relevant_movies
        )
    )

    return hits / len(relevant_movies)


def ndcg_at_k(
    recommendations,
    relevant_ratings,
    k=10
):

    if not relevant_ratings:
        return 0.0

    relevances = []

    for movie_id, _ in recommendations[:k]:

        rating = relevant_ratings.get(
            movie_id,
            0
        )

        relevance = max(
            0,
            rating - 3
        )

        relevances.append(
            relevance
        )

    dcg = 0.0

    for position, relevance in enumerate(
        relevances,
        start=1
    ):

        if relevance > 0:

            dcg += (
                (2 ** relevance - 1)
                / math.log2(position + 1)
            )

    ideal_relevances = sorted(
        [
            max(0, rating - 3)
            for rating
            in relevant_ratings.values()
        ],
        reverse=True
    )[:k]

    idcg = 0.0

    for position, relevance in enumerate(
        ideal_relevances,
        start=1
    ):

        if relevance > 0:

            idcg += (
                (2 ** relevance - 1)
                / math.log2(position + 1)
            )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def catalog_coverage(
    recommendations_by_user,
    catalog_size
):

    recommended_movies = set()

    for recommendations in recommendations_by_user:

        for movie_id, _ in recommendations:

            recommended_movies.add(
                movie_id
            )

    if catalog_size == 0:
        return 0.0

    return (
        len(recommended_movies)
        / catalog_size
    )


def intra_list_diversity(
    recommendations,
    genres_by_movie
):

    movies = [
        movie_id
        for movie_id, _
        in recommendations
    ]

    if len(movies) < 2:
        return 0.0

    diversities = []

    for i in range(len(movies)):

        genres_a = genres_by_movie.get(
            movies[i],
            set()
        )

        for j in range(
            i + 1,
            len(movies)
        ):

            genres_b = genres_by_movie.get(
                movies[j],
                set()
            )

            union = genres_a.union(
                genres_b
            )

            if not union:

                distance = 0.0

            else:

                intersection = (
                    genres_a.intersection(
                        genres_b
                    )
                )

                distance = 1 - (
                    len(intersection)
                    / len(union)
                )

            diversities.append(
                distance
            )

    if not diversities:
        return 0.0

    return float(
        np.mean(diversities)
    )


def novelty(
    recommendations,
    movie_popularity,
    total_ratings
):

    if not recommendations:
        return 0.0

    values = []

    for movie_id, _ in recommendations:

        popularity = (
            movie_popularity.get(
                movie_id,
                0
            )
        )

        if popularity <= 0:
            continue

        probability = (
            popularity
            / total_ratings
        )

        values.append(
            -math.log2(probability)
        )

    if not values:
        return 0.0

    return float(
        np.mean(values)
    )