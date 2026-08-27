import numpy as np

from scipy.stats import wilcoxon

from src.metrics import (
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    catalog_coverage,
    intra_list_diversity,
    novelty,
    serendipity_at_k
)

from src.recommender import (
    build_user_genre_profile
)


def prepare_test(test):

    test_by_user = {}

    for user_id, group in test.groupby(
        "user_id"
    ):

        relevant_ratings = {}
        relevant_movies = set()

        for row in group.itertuples():

            if row.rating >= 4.0:

                relevant_ratings[
                    row.item_id
                ] = row.rating

                relevant_movies.add(
                    row.item_id
                )

        if relevant_ratings:

            test_by_user[user_id] = {
                "ratings":
                    relevant_ratings,

                "movies":
                    relevant_movies
            }

    return test_by_user


def evaluate_model(
    evaluation_users,
    test_by_user,
    recommender,
    k,
    genres_by_movie,
    movie_popularity,
    total_ratings,
    catalog_size,
    ratings_by_user
):

    results = []

    all_recommendations = []

    for user_id in evaluation_users:

        if user_id not in test_by_user:
            continue

        recommendations = recommender(
            user_id,
            k
        )

        if not recommendations:
            continue

        test_data = test_by_user[
            user_id
        ]

        relevant_movies = test_data[
            "movies"
        ]

        relevant_ratings = test_data[
            "ratings"
        ]

        user_profile = (
            build_user_genre_profile(
                user_id,
                ratings_by_user,
                genres_by_movie
            )
        )

        results.append(
            {
                "user_id": user_id,

                "hit_rate":
                    hit_rate_at_k(
                        recommendations,
                        relevant_movies,
                        k
                    ),

                "precision":
                    precision_at_k(
                        recommendations,
                        relevant_movies,
                        k
                    ),

                "recall":
                    recall_at_k(
                        recommendations,
                        relevant_movies,
                        k
                    ),

                "ndcg":
                    ndcg_at_k(
                        recommendations,
                        relevant_ratings,
                        k
                    ),

                "diversity":
                    intra_list_diversity(
                        recommendations,
                        genres_by_movie
                    ),

                "novelty":
                    novelty(
                        recommendations,
                        movie_popularity,
                        total_ratings
                    ),

                "serendipity":
                    serendipity_at_k(
                        recommendations,
                        genres_by_movie,
                        user_profile,
                        k
                    )
            }
        )

        all_recommendations.append(
            recommendations
        )

    if not results:

        raise ValueError(
            "No se encontraron usuarios suficientes para evaluar."
        )

    hit_rate = np.mean(
        [
            result["hit_rate"]
            for result in results
        ]
    )

    precision = np.mean(
        [
            result["precision"]
            for result in results
        ]
    )

    recall = np.mean(
        [
            result["recall"]
            for result in results
        ]
    )

    ndcg = np.mean(
        [
            result["ndcg"]
            for result in results
        ]
    )

    diversity = np.mean(
        [
            result["diversity"]
            for result in results
        ]
    )

    novelty_value = np.mean(
        [
            result["novelty"]
            for result in results
        ]
    )

    serendipity = np.mean(
        [
            result["serendipity"]
            for result in results
        ]
    )

    coverage = catalog_coverage(
        all_recommendations,
        catalog_size
    )

    return {
        "evaluated_users":
            len(results),

        "hit_rate":
            hit_rate,

        "precision":
            precision,

        "recall":
            recall,

        "ndcg":
            ndcg,

        "coverage":
            coverage,

        "diversity":
            diversity,

        "novelty":
            novelty_value,

        "serendipity":
            serendipity,

        "per_user":
            results
    }


def compare_statistically(
    baseline,
    mitigated
):
    """
    Compara todas las métricas por usuario
    mediante Wilcoxon pareado.

    Se utiliza el mismo conjunto de usuarios
    para baseline y mitigación.
    """

    metrics = [
        "hit_rate",
        "precision",
        "recall",
        "ndcg",
        "diversity",
        "novelty",
        "serendipity"
    ]

    baseline_results = {
        result["user_id"]: result
        for result
        in baseline["per_user"]
    }

    mitigated_results = {
        result["user_id"]: result
        for result
        in mitigated["per_user"]
    }

    common_users = sorted(
        set(
            baseline_results.keys()
        ).intersection(
            mitigated_results.keys()
        )
    )

    comparisons = {}

    for metric in metrics:

        baseline_values = np.array(
            [
                baseline_results[user_id][metric]
                for user_id
                in common_users
            ],
            dtype=float
        )

        mitigated_values = np.array(
            [
                mitigated_results[user_id][metric]
                for user_id
                in common_users
            ],
            dtype=float
        )

        if len(common_users) < 2:

            comparisons[metric] = {
                "statistic": None,
                "p_value": None,
                "significant": False
            }

            continue

        differences = (
            baseline_values
            -
            mitigated_values
        )

        if np.allclose(
            differences,
            0
        ):

            comparisons[metric] = {
                "statistic": 0.0,
                "p_value": 1.0,
                "significant": False
            }

            continue

        try:

            statistic, p_value = wilcoxon(
                baseline_values,
                mitigated_values
            )

        except ValueError:

            statistic = 0.0
            p_value = 1.0

        comparisons[metric] = {
            "statistic":
                float(statistic),

            "p_value":
                float(p_value),

            "significant":
                bool(
                    p_value < 0.05
                )
        }

    return comparisons