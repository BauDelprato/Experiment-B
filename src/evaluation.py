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


def prepare_test(test):

    test_by_user = {}

    for user_id, group in test.groupby("user_id"):

        relevant_ratings = {}
        relevant_movies = set()

        for row in group.itertuples():

            if row.rating >= 4.0:

                relevant_ratings[row.item_id] = (
                    row.rating
                )

                relevant_movies.add(
                    row.item_id
                )

        if relevant_ratings:

            test_by_user[user_id] = {
                "ratings": relevant_ratings,
                "movies": relevant_movies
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
    catalog_size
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

        results.append(
            {
                "user_id": user_id,

                "hit_rate": hit_rate_at_k(
                    recommendations,
                    relevant_movies,
                    k
                ),

                "precision": precision_at_k(
                    recommendations,
                    relevant_movies,
                    k
                ),

                "recall": recall_at_k(
                    recommendations,
                    relevant_movies,
                    k
                ),

                "ndcg": ndcg_at_k(
                    recommendations,
                    relevant_ratings,
                    k
                ),

                "diversity": intra_list_diversity(
                    recommendations,
                    genres_by_movie
                ),

                "novelty": novelty(
                    recommendations,
                    movie_popularity,
                    total_ratings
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

    coverage = catalog_coverage(
        all_recommendations,
        catalog_size
    )

    return {
        "evaluated_users": len(results),
        "hit_rate": hit_rate,
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "coverage": coverage,
        "diversity": diversity,
        "novelty": novelty_value,
        "per_user": results
    }


def compare_statistically(
    baseline,
    mitigated
):

    baseline_ndcg = np.array(
        [
            result["ndcg"]
            for result
            in baseline["per_user"]
        ]
    )

    mitigated_ndcg = np.array(
        [
            result["ndcg"]
            for result
            in mitigated["per_user"]
        ]
    )

    sample_size = min(
        len(baseline_ndcg),
        len(mitigated_ndcg)
    )

    baseline_ndcg = baseline_ndcg[
        :sample_size
    ]

    mitigated_ndcg = mitigated_ndcg[
        :sample_size
    ]

    if sample_size < 2:

        return {
            "statistic": None,
            "p_value": None,
            "significant": False
        }

    statistic, p_value = wilcoxon(
        baseline_ndcg,
        mitigated_ndcg
    )

    return {
        "statistic": statistic,
        "p_value": p_value,
        "significant": p_value < 0.05
    }