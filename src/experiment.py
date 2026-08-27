import pandas as pd

from src.evaluation import (
    evaluate_model,
    prepare_test,
    compare_statistically
)

from src.recommender import (
    get_neighbors,
    recommend
)


def run_experiment(
    train,
    test,
    matrix,
    users,
    neighbor_model,
    ratings_by_user,
    movies_by_user,
    movies,
    neighbor_count=50,
    k=10,
    lambda_values=None,
    max_users=1000
):

    if lambda_values is None:

        lambda_values = [
            0.0,
            0.25,
            0.5,
            1.0,
            2.0
        ]

    # ==================================================
    # 1. PREPARAR TEST
    # ==================================================

    test_by_user = prepare_test(
        test
    )

    # ==================================================
    # 2. USUARIOS DE EVALUACIÓN
    # ==================================================

    valid_users = [
        user_id
        for user_id in users
        if user_id in test_by_user
    ]

    evaluation_users = valid_users[
        :max_users
    ]

    # ==================================================
    # 3. GÉNEROS
    # ==================================================

    genres_by_movie = {}

    for row in movies.itertuples():

        genres = set()

        if isinstance(
            row.genres,
            str
        ):

            for genre in row.genres.split(
                "|"
            ):

                if genre != "(no genres listed)":

                    genres.add(
                        genre
                    )

        genres_by_movie[
            row.item_id
        ] = genres

    # ==================================================
    # 4. POPULARIDAD
    # ==================================================

    movie_popularity = (
        train
        .groupby("item_id")
        .size()
        .to_dict()
    )

    # ==================================================
    # 5. RECOMMENDERS
    # ==================================================

    recommenders = {}

    for mitigation_lambda in lambda_values:

        def create_recommender(
            current_lambda
        ):

            def recommender(
                user_id,
                amount
            ):

                # ------------------------------------------
                # VECINOS
                # ------------------------------------------

                neighbors = get_neighbors(
                    user_id,
                    users,
                    neighbor_model,
                    neighbor_count
                )

                # ------------------------------------------
                # RECOMENDACIONES
                # ------------------------------------------

                recommendations = recommend(
                    user_id,
                    neighbors,
                    ratings_by_user,
                    movies_by_user,
                    genres_by_movie,
                    amount,
                    current_lambda
                )

                return recommendations

            return recommender

        recommenders[
            mitigation_lambda
        ] = create_recommender(
            mitigation_lambda
        )

    # ==================================================
    # 6. EVALUAR
    # ==================================================

    results = []

    results_by_lambda = {}

    for mitigation_lambda in lambda_values:

        print(
            f"\nEvaluando lambda = "
            f"{mitigation_lambda}"
        )

        result = evaluate_model(
            evaluation_users,
            test_by_user,
            recommenders[
                mitigation_lambda
            ],
            k,
            genres_by_movie,
            movie_popularity,
            len(train),
            len(movies),
            ratings_by_user
        )

        results_by_lambda[
            mitigation_lambda
        ] = result

        results.append(
            {
                "lambda":
                    mitigation_lambda,

                "users":
                    result[
                        "evaluated_users"
                    ],

                "hit_rate":
                    result[
                        "hit_rate"
                    ],

                "precision":
                    result[
                        "precision"
                    ],

                "recall":
                    result[
                        "recall"
                    ],

                "ndcg":
                    result[
                        "ndcg"
                    ],

                "coverage":
                    result[
                        "coverage"
                    ],

                "diversity":
                    result[
                        "diversity"
                    ],

                "novelty":
                    result[
                        "novelty"
                    ],

                "serendipity":
                    result[
                        "serendipity"
                    ]
            }
        )

    # ==================================================
    # 7. TABLA DE RESULTADOS
    # ==================================================

    results_table = pd.DataFrame(
        results
    )

    # ==================================================
    # 8. COMPARACIÓN ESTADÍSTICA
    # ==================================================

    baseline = results_by_lambda[
        lambda_values[0]
    ]

    comparisons = []

    for mitigation_lambda in lambda_values[1:]:

        mitigated = results_by_lambda[
            mitigation_lambda
        ]

        statistics = compare_statistically(
            baseline,
            mitigated
        )

        for metric, values in statistics.items():

            comparisons.append(
                {
                    "lambda":
                        mitigation_lambda,

                    "metric":
                        metric,

                    "statistic":
                        values[
                            "statistic"
                        ],

                    "p_value":
                        values[
                            "p_value"
                        ],

                    "significant":
                        values[
                            "significant"
                        ]
                }
            )

    comparisons_df = pd.DataFrame(
        comparisons
    )

    # ==================================================
    # 9. RETURN
    # ==================================================

    return (
        results_table,
        comparisons_df,
        results_by_lambda
    )