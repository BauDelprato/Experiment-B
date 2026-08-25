import numpy as np

from scipy.sparse import csr_matrix

from sklearn.preprocessing import normalize


class NeighborModel:

    def __init__(
        self,
        matrix,
        neighbor_count=50,
        batch_size=32
    ):

        self.matrix = matrix

        self.neighbor_count = (
            neighbor_count
        )

        self.batch_size = batch_size

        # Normalize each user.
        #
        # After normalization:
        #
        # normalized_matrix @ normalized_matrix.T
        #
        # is equivalent to cosine similarity.

        self.normalized_matrix = normalize(
            matrix,
            norm="l2",
            axis=1
        )

        self.user_count = matrix.shape[0]

        self.neighbor_cache = {}


    def calculate_user_neighbors(
        self,
        user_index
    ):

        if user_index in self.neighbor_cache:

            return self.neighbor_cache[
                user_index
            ]

        user = self.normalized_matrix[
            user_index
        ]

        similarities = (
            user
            @
            self.normalized_matrix.T
        ).toarray().ravel()

        # The user cannot be their own neighbor.

        similarities[
            user_index
        ] = -1

        count = min(
            self.neighbor_count,
            len(similarities) - 1
        )

        indices = np.argpartition(
            similarities,
            -count
        )[-count:]

        indices = indices[
            np.argsort(
                similarities[indices]
            )[::-1]
        ]

        neighbors = []

        for index in indices:

            neighbors.append(
                (
                    index,
                    float(
                        similarities[index]
                    )
                )
            )

        self.neighbor_cache[
            user_index
        ] = neighbors

        return neighbors


def create_user_item_matrix(train):

    users = train[
        "user_id"
    ].unique()

    movies = train[
        "item_id"
    ].unique()

    user_to_index = {
        user: index
        for index, user
        in enumerate(users)
    }

    movie_to_index = {
        movie: index
        for index, movie
        in enumerate(movies)
    }

    rows = train[
        "user_id"
    ].map(
        user_to_index
    )

    columns = train[
        "item_id"
    ].map(
        movie_to_index
    )

    matrix = csr_matrix(
        (
            train["rating"],
            (
                rows,
                columns
            )
        ),
        shape=(
            len(users),
            len(movies)
        )
    )

    return (
        matrix,
        users,
        movies
    )


def get_neighbors(
    user_id,
    users,
    model,
    count=5
):

    user_indices = np.where(
        users == user_id
    )[0]

    if len(user_indices) == 0:

        return []

    user_index = user_indices[0]

    neighbors = (
        model.calculate_user_neighbors(
            user_index
        )
    )

    neighbors = neighbors[:count]

    result = []

    for index, similarity in neighbors:

        result.append(
            (
                users[index],
                similarity
            )
        )

    return result


def recommend(
    user_id,
    neighbors,
    ratings_by_user,
    movies_by_user,
    count=10,
    mitigation_lambda=0.0
):

    user_movies = (
        movies_by_user[
            user_id
        ]
    )

    scores = {}

    for neighbor_id, similarity in neighbors:

        neighbor_ratings = (
            ratings_by_user[
                neighbor_id
            ]
        )

        # --------------------------------------------------
        # SIMILARITY PENALIZATION
        # --------------------------------------------------
        #
        # lambda = 0
        #
        # No mitigation is applied.
        #
        # As lambda increases,
        # extreme similarity receives a stronger penalty.
        #
        # --------------------------------------------------

        penalty = (
            1.0 /
            (
                1.0 +
                mitigation_lambda *
                similarity
            )
        )

        weight = (
            similarity *
            penalty
        )

        for row in neighbor_ratings.itertuples():

            movie_id = row.item_id
            rating = row.rating

            if movie_id in user_movies:
                continue

            if movie_id not in scores:

                scores[
                    movie_id
                ] = 0.0

            scores[
                movie_id
            ] += (
                weight * rating
            )

    recommendations = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return recommendations[:count]