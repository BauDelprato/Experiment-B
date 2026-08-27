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
        self.neighbor_count = neighbor_count
        self.batch_size = batch_size

        # Normalizamos cada usuario para poder calcular
        # similitud coseno mediante producto matricial.
        self.normalized_matrix = normalize(
            matrix,
            norm="l2",
            axis=1
        )

        self.user_count = matrix.shape[0]

        # Cache para no recalcular vecinos.
        self.neighbor_cache = {}

    def calculate_user_neighbors(
        self,
        user_index
    ):
        if user_index in self.neighbor_cache:
            return self.neighbor_cache[user_index]

        user = self.normalized_matrix[user_index]

        similarities = (
            user @ self.normalized_matrix.T
        ).toarray().ravel()

        # El usuario no puede ser su propio vecino.
        similarities[user_index] = -1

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

            similarity = float(
                similarities[index]
            )

            # Evitamos similitudes negativas.
            similarity = max(
                0.0,
                similarity
            )

            neighbors.append(
                (
                    index,
                    similarity
                )
            )

        self.neighbor_cache[user_index] = neighbors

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
        for index, user in enumerate(users)
    }

    movie_to_index = {
        movie: index
        for index, movie in enumerate(movies)
    }

    rows = train[
        "user_id"
    ].map(user_to_index)

    columns = train[
        "item_id"
    ].map(movie_to_index)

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


def build_user_genre_profile(
    user_id,
    ratings_by_user,
    genres_by_movie
):
    """
    Construye el perfil de géneros del usuario
    utilizando únicamente las valoraciones del TRAIN.

    Las valoraciones altas tienen mayor peso.
    """

    profile = {}

    user_ratings = ratings_by_user.get(
        user_id
    )

    if user_ratings is None:
        return profile

    for row in user_ratings.itertuples():

        movie_id = row.item_id
        rating = float(row.rating)

        genres = genres_by_movie.get(
            movie_id,
            set()
        )

        if not genres:
            continue

        # Convertimos rating 1-5 en peso 0-1.
        #
        # rating 3 -> 0
        # rating 4 -> 0.5
        # rating 5 -> 1
        #
        # De esta forma el perfil representa
        # principalmente preferencias positivas.

        preference_weight = max(
            0.0,
            (rating - 3.0) / 2.0
        )

        if preference_weight <= 0:
            continue

        for genre in genres:

            profile[genre] = (
                profile.get(
                    genre,
                    0.0
                )
                + preference_weight
            )

    return profile


def calculate_genre_similarity(
    movie_genres,
    user_profile
):
    """
    Calcula similitud coseno entre:

        perfil de géneros del usuario

    y

        géneros de la película.

    Un valor cercano a 1 significa que la película
    es muy similar al perfil del usuario.

    Un valor cercano a 0 significa que la película
    es periférica respecto de sus preferencias.
    """

    if not movie_genres:
        return 0.0

    if not user_profile:
        return 0.0

    # Vector del usuario.
    user_norm = np.sqrt(
        sum(
            value ** 2
            for value in user_profile.values()
        )
    )

    if user_norm == 0:
        return 0.0

    # Vector binario de géneros de la película.
    movie_norm = np.sqrt(
        len(movie_genres)
    )

    if movie_norm == 0:
        return 0.0

    dot_product = 0.0

    for genre in movie_genres:

        dot_product += (
            user_profile.get(
                genre,
                0.0
            )
        )

    similarity = (
        dot_product
        /
        (
            user_norm
            * movie_norm
        )
    )

    return float(
        np.clip(
            similarity,
            0.0,
            1.0
        )
    )


def recommend(
    user_id,
    neighbors,
    ratings_by_user,
    movies_by_user,
    genres_by_movie,
    count=10,
    mitigation_lambda=0.0
):
    """
    Genera recomendaciones.

    BASELINE:
        lambda = 0

        score = score colaborativo

    MITIGACIÓN:
        lambda > 0

        score_final =
            score_normalizado
            -
            lambda * similarity^2

    La penalización cuadrática hace que las películas
    extremadamente similares sean penalizadas con mayor
    intensidad.

    Importante:
    la penalización se aplica a cada película candidata,
    no al vecino completo.
    """

    user_movies = movies_by_user.get(
        user_id,
        set()
    )

    scores = {}

    # --------------------------------------------------
    # 1. SCORE COLABORATIVO BASE
    # --------------------------------------------------

    for neighbor_id, similarity in neighbors:

        neighbor_ratings = ratings_by_user.get(
            neighbor_id
        )

        if neighbor_ratings is None:
            continue

        for row in neighbor_ratings.itertuples():

            movie_id = row.item_id
            rating = float(row.rating)

            # No recomendamos películas
            # que el usuario ya vio.
            if movie_id in user_movies:
                continue

            if movie_id not in scores:
                scores[movie_id] = 0.0

            scores[movie_id] += (
                similarity * rating
            )

    if not scores:
        return []

    # --------------------------------------------------
    # 2. PERFIL DEL USUARIO
    # --------------------------------------------------

    user_profile = build_user_genre_profile(
        user_id,
        ratings_by_user,
        genres_by_movie
    )

    # --------------------------------------------------
    # 3. NORMALIZACIÓN DEL SCORE BASE
    # --------------------------------------------------

    score_values = np.array(
        list(scores.values()),
        dtype=float
    )

    minimum_score = score_values.min()
    maximum_score = score_values.max()

    if maximum_score > minimum_score:

        normalized_scores = {
            movie_id:
            (
                score - minimum_score
            )
            /
            (
                maximum_score
                - minimum_score
            )
            for movie_id, score
            in scores.items()
        }

    else:

        normalized_scores = {
            movie_id: 1.0
            for movie_id in scores
        }

    # --------------------------------------------------
    # 4. APLICAR MITIGACIÓN
    # --------------------------------------------------

    final_scores = {}

    for movie_id, base_score in normalized_scores.items():

        if mitigation_lambda == 0.0:

            # BASELINE:
            # conservamos el ranking original.
            final_scores[movie_id] = (
                scores[movie_id]
            )

            continue

        movie_genres = genres_by_movie.get(
            movie_id,
            set()
        )

        similarity_to_profile = (
            calculate_genre_similarity(
                movie_genres,
                user_profile
            )
        )

        # Penalización cuadrática.
        #
        # similarity = 1.0
        # -> penalización máxima
        #
        # similarity = 0.5
        # -> penalización 0.25
        #
        # similarity = 0.0
        # -> sin penalización

        penalty = (
            similarity_to_profile ** 2
        )

        final_scores[movie_id] = (
            base_score
            -
            mitigation_lambda * penalty
        )

    # --------------------------------------------------
    # 5. RANKING FINAL
    # --------------------------------------------------

    recommendations = sorted(
        final_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return recommendations[:count]