import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class ModeloVecinos:

    def __init__(
        self,
        matriz,
        cantidad_vecinos=50,
        batch_size=32
    ):

        self.matriz = matriz
        self.cantidad_vecinos = cantidad_vecinos
        self.batch_size = batch_size

        # Normalizamos cada usuario.
        #
        # Después:
        #
        # matriz_normalizada @ matriz_normalizada.T
        #
        # equivale a calcular la similitud coseno.

        self.matriz_normalizada = normalize(
            matriz,
            norm="l2",
            axis=1
        )

        self.usuarios = matriz.shape[0]

        self.cache_vecinos = {}


    def calcular_vecinos_usuario(
        self,
        indice_usuario
    ):

        if indice_usuario in self.cache_vecinos:

            return self.cache_vecinos[
                indice_usuario
            ]

        usuario = self.matriz_normalizada[
            indice_usuario
        ]

        similitudes = (
            usuario @
            self.matriz_normalizada.T
        ).toarray().ravel()

        # No queremos que el usuario sea
        # su propio vecino.

        similitudes[indice_usuario] = -1

        cantidad = min(
            self.cantidad_vecinos,
            len(similitudes) - 1
        )

        indices = np.argpartition(
            similitudes,
            -cantidad
        )[-cantidad:]

        indices = indices[
            np.argsort(
                similitudes[indices]
            )[::-1]
        ]

        vecinos = []

        for indice in indices:

            vecinos.append(
                (
                    indice,
                    float(
                        similitudes[indice]
                    )
                )
            )

        self.cache_vecinos[
            indice_usuario
        ] = vecinos

        return vecinos


def crear_matriz_usuario_item(train):

    usuarios = train[
        "user_id"
    ].unique()

    peliculas = train[
        "item_id"
    ].unique()

    usuario_a_indice = {
        usuario: indice
        for indice, usuario
        in enumerate(usuarios)
    }

    pelicula_a_indice = {
        pelicula: indice
        for indice, pelicula
        in enumerate(peliculas)
    }

    filas = train[
        "user_id"
    ].map(
        usuario_a_indice
    )

    columnas = train[
        "item_id"
    ].map(
        pelicula_a_indice
    )

    matriz = csr_matrix(
        (
            train["rating"],
            (
                filas,
                columnas
            )
        ),
        shape=(
            len(usuarios),
            len(peliculas)
        )
    )

    return (
        matriz,
        usuarios,
        peliculas
    )


def obtener_vecinos(
    usuario_id,
    usuarios,
    modelo,
    cantidad=5
):

    indices_usuario = np.where(
        usuarios == usuario_id
    )[0]

    if len(indices_usuario) == 0:

        return []

    indice_usuario = indices_usuario[0]

    vecinos = (
        modelo.calcular_vecinos_usuario(
            indice_usuario
        )
    )

    vecinos = vecinos[:cantidad]

    resultado = []

    for indice, similitud in vecinos:

        resultado.append(
            (
                usuarios[indice],
                similitud
            )
        )

    return resultado


def recomendar(
    usuario_id,
    vecinos,
    ratings_por_usuario,
    peliculas_por_usuario,
    cantidad=10,
    lambda_mitigacion=0.0
):

    peliculas_usuario = (
        peliculas_por_usuario[
            usuario_id
        ]
    )

    puntuaciones = {}

    for usuario_vecino, similitud in vecinos:

        ratings_vecino = (
            ratings_por_usuario[
                usuario_vecino
            ]
        )

        # --------------------------------------------------
        # PENALIZACIÓN DE SIMILITUD
        # --------------------------------------------------
        #
        # lambda = 0
        #
        # No existe mitigación.
        #
        # A medida que lambda aumenta,
        # las similitudes extremas pesan menos.
        #
        # --------------------------------------------------

        penalizacion = (
            1.0 /
            (
                1.0 +
                lambda_mitigacion *
                similitud
            )
        )

        peso = (
            similitud *
            penalizacion
        )

        for fila in ratings_vecino.itertuples():

            pelicula_id = fila.item_id
            rating = fila.rating

            if pelicula_id in peliculas_usuario:
                continue

            if pelicula_id not in puntuaciones:

                puntuaciones[
                    pelicula_id
                ] = 0.0

            puntuaciones[
                pelicula_id
            ] += (
                peso * rating
            )

    recomendaciones = sorted(
        puntuaciones.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return recomendaciones[:cantidad]