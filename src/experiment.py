import pandas as pd

from src.evaluation import (
    evaluar_modelo,
    preparar_test,
    comparar_estadisticamente
)

from src.recommender import (
    obtener_vecinos,
    recomendar
)


def ejecutar_experimento(
    train,
    test,
    matriz,
    usuarios,
    modelo_vecinos,
    ratings_por_usuario,
    peliculas_por_usuario,
    peliculas,
    cantidad_vecinos=50,
    k=10,
    lambda_valores=None,
    usuarios_maximos=1000
):

    if lambda_valores is None:

        lambda_valores = [
            0.0,
            0.25,
            0.5,
            1.0,
            2.0
        ]

    # ==================================================
    # 1. PREPARAR TEST
    # ==================================================

    test_por_usuario = preparar_test(
        test
    )


    # ==================================================
    # 2. SELECCIONAR USUARIOS EVALUABLES
    # ==================================================

    usuarios_validos = [
        usuario_id
        for usuario_id in usuarios
        if usuario_id in test_por_usuario
    ]

    usuarios_evaluacion = usuarios_validos[
        :usuarios_maximos
    ]


    # ==================================================
    # 3. PREPARAR GÉNEROS
    # ==================================================

    generos_por_pelicula = {}

    for fila in peliculas.itertuples():

        generos = set()

        if isinstance(
            fila.genres,
            str
        ):

            for genero in fila.genres.split("|"):

                if genero != "(no genres listed)":

                    generos.add(
                        genero
                    )

        generos_por_pelicula[
            fila.item_id
        ] = generos


    # ==================================================
    # 4. POPULARIDAD
    # ==================================================

    popularidad_peliculas = (
        train
        .groupby("item_id")
        .size()
        .to_dict()
    )


    # ==================================================
    # 5. FUNCIÓN DE RECOMENDACIÓN
    # ==================================================

    funciones_recomendacion = {}


    for lambda_mitigacion in lambda_valores:

        def crear_recomendador(
            lambda_actual
        ):

            def recomendador(
                usuario_id,
                cantidad
            ):

                # ------------------------------------------
                # BUSCAR VECINOS
                # ------------------------------------------

                vecinos = obtener_vecinos(
                    usuario_id,
                    usuarios,
                    modelo_vecinos,
                    cantidad_vecinos
                )


                # ------------------------------------------
                # GENERAR RECOMENDACIONES
                # ------------------------------------------

                recomendaciones = recomendar(
                    usuario_id,
                    vecinos,
                    ratings_por_usuario,
                    peliculas_por_usuario,
                    cantidad,
                    lambda_actual
                )

                return recomendaciones


            return recomendador


        funciones_recomendacion[
            lambda_mitigacion
        ] = crear_recomendador(
            lambda_mitigacion
        )


    # ==================================================
    # 6. EVALUAR CADA MODELO
    # ==================================================

    resultados = []

    resultados_por_lambda = {}


    for lambda_mitigacion in lambda_valores:

        print(
            f"\nEvaluando lambda = "
            f"{lambda_mitigacion}"
        )


        resultado = evaluar_modelo(
            usuarios_evaluacion,
            test_por_usuario,
            funciones_recomendacion[
                lambda_mitigacion
            ],
            k,
            generos_por_pelicula,
            popularidad_peliculas,
            len(train),
            len(peliculas)
        )


        resultados_por_lambda[
            lambda_mitigacion
        ] = resultado


        resultados.append(
            {
                "lambda": lambda_mitigacion,

                "usuarios": resultado[
                    "usuarios_evaluados"
                ],

                "hit_rate": resultado[
                    "hit_rate"
                ],

                "precision": resultado[
                    "precision"
                ],

                "recall": resultado[
                    "recall"
                ],

                "ndcg": resultado[
                    "ndcg"
                ],

                "coverage": resultado[
                    "coverage"
                ],

                "diversity": resultado[
                    "diversity"
                ],

                "novelty": resultado[
                    "novelty"
                ]
            }
        )


    # ==================================================
    # 7. TABLA DE RESULTADOS
    # ==================================================

    tabla = pd.DataFrame(
        resultados
    )


    # ==================================================
    # 8. COMPARACIÓN ESTADÍSTICA
    # ==================================================

    baseline = resultados_por_lambda[
        lambda_valores[0]
    ]


    comparaciones = []


    for lambda_mitigacion in lambda_valores[1:]:

        mitigado = resultados_por_lambda[
            lambda_mitigacion
        ]


        estadistica = comparar_estadisticamente(
            baseline,
            mitigado
        )


        comparaciones.append(
            {
                "lambda": lambda_mitigacion,

                "p_value": estadistica[
                    "p_value"
                ],

                "significativo": estadistica[
                    "significativo"
                ]
            }
        )


    comparaciones_df = pd.DataFrame(
        comparaciones
    )


    # ==================================================
    # 9. DEVOLVER RESULTADOS
    # ==================================================

    return (
        tabla,
        comparaciones_df,
        resultados_por_lambda
    )