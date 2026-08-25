import pandas as pd
from sklearn.model_selection import train_test_split


def cargar_ratings():

    ratings = pd.read_csv(
        "data/ratings.csv"
    )

    ratings = ratings.rename(
        columns={
            "userId": "user_id",
            "movieId": "item_id"
        }
    )

    return ratings


def cargar_peliculas():

    peliculas = pd.read_csv(
        "data/movies.csv"
    )

    peliculas = peliculas.rename(
        columns={
            "movieId": "item_id"
        }
    )

    return peliculas


def separar_datos(ratings):

    train, test = train_test_split(
        ratings,
        test_size=0.2,
        random_state=42
    )

    return train, test


def crear_indices(train):

    ratings_por_usuario = {
        usuario_id: grupo
        for usuario_id, grupo
        in train.groupby("user_id")
    }

    peliculas_por_usuario = {
        usuario_id: set(grupo["item_id"])
        for usuario_id, grupo
        in train.groupby("user_id")
    }

    return (
        ratings_por_usuario,
        peliculas_por_usuario
    )