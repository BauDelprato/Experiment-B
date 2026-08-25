import pandas as pd
from sklearn.model_selection import train_test_split


def load_ratings():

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


def load_movies():

    movies = pd.read_csv(
        "data/movies.csv"
    )

    movies = movies.rename(
        columns={
            "movieId": "item_id"
        }
    )

    return movies


def split_data(ratings):

    train, test = train_test_split(
        ratings,
        test_size=0.2,
        random_state=42
    )

    return train, test


def create_indices(train):

    ratings_by_user = {
        user_id: group
        for user_id, group
        in train.groupby("user_id")
    }

    movies_by_user = {
        user_id: set(group["item_id"])
        for user_id, group
        in train.groupby("user_id")
    }

    return (
        ratings_by_user,
        movies_by_user
    )