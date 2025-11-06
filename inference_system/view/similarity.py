import numpy as np
import pandas as pd

from .db import DataFrameSQLiteOperations
from loguru import logger
from scipy.spatial.distance import cdist

from sklearn.neighbors import NearestNeighbors
from collections import defaultdict


def preprocess_df(df):
    """Preprocess DataFrame to replace None, NULL, and empty string with ""."""
    return df.applymap(lambda x: "" if pd.isna(x) or x == "" or x is None else x)


class SimilarityCalculator:
    def __init__(self, metadata_columns):
        self.metadata_columns = metadata_columns
        self.feature_columns = [
            "Area",
            "equivalent_diameter",
            "orientation",
            "MajorAxisLength",
            "MinorAxisLength",
            "Perimeter",
            "AvgMinIntensity",
            "AvgMeanIntensity",
            "AvgMaxIntensity",
            "feret_diameter_max",
            "feret_diameter_min",
            "ration_feret",
            "product_feret_area",
        ]

    def calculate_similarity_matrix(self, df1, df2):
        columns_to_compare = self.feature_columns
        logger.info(columns_to_compare)
        features1 = df1[columns_to_compare].values
        features2 = df2[columns_to_compare].values

        distances = cdist(features1, features2, metric="cosine")
        similarities = 1 / (1 + distances)

        return similarities

    def find_matching_labels(self, new_df, existing_df, similarity_threshold=0.9):
        similarity_matrix = self.calculate_similarity_matrix(new_df, existing_df)

        max_similarities = np.max(similarity_matrix, axis=1)
        matching_indices = np.argmax(similarity_matrix, axis=1)

        matching_labels = existing_df.iloc[matching_indices]["label"].values
        matching_labels[max_similarities < similarity_threshold] = ""

        return matching_labels

    def update_labels(self, new_df, existing_df):
        logger.info(new_df["label"].values)
        matching_labels = self.find_matching_labels(new_df, existing_df)
        updated_df = new_df.copy()
        logger.info(f"Matching labels: {matching_labels}")
        updated_df["label"] = matching_labels
        return updated_df

class KNNLabelMatcherOld:
    def __init__(self, metadata_columns, n_neighbors=5):
        self.metadata_columns = metadata_columns
        self.n_neighbors = n_neighbors
        self.label_groups = defaultdict(list)
        self.feature_columns = [
            "Area", "equivalent_diameter", "orientation", "MajorAxisLength",
            "MinorAxisLength", "Perimeter", "AvgMinIntensity", "AvgMeanIntensity",
            "AvgMaxIntensity", "feret_diameter_max", "feret_diameter_min",
            "ration_feret", "product_feret_area"
        ]
        self.knn_models = {}

    def fit(self, existing_df):
        existing_df = preprocess_df(existing_df)

        # Group data points by label and store features
        for _, row in existing_df.iterrows():
            label = row["label"]
            features = row[self.feature_columns].values
            self.label_groups[label].append(features)

        # Create a KNN model for each label group
        for label, features in self.label_groups.items():
            knn = NearestNeighbors(
                n_neighbors=min(self.n_neighbors, len(features)), metric="cosine"
            )
            knn.fit(features)
            self.knn_models[label] = knn

    def find_matching_label(self, features):
        best_label = ""
        best_similarity = 0

        for label, knn in self.knn_models.items():
            distances, _ = knn.kneighbors([features])
            similarity = 1 / (1 + np.mean(distances))

            if similarity > best_similarity:
                best_similarity = similarity
                best_label = label

        return best_label, best_similarity

    def find_matching_labels(self, new_df, similarity_threshold=0.9):
        new_features = new_df[self.feature_columns].values
        matching_labels = []

        for features in new_features:
            best_label, best_similarity = self.find_matching_label(features)
            if best_similarity >= similarity_threshold:
                matching_labels.append(best_label)
            else:
                matching_labels.append("")

        return matching_labels

    def update_labels(self, new_df):
        new_df = preprocess_df(new_df)
        matching_labels = self.find_matching_labels(new_df)
        updated_df = new_df.copy()
        updated_df["label"] = matching_labels
        return updated_df

    def partial_fit(self, new_data):
        new_data = preprocess_df(new_data)
        for _, row in new_data.iterrows():
            label = row["label"]
            features = row[self.feature_columns].values
            self.label_groups[label].append(features)

            if label in self.knn_models:
                # Updating existing KNN model
                updated_features = np.array(self.label_groups[label])
                self.knn_models[label].fit(updated_features)
            else:
                # Create new KNN model for new label
                knn = NearestNeighbors(
                    n_neighbors=min(self.n_neighbors, len(self.label_groups[label])),
                    metric="cosine",
                )
                knn.fit(self.label_groups[label])
                self.knn_models[label] = knn


def process_and_update_measurements(
    con: DataFrameSQLiteOperations,
    table_name: str,
    new_measurements_df,
    metadata_columns,
):
    # Read existing measurements from the database
    try:
        existing_df = con.read_table_to_df(table_name)
    except Exception as e:
        logger.info(f"Error reading table {table_name}: {e}")
        logger.info("Assuming table doesn't exist. Proceeding with an empty DataFrame.")
        existing_df = pd.DataFrame(columns=new_measurements_df.columns)
        return new_measurements_df

    existing_df = con.read_table_to_df(table_name)

    # Initialize SimilarityCalculator
    calculator = SimilarityCalculator(metadata_columns)

    # Update labels in the new measurements dataframe
    logger.info("Updating labels based on similarity")
    updated_df = calculator.update_labels(new_measurements_df, existing_df)

    return updated_df


# Example usage
if __name__ == "__main__":
    import pandas as pd

    # Mock database connection object
    class MockConnection:
        def read_table_to_df(self, table_name):
            # Simulating reading from a database
            return pd.DataFrame(
                {
                    "grain_number": [1, 2, 3],
                    "label": ["A", "B", "C"],
                    "Area": [100, 150, 200],
                    "equivalent_diameter": [10, 12, 14],
                    "orientation": [0.5, 0.6, 0.7],
                }
            )

    # Create a mock connection
    mock_con = MockConnection()

    # Create a sample new measurements DataFrame
    new_measurements = pd.DataFrame(
        {
            "grain_number": [4, 5, 6],
            "label": ["", "", ""],
            "Area": [105, 160, 210],
            "equivalent_diameter": [10.5, 12.8, 14.5],
            "orientation": [0.52, 0.63, 0.72],
        }
    )

    metadata_columns = ["grain_number"]

    # Process and update measurements
    updated_df = process_and_update_measurements(
        mock_con, "grain_measurements", new_measurements, metadata_columns
    )

    logger.info("Updated measurements:")
    logger.info(updated_df)
