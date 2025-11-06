from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from loguru import logger

def preprocess_df(df):
    # Basic preprocessing steps to handle missing values
    # Convert columns to numeric and fill missing values
    # for column in df.columns:
        # df[column] = pd.to_numeric(df[column], errors='coerce')

    # Drop rows with any NaN values in feature columns
    df.dropna(subset=["grain_number"], inplace=True)
    return df.applymap(lambda x: "" if pd.isna(x) or x == "" or x is None else x)


class KNNLabelMatcher:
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
            if features:  # Make sure there's data to fit
                knn = NearestNeighbors(
                    n_neighbors=min(self.n_neighbors, len(features)), metric="cosine"
                )
                knn.fit(features)
                self.knn_models[label] = knn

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

    def find_matching_label(self, features, feature_id=0):
        best_label = ""
        best_similarity = 0

        for label, knn in self.knn_models.items():
            distances, _ = knn.kneighbors([features])
            similarity = 1 / (1 + np.mean(distances))
            logger.info(f"Feature id {feature_id} | Label: {label} | similarity: {similarity}")

            if similarity > best_similarity:
                best_similarity = similarity
                best_label = label

        return best_label, best_similarity

    def find_matching_labels(self, new_df, similarity_threshold=0.9):
        new_features = new_df[self.feature_columns].values
        matching_labels = []

        for idx, features in enumerate(new_features):
            best_label, best_similarity = self.find_matching_label(features, feature_id=idx)
            if best_similarity >= similarity_threshold:
                logger.info(f"Best label: {best_label}, similarity: {best_similarity}")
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
