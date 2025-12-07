import pandas as pd 
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense , Input
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import os
import joblib
from tensorflow.keras.utils import to_categorical


MODEL_FILE = "model"
PIPELINE_FILE = "pipeline.pkl"


def BUILD_PIPELINE(num_attri):
    num_pipeline = Pipeline([
        ('std_scaler', StandardScaler()),
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attri),
    ])

    return full_pipeline


if not os.path.exists(MODEL_FILE):

    data = pd.read_csv("Mnist_traindataset.csv")

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in split.split(data, data['label']):
        strat_train_set = data.loc[train_index]
        strat_test_set = data.loc[test_index]

    strat_test_set.to_csv("input.csv", index=False)

    Train_features = strat_train_set.drop("label", axis=1)
    Train_labels = strat_train_set["label"].copy()

    # BUILD FULL PIPELINE (only numeric)
    full_pipeline = BUILD_PIPELINE(Train_features.columns)

    # TRANSFORM TRAIN DATA
    Train_prepared = full_pipeline.fit_transform(Train_features)

    # CONVERT LABELS TO ONE-HOT
    Train_labels = to_categorical(Train_labels, num_classes=10)

    # BUILD MODEL
    model = Sequential([
        Input(shape=(Train_prepared.shape[1],)),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    model.fit(Train_prepared, Train_labels, epochs=10, batch_size=64)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(full_pipeline, PIPELINE_FILE)
    print("Model trained and saved.")

else:
    print("Model already exists. Loading the model...")
    model = joblib.load(MODEL_FILE)
    full_pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")

    X = input_data.drop("label", axis=1)
    y_test = input_data["label"]

    X_transformed = full_pipeline.transform(X)

    y_test = to_categorical(y_test, num_classes=10)

    loss, acc = model.evaluate(X_transformed, y_test)

    print(f"\n📌 Test Results:")
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {acc:.4f}")

    predictions = model.predict(X_transformed)
    predicted_labels = np.argmax(predictions, axis=1)

    input_data['Predicted_Label'] = predicted_labels
    input_data.to_csv("predictions.csv", index=False)

    print("Predictions saved to predictions.csv.")
