#convolutional neural network (CNN) on MNIST, Fashion-MNIST, CIFAR-10 and ORL faces.
import time
import numpy as np, pandas as pd, keras
from keras import layers
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

#Needs different load function b/c can't use flattened images
def load(name, seed=0):
    if name == "orl":  # 40 people x 10 photos; 3 per person kept for testing this is because of small dataset
        faces = fetch_olivetti_faces()
        return train_test_split(faces.images[..., None], faces.target, test_size=120, stratify=faces.target, random_state=seed)
    data = {"mnist": keras.datasets.mnist, "fashion": keras.datasets.fashion_mnist, "cifar10": keras.datasets.cifar10}[name]
    (X_train, y_train), (X_test, y_test) = data.load_data()
    shaped = lambda X: (X[..., None] if X.ndim == 3 else X).astype("float32") / 255
    return shaped(X_train), shaped(X_test), y_train.ravel(), y_test.ravel()


#Helper function to build models
def make_cnn(input_shape, n_classes):
    return keras.Sequential([keras.Input(input_shape), layers.Conv2D(32, 3, activation="relu"), 
                             layers.MaxPooling2D(), layers.Conv2D(64, 3, activation="relu"),
                             layers.MaxPooling2D(), layers.Flatten(), layers.Dense(n_classes, activation="softmax")])

EPOCHS = {"orl": 60, "mnist": 5, "fashion": 10, "cifar10": 15}
BATCH = {"orl": 16, "mnist": 128, "fashion": 128, "cifar10": 128}

rows = []
for name in ["orl", "mnist", "fashion", "cifar10"]:
    for seed in ([0, 1, 2, 3, 4] if name == "orl" else [0]):

        #Get X, Y, train, test
        X_train, X_test, y_train, y_test = load(name, seed)
        keras.utils.set_random_seed(seed)

        #Build Model
        cnn = make_cnn(X_train.shape[1:], n_classes=len(np.unique(y_train)))
        cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

        #Build Model
        start = time.perf_counter()
        cnn.fit(X_train, y_train, epochs=EPOCHS[name], batch_size=BATCH[name])
        train_seconds = time.perf_counter() - start

        #Train the model
        start = time.perf_counter()
        pred = cnn.predict(X_test).argmax(axis=1)
        predict_seconds = time.perf_counter() - start

        #Create Output Table
        rows.append(dict(dataset=name, seed=seed, n_train=len(y_train), n_test=len(y_test),
                         accuracy=accuracy_score(y_test, pred),
                         macro_f1=f1_score(y_test, pred, average="macro"),
                         train_accuracy=accuracy_score(y_train, cnn.predict(X_train).argmax(axis=1)),
                         train_seconds=round(train_seconds, 1), predict_seconds=round(predict_seconds, 2)))

        #Save output table
        pd.DataFrame(rows).to_csv("nn_results.csv", index=False)
        print(rows[-1], flush=True)