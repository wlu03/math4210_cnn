# data.py: shared load function for rf, lr, kNN and SVM 
import keras
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split


def load(name, seed=0):
    if name == "orl":  # 40 people x 10 photos; 3 per person kept for testing
        faces = fetch_olivetti_faces()
        return train_test_split(faces.data, faces.target, test_size=120,
                                stratify=faces.target, random_state=seed)
    data = {"mnist": keras.datasets.mnist, "fashion": keras.datasets.fashion_mnist, "cifar10": keras.datasets.cifar10}[name]
    (X_train, y_train), (X_test, y_test) = data.load_data()  # official train/test split
    flat = lambda X: X.reshape(len(X), -1).astype("float32") / 255
    return flat(X_train), flat(X_test), y_train.ravel(), y_test.ravel()