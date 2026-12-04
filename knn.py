# knn_all.py - k-nearest neighbours (k-NN) on MNIST, Fashion-MNIST, CIFAR-10 and ORL faces.
import time
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from data import load

rows = []
for name in ["orl", "mnist", "fashion", "cifar10"]:
    for seed in ([0, 1, 2, 3, 4] if name == "orl" else [0]):

        #Get X, Y, train, test
        X_train, X_test, y_train, y_test = load(name, seed)
    
        #Build Model        
        knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)

        #Train the model
        start = time.perf_counter()
        knn.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start

        #Make Predictions
        start = time.perf_counter()
        pred = knn.predict(X_test)
        predict_seconds = time.perf_counter() - start

        #Create Output Table
        rows.append(dict(dataset=name, seed=seed, n_train=len(y_train), n_test=len(y_test),
                         accuracy=accuracy_score(y_test, pred),
                         macro_f1=f1_score(y_test, pred, average="macro"),
                         train_accuracy=accuracy_score(y_train[:5000], knn.predict(X_train[:5000])),  # first 5,000 only: k-NN is slow to predict
                         train_seconds=round(train_seconds, 1), predict_seconds=round(predict_seconds, 2)))
        
        #Save output table
        pd.DataFrame(rows).to_csv("knn_results.csv", index=False)
        print(rows[-1], flush=True)