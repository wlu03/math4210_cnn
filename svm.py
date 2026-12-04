# svm_all.py - support vector machine (SVM) on MNIST, Fashion-MNIST, CIFAR-10 and ORL faces.
import time
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from data import load

rows = []
for name in ["orl", "mnist", "fashion", "cifar10"]:
    for seed in ([0, 1, 2, 3, 4] if name == "orl" else [0]):

        #Get X, Y, train, test
        X_train, X_test, y_train, y_test = load(name, seed)

        #SVM is slow, had to trim dataset to make this run in a reasonable amount of time
        if len(y_train) > 10000:
            X_train, _, y_train, _ = train_test_split(X_train, y_train, train_size=10000, stratify=y_train, random_state=seed)

        #Build Model
        svm = SVC(kernel="rbf", C=10, gamma="scale")

        #Train the model
        start = time.perf_counter()
        svm.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start

        #Make Predictions
        start = time.perf_counter()
        pred = svm.predict(X_test)
        predict_seconds = time.perf_counter() - start
        
        #Create Output Table
        rows.append(dict(dataset=name, seed=seed, n_train=len(y_train), n_test=len(y_test),
                         accuracy=accuracy_score(y_test, pred),
                         macro_f1=f1_score(y_test, pred, average="macro"),
                         train_accuracy=accuracy_score(y_train, svm.predict(X_train)),
                         train_seconds=round(train_seconds, 1), predict_seconds=round(predict_seconds, 2)))
        
        #Save output table
        pd.DataFrame(rows).to_csv("svm_results.csv", index=False)
        print(rows[-1], flush=True)