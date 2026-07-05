import matplotlib.pyplot as plt
import mlflow 
import numpy as np
import pandas as pd 
import seaborn as sns
import sklearn
import mlflow.sklearn as sk
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.metrics import roc_auc_score,accuracy_score,precision_score , recall_score,confusion_matrix
#load the data

mlflow.set_tracking_uri('http://127.0.0.1:5000')
data= load_wine()
x=data.data
y=data.target

#train test split
xt,xte,yt,yte = train_test_split(x,y,test_size=.2,random_state=21)
mlflow.set_experiment("only practice")
#params
n_estimators=8
max_depth=4

with mlflow.start_run():
    model=RandomForestClassifier(max_depth=max_depth,n_estimators=n_estimators,random_state=2)
    model.fit(xt,yt)
    yp=model.predict(xte)
    acc=accuracy_score(yte,yp)
    mlflow.log_metric("accuracy",acc)
    mlflow.log_params({"n_estimators":n_estimators})
    mlflow.log_params({"max_depth":max_depth})
    #confusion matrix
    cm=confusion_matrix(yte,yp)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm,annot=True,fmt='d',cmap="Blues",xticklabels=data.target_names,yticklabels=data.target_names)
    plt.ylabel("Actual")
    plt.xlabel('Predict')
    plt.title("confusion metrix") 
    plt.savefig("confusion.png")
    mlflow.log_artifact("confusion.png")
    mlflow.log_artifact(__file__)
    print(acc)