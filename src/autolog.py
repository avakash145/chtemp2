import mlflow 
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split 
import matplotlib.pyplot as plt 
import seaborn as sns
mlflow.set_tracking_uri("https://127.0.0.1:5000")

data=load_wine()
x=data.data 
y=data.target 
xt,xte,yt,yte=train_test_split(x,y,test_size=0.2,random_state=2)
max_depth=4
n_estimators=6
mlflow.autolog()
mlflow.set_experiment('exp for auto log')
with mlflow.start_run():
    model=RandomForestClassifier(max_depth=max_depth,n_estimators=n_estimators,random_state=3)
    model.fit(xt,yt)
    yp=model.predict(xte)
    acc=accuracy_score(yte,yp)

    cm=confusion_matrix(yte,yp)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=data.target_names,yticklabels=data.target_names)
    plt.ylabel('actual')
    plt.xlabel('predicted')
    plt.title('confusion matrix')
    plt.savefig('confusion.png')
    mlflow.log_artifact(__file__)
    mlflow.set_tags({"Author":"Avakash","Project":"Wine classification"})
    print(acc)