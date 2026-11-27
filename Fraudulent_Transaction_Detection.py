#--------------------------------------------------------
#
#   Importing required libraries
#
#--------------------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

#----------------------------------------------------------------------------------------------------------------------------------------------------------
#   Function Name : main
#   Description :   reads csv file,trains and reports metrics for several classifiers
#   Input :         None
#   Output :        None
#   Author :        Himani Ramesh Salunkhe
#   Date :          19/08/2026
#----------------------------------------------------------------------------------------------------------------------------------------------------------

def main():
    dataset = "fraud_detection_dataset.csv"
    df = pd.read_csv(dataset)
    print("dataset loaded successfully")
    print("Null cells are : ")
    print(df.isnull().sum())
    print("Initial values from dataset are : ")
    print(df.head())

    X = df.drop(columns=["Fraud"])
    Y = df["Fraud"]

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)

    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.5,random_state=42)

    Decision_tree_model = DecisionTreeClassifier(random_state=42)
    Decision_tree_model = Decision_tree_model.fit(X_train,Y_train)
    Y_pred = Decision_tree_model.predict(X_test)
    accuracy_D = accuracy_score(Y_test,Y_pred)
    print("Accuracy is : ",accuracy_D)

    Basemodel_bagging = DecisionTreeClassifier(random_state=42)
    Baigging_model = BaggingClassifier(estimator=Basemodel_bagging,n_estimators=20,random_state=42)
    Baigging_model = Baigging_model.fit(X_train,Y_train)
    Y_pred = Baigging_model.predict(X_test)
    accuracy_B = accuracy_score(Y_test,Y_pred)
    print("Accuracy is : ",accuracy_B)
    print("Confusion matrix : ")
    print(confusion_matrix(Y_test,Y_pred))
    print("Classification report : ")
    print(classification_report(Y_test,Y_pred))

    random_forest_model = RandomForestClassifier(n_estimators=10,random_state=42)
    random_forest_model = random_forest_model.fit(X_train,Y_train)
    Y_pred = random_forest_model.predict(X_test)
    accuracy_R = accuracy_score(Y_test,Y_pred)
    print("Accuracy is : ",accuracy_R)
    print("Confusion matrix : ")
    print(confusion_matrix(Y_test,Y_pred))
    print("Classification report : ")
    print(classification_report(Y_test,Y_pred))


    Adaboost_model = AdaBoostClassifier(n_estimators=50,learning_rate=1.0,random_state=42)
    Adaboost_model = Adaboost_model.fit(X_train,Y_train)
    Y_pred = Adaboost_model.predict(X_test)
    accuracy_A = accuracy_score(Y_test,Y_pred)
    print("Accuracy is : ",accuracy_A)
    print("Confusion matrix : ")
    print(confusion_matrix(Y_test,Y_pred))
    print("Classification report : ")
    print(classification_report(Y_test,Y_pred))


    voting_model = VotingClassifier(estimators=[('decision_tree',Decision_tree_model),('rf',random_forest_model),('ada',Adaboost_model),('bagg',Baigging_model)],voting='hard')
    voting_model = voting_model.fit(X_train,Y_train)
    voting_model = voting_model.predict(X_test)
    accuracy_V = accuracy_score(Y_test,Y_pred)
    
    print("Accuracy is : ",accuracy_V)
    print("Confusion matrix : ")
    print(confusion_matrix(Y_test,Y_pred))
    print("Classification report : ")
    print(classification_report(Y_test,Y_pred))

#--------------------------------------------
#
#   Starter of the automation script
#
#--------------------------------------------  

if __name__ == "__main__":
    main()