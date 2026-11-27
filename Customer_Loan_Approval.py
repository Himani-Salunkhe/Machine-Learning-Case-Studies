#--------------------------------------------------------
#
#   Importing required libraries
#
#--------------------------------------------------------

from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

#------------------------------------------------------------------------------
#   Function Name : main
#   Description :   Load the data from CSV and perform ML pipeline operations
#   Input :         csv file path
#   Output :        NumPy array
#   Author :        Himani Ramesh Salunkhe
#   Date :          17/08/2026
#------------------------------------------------------------------------------

def main():
    dataset = "customer_loan_approval.csv"
    df = pd.read_csv(dataset)
    print("dataset loaded successfully")

    print("Number of rows : ",df.shape[0])
    print("Number of columns are : ",df.shape[1])
    print("First few records : ")
    print(df.head())

    print("Total null cells are : ",df.isnull().sum())

    print("Information about csv : ",df.describe())

    X = df.drop(columns=["LoanApproved"])
    Y = df["LoanApproved"]

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)

    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.5,random_state=42)

    # Model creation : 

    # 1).Logistic Regression
    Logistic_model = LogisticRegression(max_iter=1000)
    print("Logistic model created successfully")
    Logistic_model = Logistic_model.fit(X_train,Y_train)
    Y_pred_Logistic = Logistic_model.predict(X_test)
    accuracy_L = accuracy_score(Y_test,Y_pred_Logistic)
    print("Accuracy of Logistic model is : ",accuracy_L)

    # 2). KNN model
    KNN_model = KNeighborsClassifier(n_neighbors=5)
    print("KNN model created successfully")
    KNN_model = KNN_model.fit(X_train,Y_train)
    Y_pred_KNN = KNN_model.predict(X_test)
    accuracy_K = accuracy_score(Y_test,Y_pred_KNN)
    print("Accuracy of Logistic model is : ",accuracy_K)

    # 3).Decision tree
    Decision_tree_model = DecisionTreeClassifier(random_state=42)
    print("Decision tree model created successfully")
    Decision_tree_model = Decision_tree_model.fit(X_train,Y_train)
    Y_pred_DT = Decision_tree_model.predict(X_test)
    accuracy_D = accuracy_score(Y_test,Y_pred_DT)
    print("Accuracy of Logistic model is : ",accuracy_D)

    # Voting Classifier : Hard
    model = VotingClassifier(estimators=[('decision_tree',Decision_tree_model),('logistic',Logistic_model),('knn',KNN_model)],voting="hard")
    
    model = model.fit(X_train,Y_train)
    Y_pred = model.predict(X_test)
    accuracy_H = accuracy_score(Y_test,Y_pred)
    print("Accuracy is : ",accuracy_H)

    # Voting Classifier : Soft
    model = VotingClassifier(estimators=[('decision_tree',Decision_tree_model),('logistic',Logistic_model),('knn',KNN_model)],voting="soft")

    model = model.fit(X_train,Y_train)
    Y_pred = model.predict(X_test)
    accuracy_S = accuracy_score(Y_test,Y_pred)
    print("Accuracy is : ",accuracy_S)


    print("--------------------------------------------------------------------")
    print("Comparative accuracy between models is as follows")
    print("--------------------------------------------------------------------")

    print("accuracy of Logistic regression : ",accuracy_L)
    print("accuracy of KNN classifier : ",accuracy_K)
    print("accuracy of Decision Tree : ",accuracy_D)
    print("accuracy of Ensemble Voting HARD : ",accuracy_H)
    print("accuracy of Ensemble Voting SOFT : ",accuracy_S)

    print("--------------------------------------------------------------------")
    print("Thank You")
    print("--------------------------------------------------------------------")

#--------------------------------------------
#
#   Starter of the automation script
#
#--------------------------------------------
if __name__ == "__main__":
    main()