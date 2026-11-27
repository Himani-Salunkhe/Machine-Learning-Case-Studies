#--------------------------------------------------------
#
#   Importing required libraries
#
#--------------------------------------------------------
import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import joblib
#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#   Function Name : predictDefault
#   Description :   predict default risk for employee/borrower records, It loads the saved scaler and model, then prints “High default risk” or “Low default risk”
#   Input :         data
#   Output :        None
#   Author :        Himani Ramesh Salunkhe
#   Date :          26/08/2026
#---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def predictDefault(data):
    data = [
            {"Age": 20,"Income" : 10000,"LoanAmount": 300000,"CreditScore": 314,"EmploymentYears": 30,"ExistingLoans": 4,"MonthlyDebt": 5000,"LoanTerm": 17,"PreviousDefault": 1,"HomeOwnership": 0},
            {"Age": 23,"Income" : 15000,"LoanAmount": 700000,"CreditScore": 567,"EmploymentYears": 40,"ExistingLoans": 3,"MonthlyDebt": 6000,"LoanTerm": 80,"PreviousDefault": 0,"HomeOwnership": 1},
            {"Age": 24,"Income" : 19000,"LoanAmount": 200000,"CreditScore": 358,"EmploymentYears": 50,"ExistingLoans": 5,"MonthlyDebt": 5000,"LoanTerm": 10,"PreviousDefault": 0,"HomeOwnership": 1},
            {"Age": 25,"Income" : 20000,"LoanAmount": 200000,"CreditScore": 190,"EmploymentYears": 20,"ExistingLoans": 5,"MonthlyDebt": 8000,"LoanTerm": 97,"PreviousDefault": 1,"HomeOwnership": 2},
            {"Age": 20,"Income" : 25000,"LoanAmount": 400000,"CreditScore": 438,"EmploymentYears": 60,"ExistingLoans": 3,"MonthlyDebt": 4000,"LoanTerm": 45,"PreviousDefault": 1,"HomeOwnership": 2}
        ]

    df = pd.DataFrame(data)
    print(df)

    loaded_scaler = joblib.load("Loan_Default_scaler.pkl")
    loaded_model = joblib.load("Loan_Default_model.pkl")
    scaled_data = loaded_scaler.transform(df[["Age","Income","LoanAmount","CreditScore","EmploymentYears","ExistingLoans","MonthlyDebt","LoanTerm","PreviousDefault","HomeOwnership"]])
    new_prediction = loaded_model.predict(scaled_data)

    for i in range(len(data)):
        if(new_prediction[0] == 1):
            print("High defult risk")
        else:
            print("Low default risk")    

#------------------------------------------------------------------------------
#   Function Name : main
#   Description :   Load the data from CSV and perform ML pipeline operations
#   Input :         csv file path
#   Output :        NumPy array
#   Author :        Himani Ramesh Salunkhe
#   Date :          26/08/2026
#------------------------------------------------------------------------------
def main():
    dataset = pd.read_csv("Loan_Default.csv")
    print("some entries from dataset are : ",dataset[:5])
    print("Shape of dataset : ",dataset.shape)
    print("Rows from dataset are : ",dataset.shape[0])
    print("Columns from dataset are : ",dataset.shape[1])
    print("Null values from dataset are : ",dataset.isnull().sum())


    print("Categorical Features : ")
    print(dataset.select_dtypes(include=["int64","float64"]).columns)
    print("Numerical Features : ")
    print(dataset.select_dtypes(include=["object"]).columns)

    dataset["PreviousDefault"] = dataset["PreviousDefault"].map({"Yes" : 1, "No" : 0})
    dataset["HomeOwnership"] = dataset["HomeOwnership"].map({"Own" : 0, "Rent" : 1, "Mortgage" : 2})
    print("Data after Encoding : ")
    print(dataset.head())

    X = dataset.drop("Default",axis=1)
    Y = dataset["Default"]

    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.5,random_state=42)
    print("Training input : ",X_train.shape)
    print("Testing input : ",X_test.shape)
    print("Training output : ",Y_train.shape)
    print("Testing output : ",Y_test.shape)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.fit_transform(X_test)
    print("Scaled data: ")
    print(X_train_scaled[:5])

    model = MLPClassifier(
        hidden_layer_sizes=(32,16),
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_scaled,Y_train)
    print("Model training done")

    print("Number of iterations required for training is : ",model.n_iter_)

    Y_pred = model.predict(X_test_scaled)
    print("Model testing done")

    print("Confusion Matrix : ")
    cm = confusion_matrix(Y_test,Y_pred)
    print(cm)

    print("Classification Report : ")
    cr = classification_report(Y_test,Y_pred)
    print(cr)

    plt.plot(model.loss_curve_)
    plt.title("Loss Curve")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.show()

    joblib.dump(model,"Loan_Default_model.pkl")
    joblib.dump(scaler,"Loan_Default_scaler.pkl")

    predictDefault(dataset)


if __name__ == "__main__":
    main()