#--------------------------------------------------------
#
#   Importing required libraries
#
#--------------------------------------------------------

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import matplotlib.pyplot as plt
import joblib

#-----------------------------------------------------------------------------------------------------------------
#   Function Name : predictAttrition
#   Description :   loads the saved model and scaler, then predicts outcomes for five hard-coded employee records.
#   Input :         employee data
#   Output :        It prints whether each employee is likely to stay or leave. It returns no value(None)
#   Author :        Himani Ramesh Salunkhe
#   Date :          19/08/2026
#-----------------------------------------------------------------------------------------------------------------

def PredictAttrition(employee_data):
    data = [
        {"Age": 20,"MonthlyIncome" : 10000,"YearsAtCompany": 3,"TotalWorkingYears": 3,"DistanceFromHome": 30,"JobSatisfaction": 4,"WorkLifeBalance": 5,"OverTime": 1,"NumCompaniesWorked": 5,"TrainingTimesLastYear": 6},
        {"Age": 23,"MonthlyIncome" : 15000,"YearsAtCompany": 7,"TotalWorkingYears": 5,"DistanceFromHome": 40,"JobSatisfaction": 3,"WorkLifeBalance": 6,"OverTime": 0,"NumCompaniesWorked": 4,"TrainingTimesLastYear": 4},
        {"Age": 24,"MonthlyIncome" : 19000,"YearsAtCompany": 2,"TotalWorkingYears": 3,"DistanceFromHome": 50,"JobSatisfaction": 5,"WorkLifeBalance": 5,"OverTime": 1,"NumCompaniesWorked": 3,"TrainingTimesLastYear": 3},
        {"Age": 25,"MonthlyIncome" : 20000,"YearsAtCompany": 2,"TotalWorkingYears": 1,"DistanceFromHome": 20,"JobSatisfaction": 5,"WorkLifeBalance": 8,"OverTime": 0,"NumCompaniesWorked": 2,"TrainingTimesLastYear": 5},
        {"Age": 20,"MonthlyIncome" : 25000,"YearsAtCompany": 4,"TotalWorkingYears": 4,"DistanceFromHome": 60,"JobSatisfaction": 3,"WorkLifeBalance": 4,"OverTime": 1,"NumCompaniesWorked": 5,"TrainingTimesLastYear": 5}
    ]

    df = pd.DataFrame(data)
    print(df)
    
    loaded_model = joblib.load("Attrition_model.pkl")
    loaded_scaler = joblib.load("Attrition_scaler.pkl")
    data_scaled = loaded_scaler.transform(df[["Age","MonthlyIncome","YearsAtCompany","TotalWorkingYears","DistanceFromHome","JobSatisfaction","WorkLifeBalance","OverTime","NumCompaniesWorked","TrainingTimesLastYear"]]) 
    new_prediction = loaded_model.predict(data_scaled)

    for i in range(len(data)):
        if(new_prediction[i] == 1):
            print("Employee is likely to stay")
        else:
            print("Employee is likely to leave")

#----------------------------------------------------------------------------------------------------------------------------------------------------------
#   Function Name : main
#   Description :   reads csv file,trains and evaluates an attrition model, displays its loss curve in Streamlit, saves the model and scaler, and prints five predictions
#   Input :         None
#   Output :        None
#   Author :        Himani Ramesh Salunkhe
#   Date :          19/08/2026
#----------------------------------------------------------------------------------------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Employee Attrition Loss Curve")
    st.title("Employee Attrition Model")

    dataset = pd.read_csv("Employee_Attrition.csv")
    print("Shape of dataset : ",dataset.shape)
    print("Rows from dataset : ",dataset.shape[0])
    print("Columns from dataset : ",dataset.shape[1])
    print("Initial records from dataset are  : ")
    print(dataset[:5])
    print("null values from dataet are : ",dataset.isnull().sum())

    print("Numerical features : ")
    print(dataset.select_dtypes(include=["int64","float64"]).columns)
    print("Categorical features : ")
    print(dataset.select_dtypes(include=["object"]).columns)

    dataset["OverTime"] = dataset["OverTime"].map({"Yes" : 1,"No" : 0})
    dataset["Attrition"] = dataset["Attrition"].map({"Yes" : 1 , "No" : 0})
    print("After conversion dataset : ")
    print(dataset.head())

    X = dataset.drop("Attrition",axis=1) 
    Y = dataset["Attrition"]

    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.5,random_state=42)
    print("Input training data : ",X_train.shape)
    print("Output training data : ",Y_train.shape)
    print("Input testing data : ",X_test.shape)
    print("Output testing data : ",Y_test.shape)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.fit_transform(X_test)
    print("Scaled data : ")
    print(X_train_scaled[:5])

    model = MLPClassifier(
        hidden_layer_sizes=(8,4),           
        activation='relu',
        solver="adam",
        max_iter = 1000,
        random_state=42
    )

    model.fit(X_train_scaled,Y_train)
    print("Model training done")

    print("Number of iterations required for training : ",model.n_iter_)

    #training accuracy : 
    Y_train_pred = model.predict(X_train_scaled)
    accuracy = accuracy_score(Y_train,Y_train_pred)
    print("traing accuracy is : ",round(accuracy*100,2),"%")

    #testing accuracy:
    Y_test_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(Y_test,Y_test_pred)
    print("testing accuracy : ",round(accuracy*100,2),"%")

    
    cm = confusion_matrix(Y_test,Y_test_pred)
    print("confusion matrix : ",cm)

    fig, ax = plt.subplots()
    ax.plot(model.loss_curve_)
    ax.set_title("Loss Curve")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Loss")
    st.pyplot(fig)
    plt.close(fig)

    joblib.dump(model,"Attrition_model.pkl")
    joblib.dump(scaler,"Attrition_scaler.pkl")

    #loaded_model = joblib.load("Attrition_model.pkl")
    #loaded_scaler = joblib.load("Attrition_scaler.pkl")
    PredictAttrition(dataset)

#--------------------------------------------
#
#   Starter of the automation script
#
#--------------------------------------------                
if __name__ == "__main__":
    main()


# FINAL CONCLUSION OF MODEL : 
# the model is showing signs of "OVERFITTING" because the training accuracy is (87.2%) is significantly higher
#  than the testing accuracy (78.4%).the model performs better on training data but its performance decreases on unseen test data