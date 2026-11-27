#--------------------------------------------------------
#
#   Importing required libraries
#
#--------------------------------------------------------

import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ML_Advertising_Agency.pkl"

#------------------------------------------------------------------------------
#   Function Name : marvellousregression
#   Description :   Load the data from CSV and perform ML pipeline operations
#   Input :         csv file path
#   Output :        NumPy array
#   Author :        Himani Ramesh Salunkhe
#   Date :          15/08/2026
#------------------------------------------------------------------------------

def marvellousregression(datapath):
    #--------------------------------------------------------
    # step 1 : load the dataset
    #--------------------------------------------------------
    border = "-"*50

    df = pd.read_csv(datapath)
    print(border)
    print("Dataset loaded successfully")
    print(border)

    print(df.head())
    #--------------------------------------------------------
    # step 2 : EDA /  clean the data
    #--------------------------------------------------------
    if "Unnamed : 0" in df.columns:
        df = df.drop(columns=["Unnamed : 0"])
        print(df.head())

    print(border)
    #--------------------------------------------------------
    # step 3 : Check missing values
    #--------------------------------------------------------
    print("Missing values are : ")
    print(df.isnull().sum())  
    print(border)

    #--------------------------------------------------------
    #step 4 : Statistical report 
    #--------------------------------------------------------
    print("Statistical report is : ")
    print(df.describe())
    print(border)

    #--------------------------------------------------------
    # step 5 : Coorelation
    #--------------------------------------------------------
    print("Coorelation is : ")
    print(df.corr())
    print(border)

    #--------------------------------------------------------
    # step 6 : Decide independent and dependent variables
    #--------------------------------------------------------
    X = df[["TV","radio","newspaper"]]
    Y = df["sales"]

    print("Independent variables are : ")
    print(X.head())
    print(border)

    print("Dependent variables are : ")
    print(Y.head())
    print(border)

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)

    print(border)

    #--------------------------------------------------------
    # step 7 : Split the dataset
    #--------------------------------------------------------
    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.5,random_state=42)
    print("Dataset splited successfully")
    print(border)

    print("X shape : ",X.shape)
    print("Y shape : ",Y.shape)
    print(border)

    print("X train shape : ",X_train.shape)
    print("X test shape : ",X_test.shape)
    print(border)

    print("Y train shape : ",Y_train.shape)
    print("Y test shape : ",Y_test.shape)
    print(border)

    #--------------------------------------------------------
    # step 8 : Decide and train the model
    #--------------------------------------------------------
    model = LinearRegression()

    model = model.fit(X_train,Y_train)
    print("Model trained successfully")
    print(border)

    joblib.dump(model, MODEL_PATH)
    print("Model saved to : ", MODEL_PATH)
    print(border)

    #--------------------------------------------------------
    # step 9 : Test the model
    #--------------------------------------------------------
    Y_pred = model.predict(X_test)
    print("Model prediction done")
    print(border)

    print("Expected Results are : ")
    print(Y_test)
    print(border)

    print("Predicted Results are : ")
    print(Y_pred)
    print(border)
    #--------------------------------------------------------
    # step 10 : Evaluate the model
    #--------------------------------------------------------
    MSE = mean_squared_error(Y_test,Y_pred)
    RMSE = np.sqrt(MSE)
    R2 = r2_score(Y_test,Y_pred)

    print("MSE : ",MSE)
    print("RMSE : ",RMSE)
    print("R2 : ",R2)
    print(border)

    #--------------------------------------------------------
    # step 11 : Find the coefficient
    #--------------------------------------------------------
    print("Coefficient of TV : ",model.coef_[0])
    print("Coefficient of radio : ",model.coef_[1])
    print("Coefficient of newspaper : ",model.coef_[2])

    print("Intercept is : ",round(model.intercept_,2),"%")
    print(border)

#------------------------------------------------------------------------------
#   Function Name : main
#   Description :   Function to call the MarvellousRegression function
#   Input :         None
#   Output :        None
#   Author :        Himani Ramesh Salunkhe
#   Date :          15/08/2026
#------------------------------------------------------------------------------
def main():
    marvellousregression(BASE_DIR / "Datasets" / "Advertising.csv")

#--------------------------------------------
#
#   Starter of the automation script
#
#--------------------------------------------
if __name__ == "__main__":
    main()