#--------------------------------------------------------
#
#   Importing required libraries
#
#--------------------------------------------------------
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

#-------------------------------------------
# Step 1 : Load the data
#-------------------------------------------
df = pd.read_csv("customer_churn.csv")

print("-"*40)
print("Customer Dataset : ")
print(df)
print("-"*40)

#-------------------------------------------
# Step 2 : Feature selection
#-------------------------------------------
X = df[["Age","Tenure","MonthlyCharges","SupportCalls"]]
Y = df["Churn"]

#-------------------------------------------
# Step 3 : Split the data
#-------------------------------------------
X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

#-------------------------------------------
# Step 4 : Decide and Train the model
#-------------------------------------------
model = LogisticRegression(max_iter=1000)

model.fit(X_train,Y_train)

#-------------------------------------------
# Step 5 : Predict the model
#-------------------------------------------
Y_pred = model.predict(X_test)

accuracy = accuracy_score(Y_test,Y_pred)

print("Accuracy is : ",accuracy)

print("Confusion Matrix")
print(confusion_matrix(Y_test,Y_pred))

joblib.dump(model,"Marvellous_ML_Customer_Churn.pkl")

print("Model saved succesfully")