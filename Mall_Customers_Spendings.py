#--------------------------------------------------------
#
#   Importing required libraries
#
#--------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

#------------------------------------------------------------------------------
#   Function Name : main
#   Description :   Load the data from CSV and perform ML pipeline operations
#   Input :         None
#   Output :        None
#   Author :        Himani Ramesh Salunkhe
#   Date :          24/08/2026
#------------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Mall Customers - Elbow Method")
    st.title("Mall Customers: Elbow Method")

    #-------------------------------------------
    # Step 1 : Load the data
    #-------------------------------------------
    df = pd.read_csv("Mall_Customers.csv")

    print("Dataset loaded with values")
    print(df.head())

    print("Missing values : ")
    print(df.isnull().sum())  

    #-------------------------------------------
    # Step 2 : Feature selection
    #-------------------------------------------
    X = df[["AnnualIncome", "SpendingScore"]]

    print("Selected fetures : ")
    print(X.head())

    #-------------------------------------------
    # Step 3 : Scale the data
    #-------------------------------------------
    scalar = StandardScaler()

    X_scaled = scalar.fit_transform(X)

    print("Scaled data : ")
    print(X_scaled[:5])

    #-------------------------------------------
    # Step 4 : Elbow method
    #-------------------------------------------

    WCSS = []

    for k in range(1,11):
        model = KMeans(
            n_clusters = k,
            random_state=42,
            n_init=10
        )

        model.fit(X_scaled)

        WCSS.append(model.inertia_)

    print("Values of WCSS : ")
    for i in range(len(WCSS)):
        print(f"{i+1} : {WCSS[i]}")

    #-------------------------------------------
    # Step 5 : Visualisation
    #-------------------------------------------

    fig, ax = plt.subplots()
    ax.plot(range(1, 11), WCSS, marker="o")
    ax.set_xlabel("Number of clusters : k")
    ax.set_ylabel("WCSS")
    ax.set_title("Marvellous Elbow method")
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)

    #-------------------------------------------
    # Step 6 : Final model
    #-------------------------------------------
    model = KMeans(
                n_clusters = 4,
                random_state=42,
                n_init=10
            )

    clusters = model.fit_predict(X_scaled)

    df["Cluster"] = clusters

    print("Dataset with clusters : ")
    print(df.head(100))

#--------------------------------------------
#
#   Starter of the automation script
#
#--------------------------------------------
if __name__ == "__main__":
    main()
