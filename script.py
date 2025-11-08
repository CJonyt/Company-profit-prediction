#Partie 2 Exercice2

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error ,r2_score




df = pd.read_csv("entreprises.csv")



#Q1

##Info and description about the dataset 
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
print("Shape : " , df.shape)

##Visualize the data
###Histogram
df.hist(bins = 20, figsize=(10,8))
plt.show()



pd.plotting.scatter_matrix(df, figsize=(10,10));
df_final = pd.get_dummies(df, drop_first=True)
df_final
df_final.corr()


#Q2

X = df_final[['R&D Spend']]
y = df_final['Profit']


X_train , X_test, y_train , y_test = train_test_split(X,y , test_size=0.2 , random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("Intercept :" , model.intercept_)
print("Coefficient:", model.coef_[0])
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 score" , r2_score(y_test, y_pred))

#visualisation

plt.scatter(X_test , y_test , color ="blue", label = "Actual profit")
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted Profit')
plt.xlabel('R&D Spend')
plt.ylabel('Profit')
plt.title('Simple Linear Regression: R&D Spend vs Profit')
plt.legend()
plt.show()