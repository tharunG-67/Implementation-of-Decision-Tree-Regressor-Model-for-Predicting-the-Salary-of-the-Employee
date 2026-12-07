# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1. Import the required libraries such as NumPy, Matplotlib, and Scikit-learn.
2. Create a dataset containing the experience and salary details of 5 employees.
3. Initialize and train the Decision Tree Regressor model using the dataset.
4. Predict the salaries of all 5 employees based on their years of experience.
5. Calculate the Mean Squared Error (MSE) and R² score and display the results.

## Program:
```
/*
Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
Developed by: THARUN G
RegisterNumber:  212224250019
*/
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

X = np.array([[1], [2], [3], [4], [5]])

y = np.array([20000, 25000, 30000, 35000, 40000])

model = DecisionTreeRegressor(random_state=42)
model.fit(X, y)

y_pred = model.predict(X)

print("Employee Experience and Predicted Salary")

for i in range(len(X)):
    print("Experience:", X[i][0], "Years",
          "Salary:", y_pred[i])

print("\nMean Squared Error:", mean_squared_error(y, y_pred))
print("R2 Score:", r2_score(y, y_pred))

plt.scatter(X, y, color='blue', label='Actual Salary')
plt.plot(X, y_pred, color='red', label='Predicted Salary')
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Employee Salary Prediction")
plt.legend()
plt.show()
```

## Output:
<img width="511" height="193" alt="image" src="https://github.com/user-attachments/assets/1686c19c-074a-4067-ade5-a0b3cdae9fc0" />

<img width="589" height="455" alt="image" src="https://github.com/user-attachments/assets/bc3465e3-9636-4954-98c7-2f6047f7627e" />



## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.

