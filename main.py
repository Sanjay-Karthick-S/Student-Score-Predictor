import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error,r2_score
import pickle
data = {
    "Study_Hours": [2, 3, 4, 5, 1, 6, 7, 8, 2.5, 3.5, 4.5, 5.5],
    "Sleep_Hours": [8, 7, 6, 5, 9, 5, 4, 3, 8.5, 7.5, 6.5, 5.5],
    "Exam_Score":  [65, 70, 75, 80, 60, 85, 88, 92, 68, 73, 78, 83]
}

d=pd.DataFrame(data)
print(d)

sns.pairplot(d,diag_kind="kde",height=2.5)
plt.suptitle("Feature Relations",y=1.02)
# plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(d.corr(),annot=True,cmap="PiYG",fmt=".2f")
plt.title("Correlation Heatmap")
# plt.show()

x=d[["Study_Hours","Sleep_Hours"]]
y=d["Exam_Score"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
poly=PolynomialFeatures(degree=2)
x_train_poly=poly.fit_transform(x_train)
x_test_poly=poly.transform(x_test)

poly_model=LinearRegression()
poly_model.fit(x_train_poly,y_train)

y_pred_poly=poly_model.predict(x_test_poly)
print(y_test,y_pred_poly)

mse_poly=mean_squared_error(y_test,y_pred_poly)
r2_poly=r2_score(y_test,y_pred_poly)
print(f"Polynomial Regression - MSE: {mse_poly:.2f}, R²: {r2_poly:.2f}")

plt.figure(figsize=(6,4))
plt.scatter(y_test,y_pred_poly,color="purple",edgecolors="face",s=80)
plt.plot([y.min(),y.max()],[y.min(),y.max()],"r--",lw=2)
plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Prediction Error Plot(Polynomial Regression)")
# plt.show()

def predict_exam_score(study, sleep):
    new_df = pd.DataFrame({"Study_Hours": [study], "Sleep_Hours": [sleep]})
    new_df_poly = poly.transform(new_df)
    return poly_model.predict(new_df_poly)[0]

with open("model.pkl","wb") as f:
    pickle.dump(poly_model,f)

with open("poly_transform.pkl","wb") as f:
    pickle.dump(poly,f)
