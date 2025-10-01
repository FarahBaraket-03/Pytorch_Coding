#%% import libraries
import numpy as np
import pandas as pd
import torch
import torch.nn as nn 
import seaborn as sns



#%% data import
# ! Load the data
cars_file = 'https://gist.githubusercontent.com/noamross/e5d3e859aa0c794be10b/raw/b999fb4425b54c63cab088c0ce2c0d6ce961a563/cars.csv'
cars = pd.read_csv(cars_file)
cars.head()

# ! Visualize the data
#%% visualise the model
sns.scatterplot(x='wt', y='mpg', data=cars)
sns.regplot(x='wt', y='mpg', data=cars)


# * turn the data into tensors

#%% turn the data into tensors

car_list = cars.wt.values
x_np = np.array(car_list, dtype=np.float32).reshape(-1,1)
x_np.shape

y_list = cars.mpg.values.tolist()
X=torch.from_numpy(x_np)
Y=torch.tensor(y_list)


# ^ train the model

# %%train the model
w=torch.tensor(1, requires_grad=True, dtype=torch.float32)
b=torch.tensor(1, requires_grad=True, dtype=torch.float32)

num_epochs=1000
learning_rate=0.001

for epoch in range(num_epochs):
    for i in range(len(X)):
        y_pred = w*X[i] + b
        
        loss = (y_pred - Y[i])**2

        loss.backward()
        # extract loss
        loss_value = loss.data[0]        

        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad

            w.grad.zero_()
            b.grad.zero_()
        print(f'Epoch {epoch+1}: w={w.item()}, b={b.item()}, loss={loss_value}')


#%% check results
print(f"Weight: {w.item()}, Bias: {b.item()}")

# %%
y_pred = (torch.tensor(car_list)*w+b).detach().numpy()

# %%
sns.scatterplot(x=car_list, y=y_list)
sns.lineplot(x=car_list, y=y_pred, color='red')


# %% (Statistical) Linear Regression
from sklearn.linear_model import LinearRegression
reg = LinearRegression().fit(x_np, y_list)
print(f"Slope: {reg.coef_}, Bias: {reg.intercept_}")


# %%
