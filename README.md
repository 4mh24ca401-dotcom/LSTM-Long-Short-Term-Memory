# 📈 Stock Price Prediction Using LSTM

## 📌 Project Overview

This project uses a **Long Short-Term Memory (LSTM)** neural network to predict **TATAGLOBAL stock prices** using historical stock-market data.

LSTM is a special type of **Recurrent Neural Network (RNN)** designed to work effectively with sequential and time-series data.

The model learns patterns from previous stock prices and predicts future stock prices.

---

## 🎯 Project Objective

The main objectives are:

* Load historical TATAGLOBAL stock data
* Preprocess the stock-price data
* Normalize data using MinMaxScaler
* Create sequences using the previous 60 stock prices
* Build a multi-layer LSTM model
* Train the model
* Predict stock prices on test data
* Compare real and predicted stock prices
* Evaluate the model using MSE, RMSE and MAE
* Study the effect of different hyperparameters

---

## 🧠 What is LSTM?

**LSTM stands for Long Short-Term Memory.**

LSTM is a type of Recurrent Neural Network designed to remember important information over long sequences.

It is commonly used for:

* Stock price prediction
* Time-series forecasting
* Weather forecasting
* Speech recognition
* Natural Language Processing
* Sequential data analysis

---

## 📂 Dataset

The project uses two datasets:

```text
NSE-TATAGLOBAL.csv
tatatest.csv
```

### Training Dataset

`NSE-TATAGLOBAL.csv` is used for training the LSTM model.

### Testing Dataset

`tatatest.csv` is used to evaluate the trained model and compare predicted stock prices with actual stock prices.

The project mainly uses the **Open stock price** column.

---

## 🔄 Project Workflow

```text
Historical Stock Dataset
          ↓
     Load Dataset
          ↓
 Select Open Stock Price
          ↓
   Data Normalization
     MinMaxScaler
          ↓
Create 60-Day Sequences
          ↓
     Reshape Data
          ↓
   Build LSTM Model
          ↓
      Add Dropout
          ↓
      Dense Layer
          ↓
    Compile Model
          ↓
      Train Model
          ↓
    Load Test Data
          ↓
Predict Stock Prices
          ↓
Inverse Transformation
          ↓
Real vs Predicted Graph
          ↓
Model Evaluation
MSE / RMSE / MAE
```

---

## 🛠️ Technologies Used

* Python
* Google Colab / Jupyter Notebook
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* TensorFlow / Keras
* LSTM

---

## 📦 Required Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout
```

---

# 🚀 Project Implementation

## Task 1 – Data Preprocessing

First, the training dataset is loaded.

```python
dataset_train = pd.read_csv('NSE-TATAGLOBAL.csv')

training_set = dataset_train.iloc[:, 1:2].values
```

The stock prices are normalized between **0 and 1**.

```python
sc = MinMaxScaler(feature_range=(0, 1))

training_set_scaled = sc.fit_transform(training_set)
```

---

## Creating 60-Day Sequences

The model uses the previous **60 stock prices** to predict the next stock price.

```python
x_train = []
y_train = []

for i in range(60, 1258):
    x_train.append(training_set_scaled[i-60:i, 0])
    y_train.append(training_set_scaled[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)
```

The data is reshaped into the 3D format required by LSTM:

```text
Samples × Time Steps × Features
```

```python
x_train = np.reshape(
    x_train,
    (x_train.shape[0], x_train.shape[1], 1)
)
```

---

# 🏗️ Task 2 – Build the LSTM Model

The model contains **four LSTM layers**.

```python
regressor = Sequential()

regressor.add(
    LSTM(
        units=100,
        return_sequences=True,
        input_shape=(x_train.shape[1], 1)
    )
)
regressor.add(Dropout(0.2))

regressor.add(
    LSTM(
        units=100,
        return_sequences=True
    )
)
regressor.add(Dropout(0.2))

regressor.add(
    LSTM(
        units=100,
        return_sequences=True
    )
)
regressor.add(Dropout(0.2))

regressor.add(LSTM(units=100))
regressor.add(Dropout(0.2))
```

---

# ⚙️ Task 3 – Compile and Train Model

A Dense output layer is added:

```python
regressor.add(Dense(units=1))
```

The model uses:

```text
Optimizer : Adam
Loss      : Mean Squared Error
Epochs    : 100
Batch Size: 32
```

```python
regressor.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

history = regressor.fit(
    x_train,
    y_train,
    epochs=100,
    batch_size=32
)
```

---

# 🔮 Task 4 – Stock Price Prediction

The test dataset is loaded:

```python
dataset_test = pd.read_csv('tatatest.csv')

real_stock_price = dataset_test.iloc[:, 1:2].values
```

Training and testing data are combined to create the required 60-day sequence.

The trained LSTM model then predicts the test stock prices.

```python
predicted_stock_price = regressor.predict(x_test)

predicted_stock_price = sc.inverse_transform(
    predicted_stock_price
)
```

---

# 📊 Task 5 – Real vs Predicted Stock Price

The real and predicted stock prices are displayed on a graph.

```python
plt.plot(
    real_stock_price,
    color='red',
    label='Real TATAGLOBAL Stock Price'
)

plt.plot(
    predicted_stock_price,
    color='blue',
    label='Predicted TATAGLOBAL Stock Price'
)

plt.title('TATAGLOBAL Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('TATAGLOBAL Stock Price')
plt.legend()
plt.show()
```

This graph helps visually compare the actual stock-price movement with the predictions generated by the LSTM model.

---

# 📉 Training Loss

Training loss is plotted against epochs.

```python
plt.plot(history.history['loss'])

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)

plt.show()
```

A decreasing training-loss curve indicates that the model is learning patterns from the training data.

---

# 📏 Model Evaluation

The project evaluates prediction performance using three metrics.

### 1. Mean Squared Error – MSE

```text
MSE = Average of (Actual - Predicted)²
```

Smaller MSE indicates better predictions.

### 2. Root Mean Squared Error – RMSE

```text
RMSE = √MSE
```

RMSE expresses prediction error in approximately the same unit as the stock price.

### 3. Mean Absolute Error – MAE

```text
MAE = Average |Actual - Predicted|
```

MAE represents the average absolute prediction error.

Python implementation:

```python
mse = mean_squared_error(
    real_stock_price,
    predicted_stock_price
)

rmse = np.sqrt(mse)

mae = mean_absolute_error(
    real_stock_price,
    predicted_stock_price
)

print("Model Evaluation Metrics")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
```

---

# 🔧 Task 6 – Hyperparameter Experiment

Another LSTM model is tested with different hyperparameters.

```text
LSTM Units  : 100
Dropout     : 0.3
Epochs      : 50
Batch Size  : 16
Optimizer   : Adam
Loss        : Mean Squared Error
```

Changing these parameters helps study how model configuration affects prediction performance.

---

# 📝 Task 7 – Model Analysis

## Why are multiple LSTM layers used?

Multiple LSTM layers allow the neural network to learn more complex patterns from time-series data.

Lower layers can identify simpler patterns, while deeper layers can learn more complex and long-term relationships.

---

## Purpose of Dropout

Dropout helps prevent **overfitting**.

During training, some neurons are randomly disabled. This prevents the model from depending too heavily on particular neurons and improves its ability to generalize to unseen data.

---

## Why use `return_sequences=True`?

When multiple LSTM layers are stacked, an LSTM layer must provide a complete sequence to the next LSTM layer.

Therefore:

```python
return_sequences=True
```

is used for the earlier LSTM layers.

The final LSTM layer does not require it because its output is passed to the Dense layer.

---

## Effect of Hyperparameters

Important hyperparameters include:

* Number of LSTM units
* Number of LSTM layers
* Dropout rate
* Number of epochs
* Batch size
* Optimizer

Changing these values can affect:

* Prediction accuracy
* Training time
* Overfitting
* Model performance

---

# ✅ Strengths

* Suitable for time-series data
* Learns long-term dependencies
* Handles sequential information
* Dropout helps reduce overfitting
* Can learn complex stock-price patterns

---

# ⚠️ Limitations

* Training can be computationally expensive
* Requires sufficient historical data
* Sensitive to hyperparameter selection
* Stock markets are highly unpredictable
* Historical prices alone cannot capture every market-moving event

---

# 📁 Project Structure

```text
LSTM-Stock-Price-Prediction/
│
├── notebook.ipynb
├── NSE-TATAGLOBAL.csv
├── tatatest.csv
└── README.md
```

---

# ▶️ How to Run

### Step 1

Open `notebook.ipynb` using **Google Colab** or Jupyter Notebook.

### Step 2

Upload:

```text
NSE-TATAGLOBAL.csv
tatatest.csv
```

### Step 3

Run all notebook cells from top to bottom.

### Step 4

Train the LSTM model.

### Step 5

Generate predictions using the test dataset.

### Step 6

View:

* Training loss
* Real stock prices
* Predicted stock prices
* MSE
* RMSE
* MAE

---

# 🎯 Conclusion

This project demonstrates how an **LSTM neural network** can be applied to stock-price time-series prediction.

Historical TATAGLOBAL stock prices are normalized and transformed into 60-day sequences. A four-layer LSTM network learns patterns from these sequences and predicts stock prices for the test dataset.

The predicted values are compared with actual stock prices using graphs and evaluation metrics such as **MSE, RMSE, and MAE**.

This project provides a practical introduction to **LSTM networks, time-series preprocessing, sequential prediction, dropout regularization, hyperparameter experimentation, and model evaluation**.
