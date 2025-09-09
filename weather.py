import os #only importing this for model saving
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense

#loads the dataset and preprocesses it.
filePath = 'seattle-weather.csv'
weatherData = pd.read_csv(filePath)
weatherData['date'] = pd.to_datetime(weatherData['date'])
weatherData.set_index('date', inplace=True)
weatherData['temp_avg'] = (weatherData['temp_max'] + weatherData['temp_min']) / 2
weatherFeatures = ['precipitation', 'wind', 'temp_avg'] #normlise the features given
scaled = MinMaxScaler()
scaledData = scaled.fit_transform(weatherData[weatherFeatures])
weatherDataScaled = pd.DataFrame(scaledData, columns=weatherFeatures, index=weatherData.index)

#allows input for the lstm with sequencess
def createSequences(data, sequenceLength, features):
    xs, ys = [], []
    for i in range(len(data) - sequenceLength):
        x = data[features].iloc[i:(i + sequenceLength)].values
        y = data[features].iloc[i + sequenceLength].values
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)
sequenceLength = 10
X, y = createSequences(weatherDataScaled, sequenceLength, weatherFeatures)

modelPath = 'weather_prediction_model.keras'
if os.path.exists(modelPath):
    os.remove(modelPath)                                    #this is just making sure there is a new model created in our system.
model = Sequential([
    LSTM(64, activation='relu', input_shape=(sequenceLength, len(weatherFeatures)), return_sequences=True),
    LSTM(32, activation='relu'),
    Dense(32, activation='relu'),
    Dense(3)                         #this is for the outputs
])
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X, y, epochs=30, batch_size=32, validation_split=0.2)
model.save(modelPath)
predictions = model.predict(X)
predictedValues = scaled.inverse_transform(predictions)

for i, col in enumerate(weatherFeatures):
    weatherData['predicted' + col] = np.nan
    weatherData.loc[weatherData.index[sequenceLength:], 'predicted' + col] = predictedValues[:, i]

#shows the scaled data being reverted back to normal data to show the comparison.
realValues = scaled.inverse_transform(scaledData)
for i, col in enumerate(weatherFeatures):
    weatherData['actual' + col] = realValues[:, i]

#resampling t]he data by month to calculate the mean. 
numberColumns = ['actual' + feature for feature in weatherFeatures] + ['predicted' + feature for feature in weatherFeatures]
monthData = weatherData[numberColumns].resample('MS').mean() 

#this just plots the data all onto a graph.
plt.figure(figsize=(18, 9))
for i, feature in enumerate(weatherFeatures):
    plt.subplot(len(weatherFeatures), 1, i + 1)
    plt.plot(monthData['actual' + feature], label='Monthly Actual ' + feature)
    plt.plot(monthData['predicted' + feature], label='Monthly Predicted ' + feature, alpha=0.7)
    plt.title('Monthly Actual vs. Predicted ' + feature.capitalize())
    plt.legend()
plt.tight_layout()
plt.show()




#todo change the graph plotss so they neatly display across the page rather then overlapped
#todo make sure that the graph is being displayed correctly all datA Is represented and that the actual data shown is the same to the dataset.