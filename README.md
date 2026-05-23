from obspy import UTCDateTime
from obspy.clients.fdsn import Client
import matplotlib.pyplot as plt

client = Client("IRIS")

t0 = UTCDateTime("2024-01-01T00:00:00")
start = t0 - 60
end   = t0 + 60

st = client.get_waveforms(
    network="IU",
    station="ANMO",
    location="00",
    channel="BHZ",
    starttime=start,
    endtime=end
)

tr = st[0]
data = tr.data.astype(float)
plt.show()
import numpy as np

window = 200  

X = []
y = []

for i in range(len(data) - window):
    X.append(data[i:i+window])
    y.append(data[i+window])

X = np.array(X)
y = np.array(y)
import numpy as np

window = 200  

X = []
y = []

for i in range(len(data) - window):
    X.append(data[i:i+window])
    y.append(data[i+window])

X = np.array(X)
y = np.array(y)
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)
future_steps = 500  # predict 500 samples ahead
pred = []

current = data[-window:].copy()

for _ in range(future_steps):
    next_val = model.predict([current])[0]
    pred.append(next_val)
    current = np.append(current[1:], next_val)
plt.figure(figsize=(12,5))
plt.plot(data[-800:], label="Waveform")
plt.plot(range(800, 800+len(pred)), pred, label="Predicted", color="red")
plt.legend()
plt.show()
