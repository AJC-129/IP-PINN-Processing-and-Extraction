import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd



x = np.linspace(1.1,2.05, 500)


y5 = -2.304* x **4 + 16.122* x**3 - 41.956* x**2 + 47.853* x - 18.965
y4 = -3.0693* x **4 + 20.036* x**3 - 48.729* x**2 + 52.053* x - 19.405
y3 = -2.028* x **4  + 13.799* x**3 - 35.084* x**2 + 39.159* x - 15.052
y2 =  0.4869* x **4 - 2.2482* x**3 + 3.0053* x**2 - 0.6993* x + 0.3829
y1 = -1.1808* x **4 + 7.7807* x**3 - 19.487* x**2 + 21.624* x - 7.8965

dy5_dx = np.gradient(y5, x)
dy4_dx = np.gradient(y4, x)
dy3_dx = np.gradient(y3, x)
dy2_dx = np.gradient(y2, x)
dy1_dx = np.gradient(y1, x)


#plt.plot(x, y5)
plt.plot(x, dy5_dx, label = 'G05')
plt.plot(x, dy4_dx, label = 'G04')
plt.plot(x, dy3_dx, label = 'G03')
plt.plot(x, dy2_dx, label = 'G02')
plt.plot(x, dy1_dx, label = 'G01')
plt.legend()
plt.grid(True)
plt.show()