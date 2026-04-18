from arch import arch_model
import numpy as np

def fit_garch(returns):
    model = arch_model(returns * 100, vol='Garch', p=1, q=1)
    return model.fit(disp='off')

def get_conditional_volatility(model):
    return model.conditional_volatility

def forecast_volatility(model, steps=30):
    forecast = model.forecast(horizon=steps)
    return np.sqrt(forecast.variance.values[-1])