import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error


METRICS = {
    'MAE': mean_absolute_error,
    'MSE': mean_squared_error,
    'R2': r2_score,
    'MAPE': mean_absolute_percentage_error,
}


def train_models(models, X_train, y_train):
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model

    return fitted_models


def calculate_metrics(fitted_models, X_test, y_test, metric_names=('MAE', 'R2', 'MAPE')):
    results = []
    for name, model in fitted_models.items():
        y_pred = model.predict(X_test)
        row = {'Model': name}
        for m in metric_names:
            row[m] = METRICS[m](y_test, y_pred)
        results.append(row)

    return pd.DataFrame(results).round(4)


def print_metrics(metrics_table, title="Метрики на тестовой выборке"):
    print(f"\n{title}")
    print(metrics_table.to_string(index=False))