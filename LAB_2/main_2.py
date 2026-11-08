from functions.data_utils import load_csv, split_data
from functions.models import build_poly_models
from functions.metrics_utils import train_models, calculate_metrics, print_metrics
from functions.plot_utils import draw_plot


TEST_SIZE = 0.3
RANDOM_STATE = 42
METRICS = ('MSE', 'R2', 'MAPE')
DEGREES = (2, 3, 4, 5)


def main():
    X, y = load_csv('csv/lab2_2_DS.csv', feature_cols=['Temperature (°C)'], target_col='Ice Cream Sales (units)')
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    fitted_models = train_models(build_poly_models(degrees=DEGREES), X_train, y_train)
    
    print_metrics(calculate_metrics(fitted_models, X_test, y_test, metric_names=METRICS), "Полиномиальная регрессия")

    draw_plot(
        X=X, X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        models=fitted_models, feature_names=['Temperature (°C)']
    )


if __name__ == '__main__':
    main()