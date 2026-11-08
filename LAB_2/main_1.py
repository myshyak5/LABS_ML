from functions.data_utils import load_csv, split_data, scale_data
from functions.models import build_linear_models
from functions.metrics_utils import train_models, calculate_metrics, print_metrics
from functions.plot_utils import draw_plot


TEST_SIZE = 0.3
RANDOM_STATE = 42
METRICS = ('MAE', 'R2', 'MAPE')


def main():
    X, y = load_csv('csv/lab2_1_DS.csv', feature_cols=['age', 'experience'], target_col='income')
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    X_train_s, X_test_s, scaler = scale_data(X_train, X_test)

    fitted_models = train_models(build_linear_models(), X_train_s, y_train)
    
    print_metrics(calculate_metrics(fitted_models, X_test_s, y_test, metric_names=METRICS), "Линейная регрессия")

    draw_plot(
        X=X, X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        models=fitted_models, feature_names=['age', 'experience'], scaler=scaler
    )


if __name__ == '__main__':
    main()