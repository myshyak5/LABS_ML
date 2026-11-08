import numpy as np
import matplotlib.pyplot as plt


def draw_plot(X, X_train, y_train, X_test, y_test, models, feature_names, scaler=None, colors=('red', 'green', 'blue', 'orange', 'purple')):
    n_feat = X.shape[1]

    fig, axes = plt.subplots(1, n_feat, figsize=(7 * n_feat, 5))
    if n_feat == 1:
        axes = [axes]

    for feat_idx, ax in enumerate(axes):
        ax.scatter(X_train[:, feat_idx], y_train, color='gray', label='Train')
        ax.scatter(X_test[:, feat_idx], y_test, color='black', label='Test')

        xline = np.linspace(X[:, feat_idx].min(), X[:, feat_idx].max(), 200)
        Xline = np.tile(X_train.mean(axis=0), (len(xline), 1))
        Xline[:, feat_idx] = xline

        Xline_in = scaler.transform(Xline) if scaler is not None else Xline
        for (name, model), c in zip(models.items(), colors):
            ax.plot(xline, model.predict(Xline_in), color=c, label=name)

        ax.set_xlabel(feature_names[feat_idx])
        ax.set_ylabel('target')
        ax.set_title(f'target ~ {feature_names[feat_idx]}')
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()