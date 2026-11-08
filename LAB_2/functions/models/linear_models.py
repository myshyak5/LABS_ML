from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet


def build_linear_models(alpha_ridge=1.0, alpha_lasso=0.1, alpha_enet=0.1, l1_ratio=0.5):
    return {
        'LinearRegression': LinearRegression(),
        f'Ridge(alpha={alpha_ridge})': Ridge(alpha=alpha_ridge),
        f'Lasso(alpha={alpha_lasso})': Lasso(alpha=alpha_lasso),
        f'ElasticNet(alpha={alpha_enet}, l1_ratio={l1_ratio})': ElasticNet(alpha=alpha_enet, l1_ratio=l1_ratio),
    }