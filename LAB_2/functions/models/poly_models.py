from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression


def build_poly_models(degrees=(2, 3, 4, 5), include_linear=True):
    models = {}
    if include_linear:
        models['Linear (deg=1)'] = LinearRegression()
    for deg in degrees:
        models[f'Poly deg={deg}'] = make_pipeline(PolynomialFeatures(deg), LinearRegression())
        
    return models