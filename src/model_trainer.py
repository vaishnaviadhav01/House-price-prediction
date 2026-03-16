import joblib
from sklearn.ensemble import RandomForestRegressor


class ModelTrainer:

    def __init__(self):
        self.model_path = "artifacts/model.pkl"

    def train(self, X, y):

        model = RandomForestRegressor()

        model.fit(X, y)

        joblib.dump(model, self.model_path)

        return model