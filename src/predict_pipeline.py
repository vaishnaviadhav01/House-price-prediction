import joblib
import pandas as pd


class PredictPipeline:

    def __init__(self):

        self.model = joblib.load("artifacts/model.pkl")
        self.scaler = joblib.load("artifacts/scaler.pkl")
        self.columns = joblib.load("artifacts/columns.pkl")

    def predict(self, features):

        # Convert dictionary input to dataframe
        df = pd.DataFrame([features])

        # Ensure all training columns exist
        df = df.reindex(columns=self.columns, fill_value=0)

        # Scale data
        scaled_data = self.scaler.transform(df)

        # Predict
        prediction = self.model.predict(scaled_data)

        return prediction[0]