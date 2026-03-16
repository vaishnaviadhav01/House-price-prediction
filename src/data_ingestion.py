
import pandas as pd


class DataIngestion:

    def __init__(self):
        self.train_path = "data/raw/train.csv"
        self.test_path = "data/raw/test.csv"

    def load_data(self):

        train_df = pd.read_csv(self.train_path)
        test_df = pd.read_csv(self.test_path)

        df = pd.concat([train_df, test_df])

        len_train = train_df.shape[0]

        return df, len_train