# Cleaning Logic

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import calendar
from pandas.api.types import CategoricalDtype


class DataTransformation:

    def __init__(self):
        self.scaler_path = "artifacts/scaler.pkl"
        self.columns_path = "artifacts/columns.pkl"

    def transform_data(self, df, len_train):

        # -----------------------------
        # Handling Missing Values
        # -----------------------------

        df.fillna({"Alley": "NA"}, inplace=True)

        df.fillna({"LotFrontage": df["LotFrontage"].median()}, inplace=True)

        df["Utilities"] = df["Utilities"].fillna(df["Utilities"].mode()[0])

        df["Exterior1st"] = df["Exterior1st"].fillna(df["Exterior1st"].mode()[0])
        df["Exterior2nd"] = df["Exterior2nd"].fillna(df["Exterior2nd"].mode()[0])

        df["MasVnrType"] = df["MasVnrType"].fillna(df["MasVnrType"].mode()[0])
        df["MasVnrArea"] = df["MasVnrArea"].fillna(0)

        base_cat = [
            "BsmtQual","BsmtCond","BsmtExposure",
            "BsmtFinType1","BsmtFinType2"
        ]

        for feat in base_cat:
            df[feat] = df[feat].fillna("NA")

        base_num = [
            "BsmtFinSF1","BsmtFinSF2","BsmtUnfSF",
            "TotalBsmtSF","BsmtFullBath","BsmtHalfBath"
        ]

        for feat in base_num:
            df[feat] = df[feat].fillna(0)

        df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])
        df["KitchenQual"] = df["KitchenQual"].fillna(df["KitchenQual"].mode()[0])
        df["Functional"] = df["Functional"].fillna(df["Functional"].mode()[0])
        df["SaleType"] = df["SaleType"].fillna(df["SaleType"].mode()[0])

        other_cat = ['FireplaceQu','PoolQC','Fence','MiscFeature']

        for feat in other_cat:
            df[feat] = df[feat].fillna("NA")

        garage_num = ['GarageYrBlt','GarageCars','GarageArea']

        for feat in garage_num:
            df[feat] = df[feat].fillna(0)

        garage_cat = [
            'GarageFinish','GarageType',
            'GarageQual','GarageCond'
        ]

        for feat in garage_cat:
            df[feat] = df[feat].fillna("NA")

        # -----------------------------
        # Convert Numeric → Categorical
        # -----------------------------

        for_num_conv = [
            "MSSubClass",
            "YearBuilt",
            "YearRemodAdd",
            "GarageYrBlt",
            "MoSold",
            "YrSold"
        ]

        df["MoSold"] = df["MoSold"].apply(lambda x: calendar.month_abbr[x])

        for feat in for_num_conv:
            df[feat] = df[feat].astype(str)

        # -----------------------------
        # Ordinal Encoding
        # -----------------------------

        df["ExterQual"] = df["ExterQual"].astype(
            CategoricalDtype(
                categories=["Po","Fa","TA","Gd","Ex"],
                ordered=True
            )
        ).cat.codes

        df["BsmtExposure"] = df["BsmtExposure"].astype(
            CategoricalDtype(
                categories=["NA","No","Mn","Av","Gd"],
                ordered=True
            )
        ).cat.codes

        self.cat_to_num(df,"HeatingQC",["Po","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"ExterCond",["Po","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"BsmtCond",["Po","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"BsmtQual",["NA","Po","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"BsmtFinType1",["NA","Unf","LwQ","Rec","BLQ","ALQ","GLQ"])
        self.cat_to_num(df,"BsmtFinType2",["NA","Unf","LwQ","Rec","BLQ","ALQ","GLQ"])
        self.cat_to_num(df,"KitchenQual",["Po","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"FireplaceQu",["NA","Po","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"GarageQual",["NA","Po","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"GarageCond",["NA","Po","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"PoolQC",["NA","Fa","TA","Gd","Ex"])
        self.cat_to_num(df,"Functional",["Sal","Sev","Maj2","Maj1","Mod","Min2","Min1","Typ"])
        self.cat_to_num(df,"GarageFinish",["NA","Unf","RFn","Fin"])
        self.cat_to_num(df,"PavedDrive",["N","P","Y"])
        self.cat_to_num(df,"Utilities",["ELO","NoSeWa","NoSewr","AllPub"])

        # -----------------------------
        # One Hot Encoding
        # -----------------------------

        object_features = df.select_dtypes(include=("object")).columns.tolist()

        df = pd.get_dummies(
            df,
            columns=object_features,
            prefix=object_features,
            drop_first=True
        )

        bool_cols = df.select_dtypes(include=("bool")).columns.tolist()

        df[bool_cols] = df[bool_cols].astype("int")

        # -----------------------------
        # Split Train / Test
        # -----------------------------

        train_df = df[:len_train]
        test_df = df[len_train:]

        y_train = train_df["SalePrice"]

        X_train = train_df.drop("SalePrice", axis=1)

        if "SalePrice" in test_df.columns:
            X_test = test_df.drop("SalePrice", axis=1)
        else:
            X_test = test_df

        # -----------------------------
        # Save Feature Columns
        # -----------------------------

        joblib.dump(X_train.columns.tolist(), self.columns_path)

        # -----------------------------
        # Scaling
        # -----------------------------

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        joblib.dump(scaler, self.scaler_path)

        return X_train_scaled, X_test_scaled, y_train

    def cat_to_num(self, df, feature, categories):

        df[feature] = df[feature].astype(
            CategoricalDtype(
                categories=categories,
                ordered=True
            )
        ).cat.codes