
from src.data_ingestion import DataIngestion
from src.data_transformation import DataTransformation
from src.model_trainer import ModelTrainer


print("Starting training pipeline...")

# Data ingestion
ingestion = DataIngestion()
df, len_train = ingestion.load_data()

print("Data loaded")

# Data transformation
transform = DataTransformation()
X_train, X_test, y_train = transform.transform_data(df, len_train)

print("Data transformed")

# Model training
trainer = ModelTrainer()
trainer.train(X_train, y_train)

print("Model training completed and saved!")