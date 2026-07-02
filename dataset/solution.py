import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
import warnings

warnings.filterwarnings('ignore')

# 1. Load the Datasets
# Ensure train.csv and test.csv are in the same directory as your script
print("Loading datasets...")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Save the test index for the final submission file
test_indices = test_df['Index']

# 2. Feature Engineering & Preprocessing Function
def preprocess_features(df):
    """
    Extracts time features and cleans up the dataframe.
    """
    df = df.copy()
    
    # Process the timestamp column (assuming format like HH:MM or valid datetime string)
    try:
        # Try parsing as proper datetime objects
        parsed_time = pd.to_datetime(df['timestamp'])
        df['hour'] = parsed_time.dt.hour
        df['minute'] = parsed_time.dt.minute
    except:
        # Fallback if the data is string format like "14:30"
        df['hour'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[0]) if pd.notnull(x) and ':' in str(x) else 0)
        df['minute'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[1]) if pd.notnull(x) and ':' in str(x) else 0)
    
    # Drop columns that are no longer needed for the model
    # Index is dropped because it's just a row identifier
    columns_to_drop = ['Index', 'timestamp']
    df.drop(columns=columns_to_drop, axis=1, inplace=True, errors='ignore')
    
    return df

print("Applying feature engineering...")
# Apply feature extraction
X = preprocess_features(train_df.drop('demand', axis=1))
y = train_df['demand']
X_test_final = preprocess_features(test_df)

# Identify numerical and categorical columns for the Pipeline
numerical_cols = ['day', 'NumberofLanes', 'Temperature', 'hour', 'minute']
categorical_cols = ['geohash', 'RoadType', 'LargeVehicles', 'Landmarks', 'Weather']

# 3. Create the Preprocessing Pipeline
# We use OrdinalEncoder for categoricals because tree-based models handle them well, 
# and it prevents dimensionality explosion if 'geohash' has many unique values.
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_cols)
    ]
)

# 4. Define the Model Pipeline
# HistGradientBoostingRegressor is excellent for tabular data, very fast, 
# and natively handles missing values if there are any in the dataset.
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', HistGradientBoostingRegressor(
        max_iter=500, 
        learning_rate=0.05, 
        max_depth=10, 
        random_state=42
    ))
])

# 5. Local Validation (Train/Test Split)
print("Splitting data for local validation...")
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training the model...")
model_pipeline.fit(X_train, y_train)

# Predict on validation set
y_val_pred = model_pipeline.predict(X_val)

# Calculate Evaluation Metric based on the hackathon's formula
# score = max(0, 100 * metrics.r2_score(actual, predicted))
r2 = r2_score(y_val, y_val_pred)
competition_score = max(0, 100 * r2)

print(f"Local Validation R2 Score: {r2:.4f}")
print(f"Expected Competition Score: {competition_score:.2f} / 100")

# 6. Train on Full Dataset and Predict on Test Data
print("Retraining on the full training dataset for maximum accuracy...")
model_pipeline.fit(X, y)

print("Generating predictions for the test dataset...")
test_predictions = model_pipeline.predict(X_test_final)

# 7. Create Submission File
submission_df = pd.DataFrame({
    'Index': test_indices,
    'demand': test_predictions
})

# The instructions state the file should be exactly 41778 x 2
expected_rows = 41778
if len(submission_df) == expected_rows:
    submission_df.to_csv('submission.csv', index=False)
    print(f"\nSuccess! 'submission.csv' generated with shape: {submission_df.shape}")
else:
    print(f"\nWarning: Submission shape {submission_df.shape} does not match expected ({expected_rows}, 2)")
    submission_df.to_csv('submission.csv', index=False)