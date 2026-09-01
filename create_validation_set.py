import pandas as pd
from sklearn.model_selection import train_test_split

labels_df = pd.read_csv('data/raw/aptos/train.csv')
# Use 10% as validation, stratify by diagnosis
train_df, val_df = train_test_split(labels_df, test_size=0.1, random_state=42, stratify=labels_df['diagnosis'])
val_df.to_csv('data/processed/aptos/validation.csv', index=False)
print(f"Validation set size: {len(val_df)}")