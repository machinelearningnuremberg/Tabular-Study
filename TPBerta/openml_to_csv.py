import openml
import pandas as pd
import os

# Define the folder to save the datasets
output_folder = "openml_binclass_datasets"
os.makedirs(output_folder, exist_ok=True)

# Read dataset IDs from the file
with open('openmlcc18_tasks.txt', 'r') as file:
    dataset_ids = file.read().strip().split()

# Function to check if a dataset is a binary classification dataset
def is_binary_classification(dataset_id):
    try:
        dataset = openml.datasets.get_dataset(dataset_id)
        data, _, _, attribute_names = dataset.get_data()
        target_attribute = dataset.default_target_attribute
        if target_attribute and len(data[target_attribute].unique()) == 2:
            return True
    except Exception as e:
        print(f"Error fetching dataset {dataset_id}: {e}")
    return False

# Process each dataset ID
for dataset_id in dataset_ids:
    dataset_id = int(dataset_id)  # Convert to integer
    if is_binary_classification(dataset_id):
        try:
            dataset = openml.datasets.get_dataset(dataset_id)
            data, _, _, _ = dataset.get_data()
            csv_filename = os.path.join(output_folder, f"{dataset_id}.csv")
            data.to_csv(csv_filename, index=False)
            print(f"Dataset {dataset_id} saved to {csv_filename}")
        except Exception as e:
            print(f"Error processing dataset {dataset_id}: {e}")

print("Done!")
