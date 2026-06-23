import openml
import os

# Read dataset IDs from the file
with open('openmlcc18_tasks.txt', 'r') as file:
    dataset_ids = file.read().strip().split()

# Initialize a list to store binary classification dataset IDs
binary_classification_ids = []

# Function to check if a dataset is a binary classification dataset
def is_binary_classification(dataset_id):
    try:
        dataset = openml.datasets.get_dataset(dataset_id)
        data, _, _, _ = dataset.get_data()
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
        binary_classification_ids.append(str(dataset_id))

# Write the binary classification dataset IDs to a text file
with open('openml_datasets_tpberta.txt', 'w') as file:
    file.write(' '.join(binary_classification_ids))

print("Done!")

