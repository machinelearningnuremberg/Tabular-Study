import openml

input_file = 'openmlcc18_tasks.txt'
output_file = 'openmlcc18_tasks_tabpfnv2.txt'

with open(input_file, 'r') as file:
    content = file.read()
dataset_ids = [int(x) for x in content.strip().split()]

compatible_ids = []

for dataset_id in dataset_ids:
    try:
        dataset = openml.datasets.get_dataset(dataset_id, download_data=False)
        qualities = dataset.qualities

        n_instances = qualities['NumberOfInstances']
        n_features = qualities['NumberOfFeatures']

        if n_instances is not None and n_features is not None:
            if n_instances <= 10000 and n_features <= 500:
                compatible_ids.append(dataset_id)
    except Exception as e:
        print(f"Skipping dataset {dataset_id} due to error: {e}")

with open(output_file, 'w') as f:
    f.write(' '.join(map(str, compatible_ids)))

print(f"Done. Found {len(compatible_ids)} compatible datasets.")
