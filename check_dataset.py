
import pandas as pd
import os

# Dataset file location
file_path = "dataset/train_data.txt"

# Check whether the dataset exists
if os.path.exists(file_path):

    print("Dataset found successfully!")

    # Load the movie dataset
    data = pd.read_csv(
        file_path,
        sep=r"\s*:::\s*",
        engine="python",
        header=None,
        names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
        on_bad_lines="warn"
    )

    # Display first 5 records
    print("\nFirst 5 movie records:")
    print(data.head())

    # Display dataset size
    print("\nDataset size:")
    print(data.shape)

    # Display movie genres
    print("\nMovie genre counts:")
    print(data["GENRE"].value_counts())

else:
    print("Dataset not found! Please check the file location.")
