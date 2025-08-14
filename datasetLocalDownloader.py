import datasets

dataset = datasets.load_dataset("DTU54DL/common-native")
dataset.save_to_disk(".\\Dataset")