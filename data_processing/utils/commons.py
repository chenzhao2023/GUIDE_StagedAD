import argparse

def save_list_to_txt(filename, data_list):
    """Saves a list to a text file, each item on a new line."""
    with open(filename, "w") as file:
        for item in data_list:
            file.write(f"{item}\n")

def read_list_from_txt(filename):
    """Reads a text file and returns a list of lines."""
    with open(filename, "r") as file:
        return [line.strip() for line in file.readlines()]
    

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', 't', '1', 'yes', 'y'):
        return True
    elif v.lower() in ('false', 'f', '0', 'no', 'n'):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")
