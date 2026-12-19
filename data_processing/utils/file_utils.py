import os
import shutil

def copy_dir(src_dir, dst_dir):
    """
    Copy all files and subdirectories from src_dir to dst_dir.
    If dst_dir does not exist, it will be created.
    Existing files will be overwritten.
    """
    os.makedirs(dst_dir, exist_ok=True)

    for item in os.listdir(src_dir):
        s = os.path.join(src_dir, item)
        d = os.path.join(dst_dir, item)
        if os.path.isdir(s):
            # copy subdirectory recursively
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            # copy individual file
            shutil.copy2(s, d)
