import os
import shutil

# --- Configuration ---
project_root = r"C:\Users\ahhutama\VSCodeProjects\geo2021_dev\cyclegan_historical_maps"
results_dir = os.path.join(project_root, "results", "rotterdam1897_cyclegan_trainA", "rotterdam1897_cyclegan")
# results_dir = os.path.join(project_root, "results", "rotterdam1897_cyclegan")
output_dir = os.path.join(project_root, "fid_eval")

# epochs = [4, 6, 8, 14, 30]
epochs = [6]

# --- Copy fake_B images per epoch ---
for epoch in epochs:
    src_folder = os.path.join(results_dir, f"test_{epoch}", "images")
    dst_folder = os.path.join(output_dir, f"epoch_{epoch}")

    os.makedirs(dst_folder, exist_ok=True)

    copied = 0
    for filename in os.listdir(src_folder):
        if filename.endswith("_fake.png"):
            shutil.copy2(
                os.path.join(src_folder, filename),
                os.path.join(dst_folder, filename)
            )
            copied += 1

    print(f"Epoch {epoch}: {copied} fake_B images copied to {dst_folder}")