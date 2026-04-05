import cv2
import os

# --- Paths ---
input_folder = "D:/training_program/images"
output_folder = "D:/training_program/images_resized"
os.makedirs(output_folder, exist_ok=True)

# --- Resize settings ---
new_size = (128, 128)  # width, height

# --- Loop through all images ---
files = os.listdir(input_folder)
print(f"Found {len(files)} files in input folder.")

processed_count = 0

for filename in files:
    if filename.lower().endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(input_folder, filename)
        print(f"Processing: {filename}")

        img = cv2.imread(img_path)
        if img is None:
            print(f"❌ Skipping {filename}, cannot read the image.")
            continue

        # Resize image
        resized = cv2.resize(img, new_size)
        save_path = os.path.join(output_folder, filename)

        # Save resized image
        success = cv2.imwrite(save_path, resized)
        if success:
            print(f"✅ Saved resized image to {save_path}")
            processed_count += 1
        else:
            print(f"❌ Failed to save {filename}")

print(f"\nFinished! Total images processed: {processed_count}/{len(files)}")
