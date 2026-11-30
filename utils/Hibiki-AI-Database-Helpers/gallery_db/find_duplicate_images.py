import os
from PIL import Image
import imagehash
from collections import defaultdict

# --- CONFIGURATION ---
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff')
HASH_FUNC = imagehash.phash  # You can switch to dhash, ahash, or whash
DUPLICATE_THRESHOLD = 5      # Hamming distance threshold (0 = exact match)

def compute_image_hash(path):
    try:
        with Image.open(path) as img:
            return HASH_FUNC(img)
    except Exception as e:
        print(f"Error reading image {path}: {e}")
        return None

def find_duplicates_in_folder(folder_path):
    image_paths = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    print(f"Scanning {len(image_paths)} images...")

    hashes = {}
    duplicates = defaultdict(list)

    for path in image_paths:
        img_hash = compute_image_hash(path)
        if img_hash is None:
            continue

        matched = False
        for existing_path, existing_hash in hashes.items():
            if img_hash - existing_hash <= DUPLICATE_THRESHOLD:
                duplicates[existing_path].append(path)
                matched = True
                break

        if not matched:
            hashes[path] = img_hash

    return duplicates

def print_duplicates(duplicates):
    if not duplicates:
        print("No duplicates found.")
        return

    print("Potential duplicates found:")
    for original, dupes in duplicates.items():
        print(f"\nOriginal: {original}")
        for dupe in dupes:
            print(f"  → Duplicate: {dupe}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Find duplicate images in a folder using perceptual hashing.")
    parser.add_argument("folder", help="Path to the folder containing images")
    args = parser.parse_args()

    duplicates = find_duplicates_in_folder(args.folder)
    print_duplicates(duplicates)