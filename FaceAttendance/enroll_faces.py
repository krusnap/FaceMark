# enroll_faces.py (Updated for InsightFace)

import cv2
import insightface
import numpy as np
import os
import csv

def main():
    # --- Configuration ---
    EMPLOYEE_DATA_DIR = r"E:\Projects\EPC attendance\Employee Data\employee_data"
    DATA_DIR = r"E:\Projects\EPC attendance\Employee Data\data"
    EMPLOYEE_FACES_CSV = os.path.join(DATA_DIR, "employee_faces.csv")

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(EMPLOYEE_DATA_DIR, exist_ok=True)

    # --- Initialize InsightFace Model ---
    # This will download the model automatically on the first run
    print("Initializing InsightFace model... This may take a moment.")
    app = insightface.app.FaceAnalysis(providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("Model initialized successfully.")

    print("\nStarting face enrollment process...")
    print(f"Reading images from: {EMPLOYEE_DATA_DIR}")

    # --- IMPORTANT: Delete the old CSV to start fresh ---
    if os.path.exists(EMPLOYEE_FACES_CSV):
        os.remove(EMPLOYEE_FACES_CSV)
        print(f"Removed old '{os.path.basename(EMPLOYEE_FACES_CSV)}' to re-enroll all faces.")

    with open(EMPLOYEE_FACES_CSV, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['employee_id', 'name', 'face_encoding', 'workstation'])

        for filename in os.listdir(EMPLOYEE_DATA_DIR):
            if filename.lower().endswith((".jpg", ".png", ".jpeg")):
                file_path = os.path.join(EMPLOYEE_DATA_DIR, filename)
                try:
                    # Filename parsing logic remains the same
                    base_filename = os.path.splitext(filename)[0]
                    parts = base_filename.split('_')

                    if len(parts) >= 3:
                        employee_id = parts[0].strip()
                        employee_name = parts[1].replace('_', ' ').title().strip()
                        employee_workstation = '_'.join(parts[2:]).strip()
                    else:
                        employee_id = parts[0].strip() if parts else base_filename
                        employee_name = parts[1].strip() if len(parts) > 1 else "Unknown Name"
                        employee_workstation = "N/A"

                    print(f"Processing {filename} for {employee_name}...")

                    # Use OpenCV to read the image, as InsightFace expects a numpy array
                    image = cv2.imread(file_path)
                    if image is None:
                        print(f"   Error: Could not read image {filename}. Skipping.")
                        continue
                    
                    # Get face data using InsightFace
                    faces = app.get(image)

                    if not faces:
                        print(f"   Error: No face found in {filename}. Skipping.")
                        continue
                    
                    if len(faces) > 1:
                        print(f"   Warning: Multiple faces found in {filename}. Using the largest one.")
                        # Sort faces by bounding box area (width*height) and pick the largest
                        faces = sorted(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]), reverse=True)


                    # Get the 512-dimensional embedding
                    face_encoding = faces[0].normed_embedding
                    encoding_str = ",".join(map(str, face_encoding.tolist()))
                    
                    writer.writerow([employee_id, employee_name, encoding_str, employee_workstation])
                    print(f"   ✅ Successfully encoded and saved {employee_name}.")

                except Exception as e:
                    print(f"   Failed to process {filename}: {e}")

    print("\nFace enrollment complete!")

if __name__ == "__main__":
    main()