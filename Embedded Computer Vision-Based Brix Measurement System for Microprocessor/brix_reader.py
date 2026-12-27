"""Read a refractometer Brix scale from a photo using OpenCV and Gemini."""

import os
import sys

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression

OUTPUT_DIR = "intermediate_images"
DEFAULT_MODEL = "gemini-3.5-flash"

ANALYSIS_PROMPT = """
Analyze the vertical scale in the given image, which ranges from 0 (at the bottom) to 10 (at the top).
Follow these instructions precisely to determine the exact reading where the horizontal red line intersects the scale:

1. Identify the whole number immediately below the red line as the reference number.
2. If the red line passes exactly through the center of a number, that number is the reading.
3. For cases where the line does not pass exactly through the center:
    - If the red line is slightly above the reference number, add 0.5 to the reference number.
    - If the red line is slightly below the next number (but not centered), add 0.7 to the reference number.
4. Ensure you observe the numbers on both sides of the scale:
    - Odd numbers are on the left side.
    - Even numbers (including 0) are on the right side.
5. Double-check the horizontal alignment to ensure the determination is consistent for both the left and right markings.
"""


def save_intermediate_image(image, step_name):
    """Save the result of a processing step and return its path."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_path = os.path.join(OUTPUT_DIR, f"{step_name}.jpg")
    cv2.imwrite(file_path, image)
    print(f"Saved intermediate image for {step_name}: {file_path}")
    return file_path


def crop_and_detect_lines(image_path):
    """Threshold the photo, crop the largest contour and find near-horizontal lines."""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unable to load image: {image_path}")
    save_intermediate_image(img, "original")

    adjusted = cv2.convertScaleAbs(img, alpha=1.2, beta=50)
    save_intermediate_image(adjusted, "brightness_contrast_adjusted")

    gray = cv2.cvtColor(adjusted, cv2.COLOR_BGR2GRAY)
    save_intermediate_image(gray, "grayscale")

    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 17, 4
    )
    save_intermediate_image(thresh, "adaptive_thresholded")

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No contours found in the image.")

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    cropped = thresh[y:y + h, x:x + w]
    save_intermediate_image(cropped, "cropped_contour")

    lines = cv2.HoughLinesP(
        cropped, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=10
    )

    horizontal = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -5 <= angle <= 5:
                horizontal.append((x1, y1, x2, y2))

    return cropped, horizontal


def draw_boundary_line(cropped, lines):
    """Cluster lines by height, fit the most central cluster and draw it in red."""
    if not lines:
        raise ValueError("No horizontal lines detected.")

    heights = np.array([(y1 + y2) // 2 for _, y1, _, y2 in lines]).reshape(-1, 1)
    kmeans = KMeans(n_clusters=min(3, len(heights)), random_state=0, n_init=10)
    kmeans.fit(heights)

    centers = kmeans.cluster_centers_.flatten()
    middle = np.argmin(np.abs(centers - cropped.shape[0] // 2))
    selected = [line for line, label in zip(lines, kmeans.labels_) if label == middle]

    x_coords = np.array([x for x1, _, x2, _ in selected for x in (x1, x2)]).reshape(-1, 1)
    y_coords = np.array([y for _, y1, _, y2 in selected for y in (y1, y2)])
    model = LinearRegression().fit(x_coords, y_coords)

    x_start, x_end = 0, cropped.shape[1]
    y_start, y_end = (int(y) for y in model.predict([[x_start], [x_end]]))

    result = cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR)
    cv2.line(result, (x_start, y_start), (x_end, y_end), (0, 0, 255), 2)
    return save_intermediate_image(result, "final_horizontal_line")


def analyze_image(image_path):
    """Ask Gemini to read the scale value at the red line."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. See .env.example.")

    client = genai.Client(api_key=api_key)
    uploaded = client.files.upload(file=image_path)
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        contents=[uploaded, ANALYSIS_PROMPT],
    )
    return response.text


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python brix_reader.py <image_path>")

    load_dotenv()
    cropped, lines = crop_and_detect_lines(sys.argv[1])
    result_path = draw_boundary_line(cropped, lines)
    print("AI Response:\n", analyze_image(result_path))


if __name__ == "__main__":
    main()
