# Brix Scale Reader (OpenCV + Gemini)

Reads the value on a refractometer Brix scale (0 to 10) from a photo.

## How it works

1. Adjusts brightness and contrast, then applies adaptive thresholding
2. Crops the largest contour
3. Detects near-horizontal lines with the Hough transform
4. Clusters the lines with K-Means and fits the central cluster with linear regression
5. Draws the fitted line and asks a Gemini model to read the scale at that point

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own Gemini API key.

## Usage

```bash
python brix_reader.py path/to/image.jpg
```

Intermediate images are saved in `intermediate_images/`.

## Limitations

The final reading comes from a language model, so it should be checked against the instrument.
