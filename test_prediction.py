import json
from pathlib import Path
from src.prediction.breed_predictor import predict_breed

# Ask the user for an image path
image_path = Path(
    input("Enter image path: ").strip().strip('"').strip("'")
).expanduser()

# Verify the image exists
if not image_path.is_file():
    print(f"Image not found: {image_path}")
else:
    try:
        # Read the image as bytes
        image_bytes = image_path.read_bytes()

        # Generate breed predictions
        results = predict_breed(image_bytes)

        # Display formatted JSON results
        print("\nDog Decoder Results:")
        print(json.dumps(results, indent=4))

    except ValueError as error:
        print(f"Error: {error}")