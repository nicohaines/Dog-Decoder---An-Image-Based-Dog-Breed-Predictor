const upload = document.getElementById("upload-image");
const image = document.getElementById("uploaded-image");
const breed = document.getElementById("top-breed");
const confidence = document.getElementById("top-confidence");
const matches = document.getElementById("other-matches");
const overlay = document.getElementById("loading-overlay");
const uploadError = document.getElementById("upload-error");

const showUploadError = (message) => {
  uploadError.textContent = message;
  uploadError.hidden = false;
};

upload.onchange = async () => {
  const file = upload.files[0];
  if (!file) return;

  if (!/\.(jpe?g|png)$/i.test(file.name)) {
    showUploadError("Please upload a JPG, JPEG, or PNG image.");
    upload.value = "";
    return;
  }

  uploadError.hidden = true;
  upload.disabled = true;

  try {
    overlay.style.opacity = "1";

    const [prediction] = await Promise.allSettled([
      fetch("/predict", { method: "POST", body: file }).then(
        async (response) => {
          const result = await response.json();
          if (!response.ok) {
            throw new Error(result.error || "Could not process the image.");
          }
          return result;
        }
      ),
      new Promise((resolve) => setTimeout(resolve, 1000)),
    ]);

    if (prediction.status === "rejected") throw prediction.reason;
    const result = prediction.value;

    if (
      typeof result.predicted_breed !== "string" ||
      typeof result.prediction_score !== "number" ||
      !Array.isArray(result.predictions)
    ) {
      throw new Error("Invalid prediction.");
    }

    image.src = URL.createObjectURL(file);
    breed.textContent = result.predicted_breed;
    confidence.textContent = `${Number(result.prediction_score).toFixed(1)}%`;
    matches.replaceChildren();

    result.predictions.slice(1).forEach((prediction) => {
      const item = document.createElement("li");
      const score = document.createElement("span");
      item.className = "other-match";
      item.textContent = prediction.breed;
      score.className = "match-score";
      score.textContent = `${Number(prediction.score).toFixed(1)}%`;
      item.appendChild(score);
      matches.appendChild(item);
    });
  } catch (error) {
    console.error("Could not process the image:", error);
    showUploadError(error.message || "Could not process the image.");
  } finally {
    overlay.style.opacity = "0";
    upload.disabled = false;
    upload.value = "";
  }
};