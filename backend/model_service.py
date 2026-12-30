import base64
import io
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import tensorflow as tf
import keras

from backend.config import CLASS_NAMES, IMAGE_SIZE, MODEL_NAME, MODEL_PATH
from backend.schemas import ClassProbability, PredictionResponse


def apply_jet_colormap(val: np.ndarray) -> np.ndarray:
    """Pure NumPy implementation of the JET colormap.
    Maps normalized 2D array [0.0, 1.0] to an RGB uint8 image [0, 255].
    Zero external dependencies required.
    """
    val = np.clip(val, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(val * 4.0 - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(val * 4.0 - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(val * 4.0 - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    return rgb.astype(np.uint8)


class ModelService:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.grad_model = None
        self.classes = CLASS_NAMES
        self.image_size = IMAGE_SIZE

    def load_model(self):
        """Loads the Keras ResNet50 model and prepares the Grad-CAM sub-model."""
        if self.model is None:
            print(f"Loading {MODEL_NAME} model from: {self.model_path}")
            self.model = keras.models.load_model(self.model_path)
            
            # Setup Grad-CAM model by locating the final convolutional/activation layer before pooling
            try:
                gap_layer_idx = None
                for i, layer in enumerate(self.model.layers):
                    if "global_average_pooling" in layer.name.lower():
                        gap_layer_idx = i
                        break
                
                if gap_layer_idx is not None and gap_layer_idx > 0:
                    last_conv_layer = self.model.layers[gap_layer_idx - 1]
                else:
                    # Fallback to searching backwards for 4D output
                    last_conv_layer = None
                    for layer in reversed(self.model.layers):
                        if hasattr(layer, "output") and len(layer.output.shape) == 4:
                            last_conv_layer = layer
                            break

                if last_conv_layer is not None:
                    self.grad_model = keras.models.Model(
                        inputs=self.model.inputs,
                        outputs=[last_conv_layer.output, self.model.output]
                    )
                    print(f"Grad-CAM initialized with target layer: {last_conv_layer.name} ({last_conv_layer.output.shape})")
                else:
                    print("Notice: Could not identify 4D feature map layer for Grad-CAM.")
            except Exception as e:
                print(f"Warning: Failed to initialize Grad-CAM sub-model: {e}")

            # Warm up model with a dummy prediction
            dummy_input = np.zeros((1, *self.image_size, 3), dtype=np.float32)
            self.model.predict(dummy_input, verbose=0)
            print(f"{MODEL_NAME} model loaded and warmed up successfully.")

    def is_loaded(self) -> bool:
        return self.model is not None

    def preprocess_image(self, image_bytes: bytes) -> Tuple[np.ndarray, Image.Image]:
        """Preprocesses input image bytes to match DenseNet121 requirements:
        1. Open image and convert to RGB
        2. Resize to 224x224
        3. Normalize pixel values by 1/255.0
        4. Add batch dimension (1, 224, 224, 3)
        Returns (preprocessed_tensor, resized_pil_image).
        """
        image = Image.open(io.BytesIO(image_bytes))
        
        # Ensure 3 color channels
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        # Resize to expected input size
        resized_pil = image.resize(self.image_size, Image.Resampling.BILINEAR)
        
        # Convert to numpy array & rescale 1/255
        img_array = np.array(resized_pil, dtype=np.float32) / 255.0
        
        # Add batch dimension: (1, 224, 224, 3)
        img_batch = np.expand_dims(img_array, axis=0)
        return img_batch, resized_pil

    def generate_gradcam(
        self, img_tensor: np.ndarray, original_pil: Image.Image, pred_idx: int
    ) -> Tuple[Optional[str], Optional[str]]:
        """Generates Explainable AI (XAI) Grad-CAM heatmap visualization.
        Returns (base64_heatmap_overlay, base64_heatmap_raw).
        """
        if self.grad_model is None:
            return None, None

        try:
            tensor_input = tf.cast(img_tensor, tf.float32)
            with tf.GradientTape() as tape:
                conv_outputs, predictions = self.grad_model(tensor_input)
                loss = predictions[:, pred_idx]

            # Gradients of predicted class score with respect to feature maps
            grads = tape.gradient(loss, conv_outputs)
            if grads is None:
                return None, None

            # Global average pooling of gradients
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            
            # Weighted sum of feature maps
            cam = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
            
            # Apply ReLU (focus only on features with positive influence)
            cam = np.maximum(cam.numpy(), 0.0)
            
            # Normalize between 0 and 1
            cam_max = np.max(cam)
            if cam_max > 0:
                cam = cam / cam_max
            else:
                cam = np.zeros_like(cam)

            # Map to 2D JET colormap (RGB uint8)
            heatmap_rgb = apply_jet_colormap(cam)
            
            # Bilinear resize to original image size (224, 224)
            heatmap_pil = Image.fromarray(heatmap_rgb).resize(
                self.image_size, Image.Resampling.BILINEAR
            )

            # Create blended overlay (40% heatmap + 60% original radiograph)
            blended_pil = Image.blend(original_pil, heatmap_pil, alpha=0.45)

            # Encode blended overlay to Base64 data URL
            buf_overlay = io.BytesIO()
            blended_pil.save(buf_overlay, format="JPEG", quality=90)
            overlay_base64 = f"data:image/jpeg;base64,{base64.b64encode(buf_overlay.getvalue()).decode('utf-8')}"

            # Encode raw heatmap to Base64 data URL
            buf_raw = io.BytesIO()
            heatmap_pil.save(buf_raw, format="PNG")
            raw_base64 = f"data:image/png;base64,{base64.b64encode(buf_raw.getvalue()).decode('utf-8')}"

            return overlay_base64, raw_base64

        except Exception as e:
            print(f"Grad-CAM generation notice: {e}")
            return None, None

    def predict(
        self, image_bytes: bytes, filename: str, include_heatmap: bool = True
    ) -> PredictionResponse:
        """Runs model inference on an image and generates predictions with Grad-CAM heatmap."""
        if self.model is None:
            raise RuntimeError("Model is not loaded. Please call load_model() first.")

        start_time = time.perf_counter()
        
        # Preprocess
        processed_tensor, original_pil = self.preprocess_image(image_bytes)
        
        # Inference
        raw_predictions = self.model.predict(processed_tensor, verbose=0)[0]
        
        inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
        
        predicted_idx = int(np.argmax(raw_predictions))
        predicted_class = self.classes[predicted_idx]
        confidence = float(raw_predictions[predicted_idx])

        # Generate Explainable AI (Grad-CAM) Heatmap
        heatmap_overlay, heatmap_raw = (None, None)
        if include_heatmap:
            heatmap_overlay, heatmap_raw = self.generate_gradcam(
                processed_tensor, original_pil, predicted_idx
            )

        # Map predictions to class probabilities
        probabilities: Dict[str, float] = {}
        breakdown: List[ClassProbability] = []
        
        for idx, class_name in enumerate(self.classes):
            prob = float(raw_predictions[idx])
            probabilities[class_name] = round(prob, 4)
            breakdown.append(
                ClassProbability(
                    class_name=class_name,
                    probability=round(prob, 4),
                    percentage=f"{prob * 100:.2f}%"
                )
            )

        # Sort breakdown by highest probability first
        breakdown.sort(key=lambda x: x.probability, reverse=True)

        return PredictionResponse(
            filename=filename,
            predicted_class=predicted_class,
            confidence=round(confidence, 4),
            probabilities=probabilities,
            breakdown=breakdown,
            inference_time_ms=inference_time_ms,
            heatmap_overlay=heatmap_overlay,
            heatmap_raw=heatmap_raw,
            details=f"Classified as {predicted_class} with {confidence * 100:.2f}% confidence."
        )


# Singleton instance
model_service = ModelService()
