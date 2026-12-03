import cv2
import numpy as np
import tensorflow as tf

def make_gradcam_heatmap(img_array, model, class_index):
    # Access the MobileNetV2 base model inside our full model
    base_model = model.layers[1]

    with tf.GradientTape() as tape:
        conv_outputs = base_model(img_array, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for layer in model.layers[2:]:
            x = layer(x, training=False)
        preds = x
        class_channel = preds[:, class_index]

    # Compute gradients of the predicted disease score with respect to the last conv layer
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Keep only positive influence (ReLU) and normalize between 0 and 1
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(original_img_rgb, heatmap, alpha=0.4):
    heatmap_resized = cv2.resize(heatmap, (original_img_rgb.shape[1], original_img_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(original_img_rgb, 1 - alpha, heatmap_colored, alpha, 0)
    return superimposed