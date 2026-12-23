import cv2
import numpy as np


class GradCAM:
    """Shows which regions pushed one disease score up.

    Use it as `with GradCAM(model, layer) as cam:` so the hook is removed
    afterwards. The app keeps one model in memory, so leftover hooks would pile up.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.handle = target_layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        # Copy now: DenseNet's next step (an in-place ReLU) changes this tensor.
        self.activations = output.detach().clone()
        output.register_hook(self._save_gradient)

    def _save_gradient(self, gradient):
        self.gradients = gradient.detach().clone()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.handle.remove()

    def generate(self, input_tensor, class_idx):
        """Return a 224x224 heatmap from 0 to 1."""
        self.model.zero_grad()
        self.model(input_tensor.requires_grad_(True))[0, class_idx].backward()

        gradients = self.gradients[0].cpu().numpy()
        activations = np.maximum(self.activations[0].cpu().numpy(), 0)
        weights = gradients.mean(axis=(1, 2))
        cam = np.maximum(np.tensordot(weights, activations, axes=1), 0)

        cam = cv2.resize(cam.astype(np.float32), (224, 224))
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam


def overlay_heatmap(image, cam, colormap=cv2.COLORMAP_INFERNO):
    """Blend a heatmap over an RGB image. Returns RGB."""
    heatmap = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), colormap), cv2.COLOR_BGR2RGB)
    blend = 0.55 * heatmap.astype(np.float32) + 0.45 * image.astype(np.float32)
    return (blend / max(blend.max(), 1) * 255).astype(np.uint8)
