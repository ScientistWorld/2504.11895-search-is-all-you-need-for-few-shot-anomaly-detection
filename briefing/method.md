# Paper's Method

## Key Contribution

VisionAD shows that a plain visual nearest-neighbor search pipeline can outperform more complex few-shot anomaly-detection systems when paired with strong frozen visual foundation features and carefully chosen augmentations.

## Approach

The method extracts patch tokens from a frozen DINOv2-Reg ViT at several intermediate layers, fuses those layers by averaging their feature tokens, and builds a support memory from the few available normal images. The support memory is expanded with rotations and horizontal/vertical flips. For each query image, the method computes patch-wise cosine nearest-neighbor distances to the support memory, producing an anomaly map. It also evaluates pseudo multi-view variants of the query/support pair and sums the maps. The image anomaly score is the mean of the top 1% highest anomaly-map pixels.

## Main Claims

The primary claim is that this training-free visual search procedure achieves state-of-the-art few-shot anomaly detection on MVTec-AD, VisA, and Real-IAD. Secondary claims are that stronger visual foundation models, multi-layer feature fusion, support augmentation, pseudo multi-view scoring, and class-aware memory each contribute to the final performance.
