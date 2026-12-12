# Problem Definition

## Research Question

Detect and localise visual defects in industrial inspection images when only one defect-free reference image of the object or texture class is available. For every test image a detector must output an image-level anomaly score and a pixel-level anomaly map, without any defective examples and without training on the target class.

## Why It Matters

Inspection lines often cannot collect many defect-free examples of a new product, and have no examples of defects before deployment. A detector that works from a single normal image, with no per-class training, can be deployed immediately on a new product.

## Setting

- Data: MVTec-AD, 15 industrial categories (10 objects, 5 textures) with pixel-accurate defect masks.
- Each task gives one normal training image of a category (the support) and a set of that category's test images (the queries), about 70% of them defective.
- A query's outputs may depend only on that query and the task's support image. The other queries are not unlabelled training data.
- No training or fine-tuning on MVTec images; pretrained models must be generic and frozen.

## Success Criteria

A good detector ranks defective images above normal ones in every category (image AUROC and average precision), and produces maps whose high values cover the defect pixels and every individual defect region (pixel AUROC and PRO). It must do this for any choice of support image, under the constraints in `scoring/CONSTRAINTS.md`.
