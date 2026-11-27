## Install and run

Use Python 3.10+ in a virtual environment. Install PyTorch for your CPU or GPU
first using https://pytorch.org/get-started/locally/ if you need a specific build.

Use traffic.py for regular inference
```bash
python -m pip install -r requirements.txt
python traffic.py --source traffic.mp4 --device 0 --output runs/traffic_01
```
Use compare.py for generating comparisons between default yolo and with quick hull algorithm

```bash
python compare.py --source traffic.mp4 --device 0 --output runs/traffic_01
```
Use benchmark.py to benchmark tightness and time of quick hull vs brute force algorithm
```bash
python bechmark.py --source traffic.mp4 --device 0 --output runs/traffic_01
```

## Results

- `annotated.mp4` for videos/cameras, or `annotated.jpg` for an image.
- `detections.jsonl`: one JSON object per frame, with class counts, bounding
  boxes, confidence, visible mask area, and hull polygons.
- `metadata.json`: settings, class names, and installed Ultralytics version.

## Official API references

- YOLO26 models: https://docs.ultralytics.com/models/yolo26/
- Segmentation weights/results: https://docs.ultralytics.com/tasks/segment/
- Prediction arguments and retina masks: https://docs.ultralytics.com/modes/predict/
- COCO labels: https://docs.ultralytics.com/datasets/detect/coco/
- Segmentation annotations: https://docs.ultralytics.com/datasets/segment/

## Quickhull paper references
N. K. Linh, P. T. An, and T. V. Hoai. A fast and efficient algorithm for determining the
connected orthogonal convex hulls. Applied Mathematics and Computation, 429:127183,
2022. doi:10.1016/j.amc.2022.127183.


