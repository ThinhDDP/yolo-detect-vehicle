## Install and run

Use Python 3.10+ in a virtual environment. Install PyTorch for your CPU or GPU
first using https://pytorch.org/get-started/locally/ if you need a specific build.
Then, from the extracted `traffic_och` folder:

```bash
python -m pip install -r requirements.txt
python traffic.py --source traffic.mp4 --device 0 --output runs/traffic_01
```

The pretrained weights download on first use. Internet is needed for that
first download. Use `--device cpu` for a CPU; omit `--device` for automatic
selection. CPU processing at 1280 pixels may be slow. Start with a short clip:

```bash
python traffic.py --source traffic.mp4 --max-frames 100 --device 0 --output runs/trial
python traffic.py --source intersection.jpg --device cpu --output runs/image_01
python traffic.py --source 0 --max-frames 300 --output runs/camera_01
```

Each output directory must be new to prevent overwriting earlier results.

Default vehicle labels are `bicycle`, `car`, `motorcycle`, `bus`, and `truck`.
The pretrained COCO model groups scooters and motorcycles under `motorcycle`;
it has no separate labels for scooter, tuk-tuk, electric bike, or van.
People are excluded from vehicle counts, so riders are not separately counted.
The motorcycle mask ordinarily represents the vehicle rather than the whole
rider-plus-vehicle silhouette.

YOLO26 NMS-free head, so `--iou` applies to the default NMS path.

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

Consult the Ultralytics license terms when distributing this project or
integrating the model into a commercial product:
https://www.ultralytics.com/license
