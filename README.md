# Computer Vision · PR 2 — Classical Pre-Processing, Face & Object Detection

End-to-end experiments on classical image processing, face detection, and object detection implemented in Python using **OpenCV 5.0.0**, **Ultralytics YOLOv8 (`yolov8n`)**, **NumPy**, and **Matplotlib** across **Tasks 1–5** in `PR2.ipynb`.

## Overview & Tasks Completed

- **Task 1 — Morphological Operations:** Applied structuring elements (`MORPH_ELLIPSE`) and morphological transforms—erosion, dilation, opening (`MORPH_OPEN`), and closing (`MORPH_CLOSE`)—to inspect structural behavior, suppress small noise specks, fill gaps, and refine image regions.
- **Task 2 — Bitwise Operations & Histograms:** Performed bitwise masking (`bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`), brightness/contrast scaling, and intensity histogram analysis (`calcHist`) to isolate regions of interest (ROIs) and examine tonal/exposure distributions.
- **Task 3 — YuNet Face Detection (`FaceDetectorYN`):** Loaded and ran OpenCV's YuNet face detector (`face_detection_yunet_2023mar.onnx`, `score_threshold=0.9`) to detect human faces along with five facial landmarks (eyes, nose tip, and mouth corners) and draw annotated detections.
- **Task 4 — YOLOv8 Object Detection (`yolov8n`):** Loaded and ran Ultralytics `yolov8n` (`conf=0.25`) for multi-class object detection across general scenes, rendering bounding boxes, class labels, and confidence scores.
- **Task 5.1 — Unified Pipeline (`run_unified_frame`):** Integrated optional `3x3` elliptical morphological opening (`apply_morph_open=True, ksize=3`), YuNet face detection, and `yolov8n` object detection into a single frame-processing pipeline with combined visual overlays and per-frame face and object counts.
- **Task 5.2 — Noisy-Frame Pre-Cleaning:** Injected synthetic Gaussian noise plus sparse salt-and-pepper specks onto a base frame and compared `run_unified_frame` **without** opening (`apply_morph_open=False`) against **with** `3x3` elliptical opening (`apply_morph_open=True, ksize=3`) side by side to evaluate noise cleanup and detection counts.
- **Task 5.3 — FPS Benchmark (100 Frames):** Executed a warmup pass followed by a 100-frame benchmark across three configurations: YuNet Face Alone (`7.61 FPS`, `13.140s` total), YOLOv8n Alone (`85.87 FPS`, `1.165s` total), and Full Combined Pipeline with `3x3` opening + YuNet + YOLOv8n (`10.38 FPS`, `9.637s` total), plotting the results in a bar chart.
- **Task 5.4 — Final Results Comparison:** Built a structured six-column comparison table evaluating morphological operations, bitwise masking and histograms, YuNet (`FaceDetectorYN`), and `yolov8n` across technique type, what it detects/does, lighting robustness, approximate FPS, and best use case.
- **Task 5.5 — Deployment & Trade-Off Reflection:** Analyzed accuracy-to-compute trade-offs for real-time monitoring (favoring selective `3x3` opening and target-class filtering over unconditional pre-processing) and outlined deployment adaptations for low-power edge devices versus cloud servers.

## Key Results Summary

| Task / Technique | Type | What It Detects / Does | Lighting Robustness | Metric / Approx. Speed | Best Use Case |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Task 1 — Morphological Ops | Classical | Removes noise specks, fills gaps, refines shapes (`MORPH_OPEN`, `MORPH_CLOSE`, erode/dilate) | Moderate–High on binary/thresholded masks; sensitive to raw pixel intensity shifts | ~150–400+ FPS (640x480 CPU) | Pre-cleaning noisy masks or frames before detection |
| Task 2 — Bitwise & Histograms | Classical | Masked ROIs, pixel intensity distributions, brightness/contrast shifts (`bitwise_*`, `calcHist`) | High for diagnosing exposure/contrast shifts; helps normalize poor contrast | ~200–500+ FPS (CPU) | ROI isolation, exposure inspection, and contrast adjustment |
| Task 3 — YuNet (`FaceDetectorYN`) | Deep Learning | Human faces, 5 facial landmarks, and confidence scores | Moderate; degrades under heavy blur, low light, or extreme pose angles | 7.61 FPS (13.140s / 100 frames) | Face localization, landmark alignment, and close-up face tasks |
| Task 4 — YOLOv8n (`yolov8n.pt`) | Deep Learning | Multi-class objects (80 COCO classes) with bounding boxes & confidence | Moderate–High across varied scenes; small/occluded items harder in low light | 85.87 FPS (1.165s / 100 frames) | Fast real-time multi-object detection and class filtering |
| Task 5.1–5.3 — Combined Pipeline | Classical + DL | `3x3` opening + YuNet faces + YOLOv8n objects with combined overlays & counts | Combined behavior of pre-cleaning, YuNet, and YOLOv8n | 10.38 FPS (9.637s / 100 frames) | End-to-end visual inspection combining pre-processing, faces, and objects |

## Repository Contents

- `PR2.ipynb` — Complete notebook containing code, visualizations, noisy-frame comparisons, 100-frame FPS benchmark results, final comparison table, and deployment reflection across Tasks 1–5.
- `requirements.txt` — Lists required Python packages (`opencv-python`, `numpy`, `matplotlib`, `ultralytics`).
- `README.md` — Project overview, task-wise breakdown, benchmark summary, and repository contents.
