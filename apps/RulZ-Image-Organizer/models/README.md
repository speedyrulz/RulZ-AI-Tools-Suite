# Models

These pre-trained models are redistributed unmodified under their original licenses.

| File | Purpose | Source | License |
| --- | --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | Face detection + 5 landmarks (YuNet) | [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `face_recognition_sface_2021dec.onnx` | Face embeddings (SFace) | [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache 2.0 |
| `person_detection_mediapipe_2023mar.onnx` | Person detection for body pose (MediaPipe BlazePose) | [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/person_detection_mediapipe) | Apache 2.0 |
| `pose_estimation_mediapipe_2023mar.onnx` | 33 body landmarks (MediaPipe BlazePose) | [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mediapipe) | Apache 2.0 |
| `emotion-ferplus-8.onnx` | Facial expression (FER+) | [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) | MIT |

`build.ps1` downloads any that are missing.

## Place list

`assets/places.tsv.gz` (not a model) is the list of towns that the Places page and place search use, built by
`tools/build_places.py` from the GeoNames files `cities15000.zip`, `admin1CodesASCII.txt` and `countryInfo.txt`.

Place names: GeoNames (geonames.org), CC BY 4.0, reduced to capitals and towns with 15,000 people or more. The data is licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/); it was reduced, not otherwise changed.
