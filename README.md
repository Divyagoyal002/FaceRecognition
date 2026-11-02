# FaceRecognition — v2

Face detection and recognition tools using MTCNN and deep embeddings.

## Files
| File | Purpose |
|---|---|
| `MTCNN.py` | Face detection with MTCNN |
| `app.py` | Streamlit app |
| `face_similarity.py` | Compare faces via embeddings |
| `image_identification.py` | Identify faces in an image |
| `vid_mtcnn.py` | Face detection on video |
| `mlflow.ipynb` | MLflow experiment notebook |

## Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Put your own images under a local `images/` folder (git-ignored — face images are biometric data).

## Branches
- `main` — original
- `v2` — full MTCNN detection / recognition / video toolkit
