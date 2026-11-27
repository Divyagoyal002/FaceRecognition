# Face Similarity Detector

Upload two photos, and the app tells you whether they contain the same person. It's a Streamlit app built on pretrained face models.

## How it works

1. **Detect:** MTCNN (`facenet-pytorch`) finds every face in each image and crops it.
2. **Embed:** each crop is resized to 160×160 and passed through InceptionResnetV1, pretrained on VGGFace2, which returns a 512-d embedding.
3. **Score:** every face in image 1 is compared with every face in image 2 using a weighted score:
   `0.7 × cosine similarity + 0.3 × exp(−Mahalanobis distance)`.
   A pair counts as a match when the score is above 0.5.

## Run

```bash
pip install -r requirements.txt
streamlit run face_similarity.py
```

## Limitations

- The Mahalanobis term uses a covariance matrix estimated from only the faces in the two uploaded images. With so few samples in 512 dimensions it's a pseudo-inverse of a rank-deficient matrix, so that term adds little. Cosine similarity does most of the work. A better approach is to estimate the covariance once from a reference set of faces.
- The weights and the 0.5 threshold were set by hand, not tuned on a labelled verification set. They should be calibrated on a set like LFW before the score is used for anything real.
- There's no liveness or spoof check, so it isn't suitable for real identity verification on its own.

The `v2` branch adds video face detection (`vid_mtcnn.py`) and image identification scripts.
