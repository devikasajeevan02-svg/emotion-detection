# Real-Time Face Emotion Recognition

A Streamlit web app that captures live webcam video, detects faces, and predicts the dominant emotion in real time using DeepFace.

## Features

- Live webcam video feed rendered in the browser via Streamlit
- Face detection using OpenCV (via DeepFace)
- Real-time emotion classification (happy, sad, angry, surprise, neutral, etc.)
- Background threading so emotion analysis doesn't block the video loop
- On-screen overlay showing face confidence score and dominant emotion
- Fallback "Face Not Detected" message when no face is found

## Requirements

- Python 3.8+
- A working webcam
- Packages:
  ```
  streamlit
  opencv-python
  numpy
  deepface
  ```

## Installation

```bash
pip install streamlit opencv-python numpy deepface
```

Run the app with:

```bash
streamlit run app.py
```
