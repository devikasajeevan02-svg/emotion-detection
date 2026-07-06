import cv2
import streamlit as st
import numpy as np
import threading
from deepface import DeepFace

# Shared state between threads
result_lock = threading.Lock()
latest_result = None
analysis_running = False

def analyze_in_background(frame):
    global latest_result, analysis_running
    try:
        result = DeepFace.analyze(
            img_path=frame,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend="opencv",
            align=True,
            silent=True
        )
        with result_lock:
            latest_result = result
    except Exception:
        pass
    finally:
        analysis_running = False

def overlay_text_on_frame(frame, texts):
    for i, text in enumerate(texts):
        y = 20 + i * 22
        # Dark background pill per line
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (8, y - 15), (18 + tw, y + 6), (0, 0, 0), -1)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)
    return frame

def facesentiment():
    global latest_result, analysis_running

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        st.error("Could not open webcam.")
        return

    # Lower resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    stframe = st.image([])

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            continue

        # Kick off analysis in background only if not already running
        if not analysis_running:
            analysis_running = True
            t = threading.Thread(target=analyze_in_background, args=(frame.copy(),), daemon=True)
            t.start()

        # Use latest available result to draw overlay
        with result_lock:
            result = latest_result

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if result and result[0].get("face_confidence", 0) > 0.5:
            try:
                face_coordinates = result[0]["region"]
                x, y, w, h = face_coordinates['x'], face_coordinates['y'], face_coordinates['w'], face_coordinates['h']

                # Remap emotions that DeepFace commonly mislabels
                emotion_map = {"fear": "sad", "disgust": "angry"}
                emotion = emotion_map.get(result[0]['dominant_emotion'], result[0]['dominant_emotion'])

                cv2.rectangle(frame_rgb, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame_rgb, emotion, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

                texts = [
                    f"Face Confidence: {round(result[0]['face_confidence'], 3)}",
                    f"Dominant Emotion: {emotion}",
                ]
                frame_rgb = overlay_text_on_frame(frame_rgb, texts)
            except Exception:
                pass
        else:
            # Show "Face Not Detected" message on frame
            h, w = frame_rgb.shape[:2]
            cv2.putText(frame_rgb, "Face Not Detected", (w // 2 - 120, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

        stframe.image(frame_rgb, channels="RGB")

    cap.release()
    cv2.destroyAllWindows()

def main():

    html_temp_home1 = """<div style padding:10px">
                            <h3 style="color:white;text-align:center;">
                            Real time face emotion recognition.</h3>
                            </div>
                            </br>"""
    st.markdown(html_temp_home1, unsafe_allow_html=True)
    facesentiment()

if __name__ == "__main__":
    main()
