
# Virtual Mouse Using Hand Gestures

## About the Project
This project is a virtual mouse system that allows users to control their computer mouse using hand gestures through a webcam.

It uses MediaPipe Hand Landmarker to detect 21 hand landmarks and PyAutoGUI to perform mouse operations.

## Features
- Real-time hand detection.
- Detection of 21 hand landmarks.
- Cursor movement using the index finger.
- Left-click using thumb and index finger pinch.
- Double-click using thumb and middle finger pinch.
- Scrolling using index and middle finger gestures.
- Hand skeleton visualization.

## Technologies Used
- Python
- MediaPipe
- OpenCV
- NumPy
- PyAutoGUI

## Project Structure
```text
Virtual-Mouse-Hand-Gestures/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Virtual-Mouse-Hand-Gestures.git
```

Open the project folder:

```bash
cd Virtual-Mouse-Hand-Gestures
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Execute:

```bash
python main.py
```

Allow webcam access when prompted. The hand detection model downloads automatically on the first run.

Press **Q** to close the application.

## Gesture Controls

| Hand Gesture | Action |
|---|---|
| Index finger up | Move cursor |
| Thumb + index pinch | Left-click |
| Thumb + middle pinch | Double-click |
| Index + middle fingers up | Scroll |

## Learning Outcomes
- Understanding hand landmark detection.
- Learning real-time computer vision.
- Controlling mouse operations using Python.
- Understanding gesture recognition.
- Working with MediaPipe and PyAutoGUI.

## Author
Created as a Python Computer Vision project.
