import cv2
import mediapipe as mp
import pyautogui
import numpy as np

class MouseController:
    def _init_(self, video_source=0):
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise ValueError("Unable to open video source", video_source)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1)
        self.mp_drawing = mp.solutions.drawing_utils
        self.screen_width, self.screen_height = pyautogui.size()
        self.cam_width, self.cam_height = (640, 480)  # Default resolution

    def start(self):
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # Flip the frame horizontally for a selfie-view display
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    self.control_mouse(hand_landmarks)

            cv2.imshow('Mouse Control', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

    def control_mouse(self, hand_landmarks):
        # Extract the coordinates of the index finger tip (landmark 8)
        index_finger_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        x = int(index_finger_tip.x * self.cam_width)
        y = int(index_finger_tip.y * self.cam_height)

        # Convert the coordinates to screen resolution
        screen_x = np.interp(x, [0, self.cam_width], [0, self.screen_width])
        screen_y = np.interp(y, [0, self.cam_height], [0, self.screen_height])

        # Move the mouse to the new coordinates
        pyautogui.moveTo(screen_x, screen_y)

if _name_ == "_main_":
    try:
        mc = MouseController()
        mc.start()
    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")