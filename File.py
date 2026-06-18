import cv2
import numpy as np
import pyautogui

# Function to detect hand and fingers using contour detection
def detect_hand(frame, prev_x, prev_y):
    # Convert frame to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define range of skin color in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Threshold the HSV image to get only skin color
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Blur the mask to help remove noise
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    
    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # If no contours are found, return the previous position
    if len(contours) == 0:
        return prev_x, prev_y
    
    # Find the largest contour
    cnt = max(contours, key=lambda x: cv2.contourArea(x))
    
    # Find the center of the contour
    M = cv2.moments(cnt)
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
    else:
        cx, cy = prev_x, prev_y
    
    return cx, cy

def draw_triangle(frame, center_x, center_y, size=20):
    # Calculate the vertices of the triangle
    half_size = size // 2
    pt1 = (center_x, center_y - half_size)
    pt2 = (center_x - half_size, center_y + half_size)
    pt3 = (center_x + half_size, center_y + half_size)
    points = np.array([pt1, pt2, pt3], np.int32)
    points = points.reshape((-1, 1, 2))
    
    # Draw the triangle
    cv2.polylines(frame, [points], isClosed=True, color=(0, 255, 0), thickness=2)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    prev_x, prev_y = 0, 0
    screen_width, screen_height = pyautogui.size()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image.")
            break
        
        frame = cv2.flip(frame, 1)
        frame_height, frame_width = frame.shape[:2]
        
        # Detect hand and get its position
        x, y = detect_hand(frame, prev_x, prev_y)
        
        # Map the hand position to screen coordinates
        screen_x = int(screen_width * (x / frame_width))
        screen_y = int(screen_height * (y / frame_height))
        
        # Move the mouse
        pyautogui.moveTo(screen_x, screen_y)
        
        # Draw a triangle at the hand position
        draw_triangle(frame, x, y)
        
        # Show the frame
        cv2.imshow('Touchless Virtual Mouse', frame)
        
        prev_x, prev_y = x, y
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
