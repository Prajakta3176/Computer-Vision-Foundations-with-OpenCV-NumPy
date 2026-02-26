"""
-------------------------------------------------------
Computer Vision Foundations with OpenCV & NumPy
India Space Academy Assignment
Student: Prajakta Mondhe
-------------------------------------------------------
"""

import cv2
import numpy as np

# TASK 1 — LANDING PAD FINDER (CIRCLE DETECTION)
def landing_pad_finder(image_path):

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=50,
        param1=100,
        param2=30,
        minRadius=20,
        maxRadius=200
    )

    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")

        for (x, y, r) in circles:
            cv2.circle(img, (x, y), r, (0, 255, 0), 3)

            cv2.line(img, (x-10, y), (x+10, y), (0,0,255), 2)
            cv2.line(img, (x, y-10), (x, y+10), (0,0,255), 2)

    cv2.imshow("Landing Pad Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# TASK 2 — HORIZON LEVELER (IMAGE ROTATION)
def horizon_leveler(image_path, angle):

    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h))


    crop = rotated[h//10:9*h//10, w//10:9*w//10]

    cv2.imshow("Leveled Horizon", crop)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# TASK 3 — OBSTACLE ALERT SYSTEM (RED DETECTION)
def obstacle_alert(image_path):

    img = cv2.imread(image_path)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


    lower_red1 = np.array([0,120,70])
    upper_red1 = np.array([10,255,255])

    lower_red2 = np.array([170,120,70])
    upper_red2 = np.array([180,255,255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    mask = mask1 + mask2

    danger_percentage = (
        np.count_nonzero(mask) / mask.size
    ) * 100

    if danger_percentage > 10:
        print("DANGER: OBSTACLE DETECTED!")

    result = cv2.bitwise_and(img, img, mask=mask)

    cv2.imshow("Red Detection Mask", mask)
    cv2.imshow("Obstacle Highlight", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# TASK 4 — NIGHT VISION BOOSTER (BRIGHTNESS)
def night_vision_booster(image_path):

    img = cv2.imread(image_path)

    enhanced_img = np.clip(img + 50, 0, 255).astype(np.uint8)

    cv2.imshow("Original", img)
    cv2.imshow("Night Vision Boost", enhanced_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# TASK 5 — MOTION BLUR SIMULATOR
def motion_blur(image_path):

    img = cv2.imread(image_path)

    kernel = np.zeros((5,5))
    kernel[2,:] = 1/5

    blurred = cv2.filter2D(img, -1, kernel)

    cv2.imshow("Motion Blur", blurred)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



if __name__ == "__main__":

    image = "sample.png"   

    landing_pad_finder(image)
    horizon_leveler(image, -15)
    obstacle_alert(image)
    night_vision_booster(image)
    motion_blur(image)