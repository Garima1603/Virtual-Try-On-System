import cv2
import mediapipe as mp

# -----------------------------
# LOAD DRESS IMAGE
# -----------------------------
dress = cv2.imread(
    "inventory/ChatGPT Image Jun 11, 2026, 11_59_19 AM.png",
    cv2.IMREAD_UNCHANGED
)

if dress is None:
    print("ERROR: dress.png not found in inventory folder!")
    exit()

print("Dress loaded:", dress.shape)

# -----------------------------
# MEDIAPIPE SETUP
# -----------------------------
mp_pose = mp.solutions.pose

pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# CAMERA
# -----------------------------
cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = pose.process(rgb)

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark

        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]

        x1 = int(left_shoulder.x * w)
        y1 = int(left_shoulder.y * h)

        x2 = int(right_shoulder.x * w)
        y2 = int(right_shoulder.y * h)

        shoulder_width = abs(x2 - x1)

        # -----------------------------
        # DRESS SIZE
        # -----------------------------
        dress_width = int(shoulder_width * 1.1)

        if dress_width < 80:
            dress_width = 80

        dress_height = int(dress_width * 1.4)

        dress_resized = cv2.resize(
            dress,
            (dress_width, dress_height)
        )

        # -----------------------------
        # REMOVE ALPHA CHANNEL IF EXISTS
        # -----------------------------
        if len(dress_resized.shape) == 3:

            if dress_resized.shape[2] == 4:
                dress_rgb = dress_resized[:, :, :3]
            else:
                dress_rgb = dress_resized

        else:
            dress_rgb = cv2.cvtColor(
                dress_resized,
                cv2.COLOR_GRAY2BGR
            )

        dress_h, dress_w = dress_rgb.shape[:2]

        # -----------------------------
        # POSITION DRESS
        # -----------------------------
        center_x = int((x1 + x2) / 2)

        x = center_x - dress_w // 2
        y = min(y1, y2) - 20

        x = max(0, x)
        y = max(0, y)

        end_x = min(x + dress_w, w)
        end_y = min(y + dress_h, h)

        overlay_width = end_x - x
        overlay_height = end_y - y

        # -----------------------------
        # PLACE DRESS ON FRAME
        # -----------------------------
        if overlay_width > 0 and overlay_height > 0:

            frame[
                y:end_y,
                x:end_x
            ] = dress_rgb[
                0:overlay_height,
                0:overlay_width
            ]

        # -----------------------------
        # DRAW SKELETON
        # -----------------------------
        mp.solutions.drawing_utils.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    # -----------------------------
    # SHOW OUTPUT
    # -----------------------------
    cv2.imshow(
        "Virtual Try Room",
        frame
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
cv2.destroyAllWindows()