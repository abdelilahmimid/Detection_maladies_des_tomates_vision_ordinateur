from inference_sdk import InferenceHTTPClient
import cv2
import base64

# Initialisation Roboflow
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="IA39oSsli74LON9PjbOG"
)

# Ouvrir la webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la webcam.")
    exit()

print("Webcam activée. Appuie sur 'q' pour quitter.")

# Variables
frame_count = 0
infer_interval = 10
last_predictions = []

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erreur de lecture de la caméra.")
        break

    frame_count += 1

    if frame_count % infer_interval == 0:
        # Redimensionner l’image
        resized_frame = cv2.resize(frame, (416, 416))
        _, buffer = cv2.imencode('.jpg', resized_frame)
        image_base64 = base64.b64encode(buffer).decode('utf-8')

        # Inférence Roboflow
        try:
            result = CLIENT.infer(image_base64, model_id="inspeccion-de-tomates-frescos/1")
            last_predictions = result['predictions']
        except Exception as e:
            print("Erreur d'inférence :", e)
            last_predictions = []

    # Dessiner les prédictions (en utilisant les dernières)
    for pred in last_predictions:
        confidence = pred['confidence']
        if confidence < 0.9:
            continue
        # Recalcule les coordonnées pour image non redimensionnée
        scale_x = frame.shape[1] / 416
        scale_y = frame.shape[0] / 416
        x_min = int((pred['x'] - pred['width'] / 2) * scale_x)
        y_min = int((pred['y'] - pred['height'] / 2) * scale_y)
        x_max = int((pred['x'] + pred['width'] / 2) * scale_x)
        y_max = int((pred['y'] + pred['height'] / 2) * scale_y)
        label = pred['class']

        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {confidence:.2f}", (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Détection Roboflow - Appuie sur 'q' pour quitter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
