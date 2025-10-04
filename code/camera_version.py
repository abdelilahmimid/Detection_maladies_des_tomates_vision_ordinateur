from inference_sdk import InferenceHTTPClient
import cv2
import base64

# 1. Initialisation du client Roboflow
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="IA39oSsli74LON9PjbOG"  # Remplace par ta propre clé API
)

# 2. Ouvrir la webcam
cap = cv2.VideoCapture(0)  # 0 = première caméra

if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la webcam.")
    exit()

print("Webcam activée. Appuie sur 'q' pour quitter.")

while True:
    # 3. Lire une image de la caméra
    ret, frame = cap.read()
    if not ret:
        print("Erreur : Impossible de lire l'image depuis la caméra.")
        break

    # 4. Encoder l'image au format base64
    _, buffer = cv2.imencode('.jpg', frame)
    image_base64 = base64.b64encode(buffer).decode('utf-8')

    # 5. Inférence avec Roboflow
    try:
        result = CLIENT.infer(image_base64, model_id="inspeccion-de-tomates-frescos/1")
    except Exception as e:
        print("Erreur lors de l'inférence :", e)
        continue

    # 6. Dessiner les prédictions (si confiance > 0.9)
    for pred in result['predictions']:
        confidence = pred['confidence']
        if confidence < 0.9:
            continue  # Ignorer les prédictions faibles

        x_min = int(pred['x'] - pred['width'] / 2)
        y_min = int(pred['y'] - pred['height'] / 2)
        x_max = int(pred['x'] + pred['width'] / 2)
        y_max = int(pred['y'] + pred['height'] / 2)
        label = pred['class']

        # Boîte + texte
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {confidence:.2f}", (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 7. Affichage en direct
    cv2.imshow("Détection Roboflow - Appuie sur 'q' pour quitter", frame)

    # 8. Quitter avec la touche 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stream arrêté par l'utilisateur.")
        break

# 9. Libération des ressources
cap.release()
cv2.destroyAllWindows()
