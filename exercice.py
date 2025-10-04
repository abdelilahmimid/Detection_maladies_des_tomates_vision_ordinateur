from inference_sdk import InferenceHTTPClient
import cv2
import matplotlib.pyplot as plt
import base64

# 1. Initialisation du client avec la clé API et l'URL de l'API Roboflow
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="IA39oSsli74LON9PjbOG"  # Remplace par ta propre clé API
)

# 2. Charger l'image à partir du chemin local
image_path = "tomates.jpg"  # Remplace par le chemin de ton image

# Lire l'image en bytes
with open(image_path, "rb") as f:
    image_bytes = f.read()

# Encoder l'image en base64
image_base64 = base64.b64encode(image_bytes).decode("utf-8")

# 3. Effectuer l'inférence avec le modèle Roboflow (via base64)
# Use the documented infer method instead of the infer_from_base64
result = CLIENT.infer(image_base64, model_id="inspeccion-de-tomates-frescos/1")

# 4. Afficher le résultat d'inférence (détails des objets détectés)
# Exemple de résultat retourné par Roboflow : coordonnées des boîtes englobantes et confiance
print(result)

# 5. Affichage des résultats sur l'image
# Récupérer les prédictions
predictions = result['predictions']  # Liste de prédictions (boîtes et scores)

# Charger l'image avec OpenCV pour la traiter
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convertir en RGB pour Matplotlib

# Dessiner les boîtes de détection sur l'image
for pred in predictions:
    # Les coordonnées de la boîte sont données sous forme de [x, y, width, height]
    # Calculer x_min, y_min, x_max, y_max à partir de x, y, width, height
    x_min = int(pred['x'] - pred['width'] / 2)
    y_min = int(pred['y'] - pred['height'] / 2)
    x_max = int(pred['x'] + pred['width'] / 2)
    y_max = int(pred['y'] + pred['height'] / 2)

    confidence = pred['confidence']
    label = pred['class']

    # Dessiner la boîte et afficher la confiance
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    cv2.putText(image, f"{label} {confidence:.2f}", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

# 6. Afficher l'image avec les annotations
plt.imshow(image)
plt.axis('off')  # Ne pas afficher les axes
plt.show()