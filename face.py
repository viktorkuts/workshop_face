import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

IMAGES = "images"
THRESHOLD = 0.5

def get_image_embeddings(app, images):
    embeddings = []
    for name in os.listdir(images):
        if not name.lower().endswith((".jpeg", ".jpg", ".png")):
            continue
        
        path = os.path.join(images, name)
        image = cv2.imread(path)

        if not image.any():
            continue

        face = app.get(image)

        if not face:
            continue

        emb = face[0].normed_embedding
        embeddings.append((path, emb))
    return embeddings

def draw_face_info(img, face, label, color):
    bbox = face.bbox.astype(int)
    cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    
    text_pos = (bbox[0], bbox[1] - 10)
    cv2.putText(img, label, text_pos, font, font_scale, color, thickness, cv2.LINE_AA)
    
    return img

app = FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640,640))

embeddings = get_image_embeddings(app, IMAGES)

stream = cv2.VideoCapture(0)

if not stream.isOpened():
    print("Couldn't open webcam")
    exit(1)

while True:
    ret, frame = stream.read()
    if not ret:
        print("Error reading next frame")
        exit(1)
    
    frame = cv2.flip(frame, 1)
    faces = app.get(frame)

    if faces:
        detected_face = faces[0]
        emb = detected_face.normed_embedding

        match = {
            "filename": "?",
            "similarity": 0.0
        }

        # cosine similarity
        for ref_file, ref_emb in embeddings:
            similarity = emb @ ref_emb.T

            if similarity > match["similarity"]:
                match["similarity"] = similarity
                match["filename"] = ref_file
        
        if match["similarity"] > THRESHOLD:
            frame = draw_face_info(frame, detected_face, f"Match: {match["filename"].split("/")[1]} ({match["similarity"]:.2f})", (0, 255, 0))
        else:
            frame = draw_face_info(frame, detected_face, f"No match: ({match["similarity"]:.2f})", (255, 0, 0))

    cv2.imshow('Face verifier', frame)

    if cv2.waitKey(1) & 0xFF == (ord('q')):
        break


stream.release()
cv2.destroyAllWindows()