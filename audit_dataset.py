import json, hashlib, cv2
import numpy as np
from pathlib import Path
from sklearn.datasets import fetch_openml

videos = sorted(Path("testDataset").glob("background*/*.avi"))
temoins = []
for v in videos[:5]:
    cap = cv2.VideoCapture(str(v))
    temoins.append({"fichier": v.as_posix(),
                    "resolution": [int(cap.get(3)), int(cap.get(4))],
                    "images": int(cap.get(7)),
                    "sha256": hashlib.sha256(v.read_bytes()).hexdigest()[:16]})
    cap.release()

X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X = X.astype(np.uint8)

rapport = {
    "projet": 4,
    "smartdoc": {"videos": len(videos),
                 "verites_terrain_xml": len(list(Path("testDataset").glob("background*/*.gt.xml"))),
                 "temoins": temoins},
    "mnist": {"images": len(X), "taille": "28x28",
              "classes": len(np.unique(y)),
              "moyenne_pixels": round(float(X.mean()), 2),
              "sha256": hashlib.sha256(X.tobytes()).hexdigest()[:16]}
}
Path("dataset_audit_report.json").write_text(json.dumps(rapport, indent=4))
print(json.dumps(rapport["mnist"], indent=4))
