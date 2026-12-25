# Projet 4 : Numérisation documentaire mobile, redressement et OCR

Contrôle continu, Vision par ordinateur et OpenCV, Master 2 IABD (Ascencia Keyce), 2026-2027.

**Auteur :DAKITSE-BENISSAN Armel

## Objectif
Détecter un document filmé avec un mobile, redresser sa perspective, supprimer les ombres, segmenter les caractères et les reconnaître par apprentissage automatique.

## Modules

| Module | Fichier | Description |
|---|---|---|
| M1 : Couleurs et histogrammes | `0.ipynb` | Espaces HSV et Lab pour séparer le papier du fond, histogramme encre / papier |
| M2 : Prétraitement et morphologie | `M2.ipynb` | Redressement perspectif à 4 points, suppression des ombres, CLAHE |
| M3 : Contours et points clés | `M3.ipynb` | Canny, contours, quadrilatère, Hough, recalage ORB/SIFT |
| M4 : Segmentation | `M4.ipynb` | Seuillage d'Otsu et adaptatif, découpage des caractères |
| M5 : OCR | `M5.ipynb` | Descripteurs HOG et classification des chiffres |
| M6 : Vidéo et suivi | `M6.ipynb` | Suivi des 4 coins par flot optique, déclenchement automatique |

## Autres fichiers
- `audit_dataset.py` : audit du dataset, avec le rapport `dataset_audit_report.json`
- `scanner.py` : code Python du scanner
- `ocr_chiffres.joblib` : modèle OCR entraîné
- `caracteres/` : images des caractères

## Datasets
Sujet basé sur [SmartDoc-2015](https://zenodo.org/records/1230203) et MNIST ou SVHN.

## Installation
```bash
pip install -r requirements.txt
jupyter notebook
```
Exécuter les notebooks dans l'ordre, de M1 à M6.

## Résultats
![M1](m1_resultats.png)
![M2](final_m2.png)
![Matrice de confusion](m5_confusion.png)
![Courbes M6](m6_courbes.png)
![Profilage](profilage.png)

Vidéo du suivi : [m6_suivi.mp4](m6_suivi.mp4)
