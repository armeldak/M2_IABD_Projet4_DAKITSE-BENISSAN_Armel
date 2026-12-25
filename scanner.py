import cv2
import numpy as np

def lire_image(video):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
    ok, img = cap.read()
    cap.release()
    assert ok, "Vidéo non lue"
    return img

def trouver_coins(img):
    b = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 2], (5, 5), 0)
    _, m = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = np.ones((9, 9), np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = cv2.convexHull(max(contours, key=cv2.contourArea))
    q = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    assert len(q) == 4, "4 coins non trouvés"
    q = q.reshape(4, 2).astype(np.float32)
    s, d = q.sum(axis=1), q[:, 1] - q[:, 0]
    return np.float32([q[s.argmin()], q[d.argmin()], q[s.argmax()], q[d.argmax()]])

def redresser(img, coins):
    cible = np.float32([[0, 0], [1239, 0], [1239, 1753], [0, 1753]])
    M = cv2.getPerspectiveTransform(coins, cible)
    return cv2.warpPerspective(img, M, (1240, 1754), flags=cv2.INTER_CUBIC)

def nettoyer(scan):
    gris = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    fond = cv2.medianBlur(cv2.dilate(gris, noyau), 21)
    sans_ombres = cv2.divide(gris, fond, scale=255)
    return sans_ombres
