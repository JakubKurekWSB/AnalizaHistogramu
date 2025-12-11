import numpy as np
import matplotlib.pyplot as plt
import cv2
import urllib.request

def load_image_from_url(url):
    try:
        print(f"Pobieranie zdjecia z: {url} ...")
        req = urllib.request.Request(
            url, 
            data=None, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/96.0.4664.110 Safari/537.36'}
        )
        with urllib.request.urlopen(req) as response:
            arr = np.asarray(bytearray(response.read()), dtype=np.uint8)
        image = cv2.imdecode(arr, -1)
        if image is None:
            return None
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    except Exception as e:
        print(f"Blad: {e}")
        return None

def calculate_histogram_stats(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist_norm = hist / hist.sum()
    return gray, hist, hist_norm

def analyze_quality(hist_norm):
    shadows_mass = np.sum(hist_norm[:15])
    highlights_mass = np.sum(hist_norm[240:])
    pixels = np.arange(256)
    mean_brightness = np.sum(pixels * hist_norm.flatten())
    std_dev = np.sqrt(np.sum((pixels - mean_brightness)**2 * hist_norm.flatten()))

    diagnosis = []
    needs_fix = False
    fix_type = None

    if shadows_mass > 0.02 and mean_brightness < 60:
        diagnosis.append("Niedoswietlenie")
        needs_fix = True
        fix_type = "brighten"
    elif highlights_mass > 0.02 and mean_brightness > 195:
        diagnosis.append("Przeswietlenie")
        needs_fix = True
        fix_type = "darken"

    if std_dev < 35 and shadows_mass < 0.005 and highlights_mass < 0.005:
        diagnosis.append("Niski kontrast")
        needs_fix = True
        fix_type = "contrast"

    if not diagnosis:
        return "Ekspozycja poprawna", False, None
    
    return ", ".join(diagnosis), needs_fix, fix_type

def fix_image_quality(image, fix_type):
    img_fixed = image.copy()
    if fix_type == "contrast":
        if len(img_fixed.shape) == 3:
            lab = cv2.cvtColor(img_fixed, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl,a,b))
            img_fixed = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            img_fixed = clahe.apply(img_fixed)
    elif fix_type == "brighten":
        gamma = 0.6
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        img_fixed = cv2.LUT(img_fixed, table)
    elif fix_type == "darken":
        gamma = 1.5
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        img_fixed = cv2.LUT(img_fixed, table)
    return img_fixed

def plot_results(original, fixed, orig_hist, r_hist, g_hist, b_hist, diagnosis):
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 3, 1)
    plt.imshow(original, cmap='gray' if len(original.shape)==2 else None)
    plt.title("Oryginalne")
    plt.axis('off')
    plt.subplot(2, 3, 2)
    plt.title(f"Histogram\n{diagnosis}", fontsize=9)
    plt.plot(orig_hist, color='black')
    plt.xlim([0, 256])
    plt.fill_between(range(256), orig_hist.flatten(), color='gray', alpha=0.3)
    plt.subplot(2, 3, 3)
    plt.title("Histogramy RGB")
    if r_hist is not None:
        plt.plot(r_hist, color='red', alpha=0.6)
        plt.plot(g_hist, color='green', alpha=0.6)
        plt.plot(b_hist, color='blue', alpha=0.6)
    plt.xlim([0, 256])

    if fixed is not None:
        plt.subplot(2, 3, 4)
        plt.imshow(fixed, cmap='gray' if len(fixed.shape)==2 else None)
        plt.title("Naprawione")
        plt.axis('off')
        if len(fixed.shape) == 3:
            gray_fixed = cv2.cvtColor(fixed, cv2.COLOR_RGB2GRAY)
        else:
            gray_fixed = fixed
        hist_fixed = cv2.calcHist([gray_fixed], [0], None, [256], [0, 256])
        plt.subplot(2, 3, 5)
        plt.title("Histogram po korekcie")
        plt.plot(hist_fixed, color='black')
        plt.xlim([0, 256])
        plt.fill_between(range(256), hist_fixed.flatten(), color='gray', alpha=0.3)
    plt.tight_layout()
    plt.show()

url = "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c8/Taj_Mahal_in_March_2004.jpg/800px-Taj_Mahal_in_March_2004.jpg"
img = load_image_from_url(url)

if img is not None:
    if len(img.shape) == 3:
        r_hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        g_hist = cv2.calcHist([img], [1], None, [256], [0, 256])
        b_hist = cv2.calcHist([img], [2], None, [256], [0, 256])
    else:
        r_hist, g_hist, b_hist = None, None, None

    gray, gray_hist, hist_norm = calculate_histogram_stats(img)
    diagnosis, needs_fix, fix_type = analyze_quality(hist_norm)

    print(f"DIAGNOZA: {diagnosis}")

    img_fixed = None
    if needs_fix:
        print(f"Naprawa: {fix_type}...")
        img_fixed = fix_image_quality(img, fix_type)
    else:
        print("Zdjecie poprawne.")

    if img_fixed is not None:
        cv2.imwrite("naprawione_zdjecie.jpg", cv2.cvtColor(img_fixed, cv2.COLOR_RGB2BGR))
        print("Zapisano plik: naprawione_zdjecie.jpg")

    plot_results(img, img_fixed, gray_hist, r_hist, g_hist, b_hist, diagnosis)

else:
    print("Blad pobierania.")

input("\nNacisnij Enter, aby zakonczyc...")