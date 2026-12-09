"""Simulasi fuzzy Mamdani kematangan mangga + pembanding. Butuh: numpy."""
import numpy as np

NAMA = "M1 M2 M3 M4 M5 SM1 SM2 SM3 SM4 SM5 MT1 MT2 MT3 MT4 MT5".split()
HUE = np.array([78,82,75,80,73,65,62,58,55,60,48,43,40,35,45], float)
Y = np.array([0]*5 + [1]*5 + [2]*5)          # 0 mentah, 1 setengah, 2 matang
KELAS = ["Mentah", "Setengah matang", "Matang"]
Z = np.linspace(0, 100, 10001)

def naik(x, a, b):  return np.clip((x-a)/(b-a), 0, 1)
def turun(x, a, b): return np.clip((b-x)/(b-a), 0, 1)
def segi(x, a, b, c): return np.minimum(naik(x, a, b), turun(x, b, c))

def masukan(x, p):
    return (naik(x, p["h0"], p["h1"]),                 # Hijau -> Mentah
            segi(x, p["k0"], p["k1"], p["k2"]),        # Kuning kehijauan -> Setengah
            turun(x, p["o0"], p["o1"]))                # Kuning-oranye -> Matang

def keluaran(z, p):
    return (turun(z, 0, 35), segi(z, 20, 50, 80), naik(z, p["m0"], 100))

P = dict(h0=60, h1=80, k0=40, k1=55, k2=70, o0=30, o1=50, m0=65)

def mamdani(x, p=P):
    agg = np.max([np.minimum(w, mu) for w, mu in zip(masukan(x, p), keluaran(Z, p))], axis=0)
    z = (Z*agg).sum()/agg.sum()
    return z, int(np.argmax(keluaran(z, p)))

def sugeno(x):                                   # orde nol, konstanta 0/50/100
    w = np.array(masukan(x, P))
    z = w @ np.array([0, 50, 100]) / w.sum()
    return 0 if z < 25 else (1 if z < 75 else 2)

def maks_keanggotaan(x):                         # kelas dengan keanggotaan masukan tertinggi
    w = masukan(x, P)
    return int(np.argmax(w))

def knn_loo(i, k=3):
    idx = np.delete(np.arange(15), i)
    dekat = idx[np.argsort(np.abs(HUE[idx]-HUE[i]), kind="stable")[:k]]
    return int(np.bincount(Y[dekat], minlength=3).argmax())

def evaluasi(pred):
    cm = np.zeros((3, 3), int)
    for t, q in zip(Y, pred): cm[t, q] += 1
    prec = np.diag(cm)/np.maximum(cm.sum(0), 1)
    rec = np.diag(cm)/cm.sum(1)
    f1 = 2*prec*rec/np.maximum(prec+rec, 1e-12)
    return cm, prec, rec, f1, np.trace(cm)/15

if __name__ == "__main__":
    hasil = [mamdani(x) for x in HUE]
    for n, x, (z, c) in zip(NAMA, HUE, hasil):
        print(f"{n:4s} Hue={x:.0f} z*={z:.2f} {KELAS[c]}")
    metode = {"Mamdani": [c for _, c in hasil],
              "Sugeno": [sugeno(x) for x in HUE],
              "Keanggotaan maksimum": [maks_keanggotaan(x) for x in HUE],
              "k-NN (k=3, LOO)": [knn_loo(i) for i in range(15)]}
    for m, pred in metode.items():
        cm, pr, rc, f1, acc = evaluasi(pred)
        print(m, round(acc*100, 2), "macro P/R/F1", pr.mean().round(3), rc.mean().round(3), f1.mean().round(3))
        print(cm, pr.round(3), rc.round(3), f1.round(3))
    print("Sensitivitas")
    for key in P:
        for d in (-5, 5):
            q = dict(P); q[key] += d
            n = sum(mamdani(x, q)[1] == t for x, t in zip(HUE, Y))
            print(key, d, n)
