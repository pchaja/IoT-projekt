<div align="center">

# 🛡️ IoT-projekt

**Analiza wykorzystania sztucznej inteligencji w detekcji anomalii w systemach IoT**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Anaconda](https://img.shields.io/badge/Anaconda-44A833?style=for-the-badge&logo=anaconda&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-11557C?style=for-the-badge)

*Politechnika Świętokrzyska · Wydział Elektrotechniki, Automatyki i Informatyki*  
*Bezpieczeństwo systemów IoT · Informatyka, 2ID24A*

[O projekcie](#-o-projekcie) • [Struktura](#-struktura-projektu) • [Uruchomienie](#-uruchomienie) • [Wyniki](#-podsumowanie-wyników) • [Autorzy](#-autorzy)

</div>

---

## 📖 O projekcie

Urządzenia IoT zbierają dane z czujników (temperatura, wilgotność, ruch, zużycie energii) i zwykle pracują bez nadzoru człowieka. Są małe, tanie i często słabo zabezpieczone, więc nietypowe odczyty trzeba wykrywać automatycznie.

**Cel:** sprawdzić, czy metody sztucznej inteligencji wykrywają anomalie lepiej niż zwykłe progi statystyczne i ile fałszywych alarmów za to płacą.

Pełne sprawozdanie końcowe znajduje się w pliku [RAPORT_KONCOWY.md](RAPORT_KONCOWY.md).

## 📁 Struktura projektu

```text
IoT-projekt/
├── main.py                  # Główny skrypt uruchamiający cały eksperyment
├── requirements.txt         # Zależności Pythona
├── src/
│   ├── data_generator.py    # Generator danych IoT + wstrzykiwanie 4 typów anomalii
│   ├── detectors.py         # Z-score, Naiwny Bayes, Random Forest, Sieć neuronowa
│   ├── evaluate.py          # Wyliczanie metryk i fałszywych alarmów
│   └── visualize.py         # Generowanie wykresów porównawczych
├── data/
│   └── iot_sensor_data.csv  # Wygenerowany zbiór danych (1920 odczytów)
└── results/
    ├── metrics_summary.csv  # Tabela porównawcza metod
    ├── per_type_recall.csv  # Wykrywalność wg typu anomalii
    └── *.png                # 4 wykresy podsumowujące
```

## 🚀 Uruchomienie

```bash
pip install -r requirements.txt
python main.py
```

Po uruchomieniu skrypt automatycznie wygeneruje dane w `data/`, przetestuje wszystkie 4 metody oraz zapisze tabele CSV i wykresy w `results/`.

## 📊 Podsumowanie wyników

| Metoda | Precision | Recall | F1-score | Fałszywe alarmy (FP) | FPR |
|---|---:|---:|---:|---:|---:|
| **Z-score (baseline)** | 0.3478 | 0.1212 | 0.1798 | 15 | 2.14% |
| **Naiwny Bayes** | 0.7321 | **0.6212** | **0.6721** | 15 | 2.14% |
| **Random Forest** | 0.9667 | 0.4394 | 0.6042 | **1** | **0.14%** |
| **Sieć neuronowa (MLP)** | **1.0000** | 0.3333 | 0.5000 | **0** | **0.00%** |

## 👥 Autorzy

- **Igor Brożyna**
- **Patryk Chaja** · [@pchaja](https://github.com/pchaja)
