# Fashion Deep Learning Recommendation System

A fashion product recommendation system powered by **ResNet50** deep feature extraction and **K-Nearest Neighbors**, with a Streamlit web application for interactive image-based recommendations. Also deployed on Hugging Face Spaces.

---

## English

### About

This project builds a complete fashion product recommendation system using deep learning. A pre-trained **ResNet50** model (ImageNet weights) extracts rich visual feature vectors from product images, and a **K-Nearest Neighbors** algorithm finds the most visually similar products. Users upload a fashion image via a Streamlit web app and instantly receive 5 similar product recommendations.

**Live Demo:** [Hugging Face Spaces — MMertSoftware/fashion-recommender](https://huggingface.co/spaces/MMertSoftware/fashion-recommender)

### Features

- Deep feature extraction with pre-trained ResNet50 (no fine-tuning required)
- K-Nearest Neighbors (k=5) similarity search using Euclidean distance
- Streamlit web app for image upload and recommendation display
- Pre-computed feature vectors for fast inference
- Deployed on Hugging Face Spaces for public access

### Dataset

The project uses the **Fashion Product Images Dataset** (Myntra-style dataset):

| File | Description |
|---|---|
| `styles.csv` | Full product metadata (4.2 MB) |
| `filtered_styles.csv` | Cleaned/filtered product subset (97 KB) |
| `image_features.npy` | Pre-computed ResNet50 feature vectors (2 MB) |
| `Images_features.pkl` | Pickled image features |

> **Note:** The raw image dataset (~88,000+ images, 281 MB) is excluded from this repo via `.gitignore`. Images are not required to run the Streamlit app — pre-computed features are used instead.

### Model Architecture / Tech Stack

**Pipeline:**
```
Product Image (224×224 RGB)
→ ResNet50 (pre-trained, ImageNet weights, GlobalMaxPool2D output)
→ Feature Vector (2048-dim)
→ NearestNeighbors (k=5, Euclidean distance)
→ Top-5 Similar Products
```

**Tech Stack:**
- **Deep Learning:** TensorFlow/Keras — ResNet50
- **Recommendation:** scikit-learn — NearestNeighbors
- **Web App:** Streamlit
- **Image Processing:** PIL (Pillow), NumPy
- **Serialization:** Pickle, NumPy (.npy)

### Results / Performance

- Recommendation is based on visual feature similarity — no user history required
- Pre-computed features enable real-time (<1s) inference
- Effective for cross-category fashion discovery

### How to Run

**1. Clone the repository**
```bash
git clone https://github.com/MMertAvc/fashion-deep-learning-recommender.git
cd fashion-deep-learning-recommender
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Launch the Streamlit app**
```bash
streamlit run app.py
```

Upload any fashion product image and receive 5 visually similar recommendations instantly.

> Pre-computed features (`image_features.npy`, `Images_features.pkl`, `model/`) are included in the repo — no need to re-run the training notebook.

### Requirements

```
streamlit
tensorflow
scikit-learn
pillow
numpy
protobuf<4
```

### Project Structure

```
├── app.py                          # Streamlit web application
├── Fashion_Recommerder_Model.ipynb # Feature extraction & training notebook
├── image_features.npy              # Pre-computed image features
├── Images_features.pkl             # Pickled image features
├── filtered_styles.csv             # Product metadata (filtered)
├── styles.csv                      # Full product metadata
├── model/
│   ├── embeddings.npy              # Model embeddings
│   └── filenames.pkl               # Image filenames
├── .streamlit/
│   └── config.toml                 # Streamlit configuration
├── hugging face link.txt           # Deployment link
├── requirements.txt
└── README.md
```

> **Excluded from repo (via .gitignore):** `images/`, `imagesfull/`, `images.zip`, `model/images/`, `uploads/`, `upload_dir/`

---

## Türkçe

### Hakkında

Bu proje, derin öğrenme kullanarak eksiksiz bir moda ürünü öneri sistemi oluşturur. Önceden eğitilmiş bir **ResNet50** modeli (ImageNet ağırlıkları), ürün görüntülerinden zengin görsel özellik vektörleri çıkarır ve bir **K-En Yakın Komşu** algoritması görsel olarak en benzer ürünleri bulur. Kullanıcılar, Streamlit web uygulaması aracılığıyla bir moda görüntüsü yükler ve anında 5 benzer ürün önerisi alır.

**Canlı Demo:** [Hugging Face Spaces — MMertSoftware/fashion-recommender](https://huggingface.co/spaces/MMertSoftware/fashion-recommender)

### Özellikler

- Önceden eğitilmiş ResNet50 ile derin özellik çıkarma (ince ayar gerekmez)
- Öklid mesafesi kullanan K-En Yakın Komşu (k=5) benzerlik araması
- Görüntü yükleme ve öneri gösterimi için Streamlit web uygulaması
- Hızlı çıkarım için önceden hesaplanmış özellik vektörleri
- Genel erişim için Hugging Face Spaces'e dağıtılmış

### Veri Seti

Proje **Fashion Product Images Dataset** (Myntra tarzı veri seti) kullanır:

| Dosya | Açıklama |
|---|---|
| `styles.csv` | Tam ürün meta verileri (4,2 MB) |
| `filtered_styles.csv` | Temizlenmiş/filtrelenmiş ürün alt kümesi (97 KB) |
| `image_features.npy` | Önceden hesaplanmış ResNet50 özellik vektörleri (2 MB) |
| `Images_features.pkl` | Pickle formatında görüntü özellikleri |

> **Not:** Ham görüntü veri seti (~88.000+ görüntü, 281 MB) `.gitignore` aracılığıyla bu repodan hariç tutulmuştur. Streamlit uygulamasını çalıştırmak için görüntüler gerekli değildir — önceden hesaplanmış özellikler kullanılır.

### Model Mimarisi / Teknoloji Yığını

**İşlem Hattı:**
```
Ürün Görüntüsü (224×224 RGB)
→ ResNet50 (önceden eğitilmiş, ImageNet ağırlıkları, GlobalMaxPool2D çıkışı)
→ Özellik Vektörü (2048 boyut)
→ NearestNeighbors (k=5, Öklid mesafesi)
→ En Benzer 5 Ürün
```

**Teknoloji Yığını:**
- **Derin Öğrenme:** TensorFlow/Keras — ResNet50
- **Öneri:** scikit-learn — NearestNeighbors
- **Web Uygulaması:** Streamlit
- **Görüntü İşleme:** PIL (Pillow), NumPy
- **Serileştirme:** Pickle, NumPy (.npy)

### Sonuçlar / Performans

- Öneri, görsel özellik benzerliğine dayanır — kullanıcı geçmişi gerekmez
- Önceden hesaplanmış özellikler gerçek zamanlı (<1 saniye) çıkarım sağlar
- Kategoriler arası moda keşfi için etkilidir

### Nasıl Çalıştırılır

**1. Repoyu klonlayın**
```bash
git clone https://github.com/MMertAvc/fashion-deep-learning-recommender.git
cd fashion-deep-learning-recommender
```

**2. Bağımlılıkları yükleyin**
```bash
pip install -r requirements.txt
```

**3. Streamlit uygulamasını başlatın**
```bash
streamlit run app.py
```

Herhangi bir moda ürünü görüntüsü yükleyin ve anında 5 görsel olarak benzer öneri alın.

> Önceden hesaplanmış özellikler (`image_features.npy`, `Images_features.pkl`, `model/`) repoda bulunmaktadır — eğitim notebook'unu yeniden çalıştırmanıza gerek yoktur.

### Gereksinimler

```
streamlit
tensorflow
scikit-learn
pillow
numpy
protobuf<4
```

### Proje Yapısı

```
├── app.py                          # Streamlit web uygulaması
├── Fashion_Recommerder_Model.ipynb # Özellik çıkarma ve eğitim notebook'u
├── image_features.npy              # Önceden hesaplanmış görüntü özellikleri
├── Images_features.pkl             # Pickle formatında görüntü özellikleri
├── filtered_styles.csv             # Ürün meta verileri (filtrelenmiş)
├── styles.csv                      # Tam ürün meta verileri
├── model/
│   ├── embeddings.npy              # Model embeddings
│   └── filenames.pkl               # Görüntü dosya adları
├── .streamlit/
│   └── config.toml                 # Streamlit yapılandırması
├── hugging face link.txt           # Dağıtım linki
├── requirements.txt
└── README.md
```

> **Repodan hariç tutulan (.gitignore ile):** `images/`, `imagesfull/`, `images.zip`, `model/images/`, `uploads/`, `upload_dir/`
