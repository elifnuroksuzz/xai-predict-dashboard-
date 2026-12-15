# xai-predict-dashboard

Bir modelin tahminini ve o tahmini hangi özelliklerin ne kadar ittiğini aynı ekranda gösteren küçük bir full-stack uygulama. Backend FastAPI, frontend derleme adımı gerektirmeyen düz HTML, CSS ve JavaScript.

Kaydırıcılarla bir hastanın değerlerini değiştirirsin; panel iyi huylu olma olasılığını ve her özelliğin log-odds'a katkısını anında günceller.

![Açıklamalı Tahmin Paneli ekran görüntüsü](docs/screenshot.png)

## Nasıl çalışıyor

- Model, meme kanseri veri setinin 6 özelliği üzerinde eğitilmiş bir lojistik regresyon.
- Doğrusal bir log-odds modelinde, referans olarak eğitim ortalaması alındığında, i. özelliğin Shapley değeri kapalı formdadır: `φ_i = w_i · z_i` (z standartlaştırılmış değer).
- Bu yüzden açıklama yaklaşık değil, tam: `taban değer + Σ φ_i = log-odds`. Testler bu eşitliği doğruluyor.

## API

| Uç nokta | Açıklama |
|---|---|
| `GET /api/health` | Durum ve eğitim doğruluğu |
| `GET /api/features` | Özellik adları, en küçük, en büyük ve ortalama değerler |
| `POST /api/predict` | `{"values": [...]}` alır; olasılık, etiket, taban değer ve özellik katkılarını döner |

## Çalıştırma

```bash
pip install -r requirements.txt
uvicorn backend.app:app --reload
```

Tarayıcıda `http://127.0.0.1:8000` adresini aç.

## Test

```bash
pip install -r requirements-dev.txt
pytest -q
```

Testler; katkıların log-odds'a tam toplandığını, olasılığın scikit-learn çıktısıyla aynı olduğunu, hatalı girdinin 422 ile reddedildiğini ve frontend dosyalarının sunulduğunu kontrol ediyor.

## Yapı

```
backend/
  model.py   model eğitimi ve kapalı form açıklama
  app.py     FastAPI uç noktaları ve statik dosyalar
frontend/
  index.html, style.css, app.js
tests/
  test_api.py
```

## Not

Bu bir eğitim ve gösterim projesidir, tıbbi karar aracı değildir.
