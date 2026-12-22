# Istanbul rent prediction

Predicts the monthly asking rent of an apartment in Istanbul from its district, size and room layout. The project covers the whole path: scraping listings, cleaning them, comparing regression models, and serving the result in a small Streamlit app.

## Data

- 1,000 rental listings scraped from Zingat.com with `requests` and BeautifulSoup ([`notebooks/01_scraping.ipynb`](notebooks/01_scraping.ipynb)).
- 738 rows remain after cleaning: malformed entries are dropped and listings above 110,000 TL are removed as outliers.
- The listing titles written by agents are not included in the published raw file.
- Prices are a single snapshot. Rents in Istanbul move quickly, so the absolute values are out of date; the modelling approach is the point of the repo.

## Method

- Features: net and gross area, room, living room and bathroom counts, studio flag, one-hot district, and derived ratios (net/gross ratio, net area per room, gross minus net area).
- Target: `log1p(price)`.
- One random split, 33% held out for testing (`random_state=42`).
- Models: TabPFN, Random Forest, XGBoost, CatBoost, and the average of the two best (TabPFN + CatBoost).

## Results

Scores on the held-out split, on the log scale:

| Model | R² | RMSE |
|---|---:|---:|
| Random Forest | 0.69 | 0.34 |
| XGBoost | 0.70 | 0.33 |
| CatBoost | 0.73 | 0.31 |
| TabPFN | 0.73 | 0.31 |
| **TabPFN + CatBoost average** | **0.741** | **0.306** |

![Model comparison](docs/model_comparison.png)

The dataset is small and comes from one split, so differences of a point or two between models should not be read as meaningful.

## Run it

App (uses the saved CatBoost model, no GPU needed):

```bash
pip install -r requirements.txt
streamlit run app.py
```

The versions are pinned for Python 3.10 or 3.11.

Notebooks:

```bash
pip install -r requirements-notebooks.txt
jupyter lab notebooks/
```

`02_modelling.ipynb` expects a CUDA GPU because of TabPFN. The scraper depends on Zingat's page structure at the time of collection and may need new selectors.

The app serves CatBoost alone, not the ensemble: the saved TabPFN model is about 46 MB and is left out of the repo. The price range shown in the app is a fixed ±0.2 band on the log scale, not a statistical prediction interval.

## Structure

```
app.py                     Streamlit app (Turkish / English)
data/raw/                  scraped listings, without titles
data/processed/            cleaned, model-ready table
models/catboost_model.pkl  trained model used by the app
notebooks/01_scraping.ipynb
notebooks/02_modelling.ipynb
```

## Stack

Python, pandas, BeautifulSoup, scikit-learn, CatBoost, XGBoost, TabPFN, Streamlit

## My role

Solo project: data collection, cleaning, modelling and the app.

---

## Türkçe özet

İstanbul'daki kiralık dairelerin aylık kirasını ilçe, metrekare ve oda bilgilerinden tahmin eden proje. 1.000 ilanı Zingat.com'dan kendim topladım, temizlik sonrası 738 ilanla dört modeli karşılaştırdım. En iyi sonuç TabPFN ve CatBoost ortalamasından geldi: ayrılan test kısmında, log ölçeğinde R² 0,741. Sonuç bir Streamlit arayüzüyle kullanılabiliyor.
