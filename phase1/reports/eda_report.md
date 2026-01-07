# EDA Report (Stage 3)

## 1) Base Products Overview

- rows (base_products): 1,022,298

- unique random_key: 1,022,298

- missing persian_name: 0.00%

- missing english_name: 0.00%

- missing image_url: 0.33%

- missing extra_features: 0.00%

- missing category_id: 0.00%

- missing brand_id: 0.00%


## 2) Members Overview + Price Checks

- rows (members): 1,948,665

- missing random_key: 0.00%

- missing base_random_key: 0.00%

- missing shop_id: 0.00%

- missing price: 0.00%

- unique member random_key: 1,948,665

- unique base_random_key in members: 1,022,294

- price numeric coverage: 100.00%

- zero price share: 0.0001%

- price quantiles:

  - q0.01: 18544.6000

  - q0.50: 1700000.0000

  - q0.95: 32000000.0000

  - q0.99: 95000000.0000


## 3) Unified Product Base Table (from Stage 2)

- rows (unified): 1,022,298

- cols (unified): 15

- unique base_id: 1,022,298


- Missingness plot: missingness_key_fields.png

- Plot: price_min_hist.png

- Plot: member_count_hist.png


## 4) Category / Brand Frequency (Imbalance)

- Plot: top_categories.png

- Top 10 categories:

category_title
تابلو و مجسمه                   38588
فرش ماشینی                      28800
رومیزی و پرده                   20799
انواع پارچه                     18898
روتختی، لحاف و سرویس خواب       18208
ماگ                             18182
اشیاء قدیمی و کلکسیونی          14894
ساعت دیواری٬ رومیزی و تزئینی    14776
لوازم یدکی آشپزخانه             14312
پارچ و لیوان                    14026


- Plot: top_brands.png

- Top 10 brands:

brand_title
شناسایی نشده / Not Detected     844871
ایکیا / Ikea                     10245
یونیک / Unique                    6396
کاراجا / KARACA                   3524
بوش / Bosch                       3459
چینی زرین ایران / Zarin Iran      3071
پاشاباغچه / Pasabahce             2876
لیمون / limon                     2735
سامسونگ / Samsung                 2630
فرشینه / farshine                 2459



## 5) Simple Consistency Checks

- image_url starting with http: 99.67%

- share(price_min > price_median): 0.0000%


## 6) Logs Overview (Search -> View -> Final Click)

- searches rows: 588,347

- missing query: 0.00%

- Note: result_base_product_rks column exists (candidate list per search).

- base_views rows: 199,916

- final_clicks rows: 17,371


## 7) Subset Guidance (Only If Needed)

- If running embeddings over the full dataset is too heavy, choose a subset based on EDA (e.g., top categories/brands).

- Example top 5 categories: ['تابلو و مجسمه', 'فرش ماشینی', 'رومیزی و پرده', 'انواع پارچه', 'روتختی، لحاف و سرویس خواب']

- Example top 5 brands: ['شناسایی نشده / Not Detected', 'ایکیا / Ikea', 'یونیک / Unique', 'کاراجا / KARACA', 'بوش / Bosch']
