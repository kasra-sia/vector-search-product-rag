# Schema & Join Map (Stage 2)

## Notes

- Dataset is relational; you can work relationally or build a unified file and link tables.

- There are two product levels: Product Base and Product Member.

## Tables

### searches

- rows: 588347

- cols: 9

- columns (first 60):

  - id (object), missing=0.00%
  - uid (object), missing=0.00%
  - page (int64), missing=0.00%
  - session_id (object), missing=0.00%
  - timestamp (datetime64[ns, UTC]), missing=0.00%
  - query (object), missing=0.00%
  - result_base_product_rks (object), missing=0.00%
  - category_id (int64), missing=0.00%
  - category_brand_boosts (object), missing=0.00%

### views_base

- rows: 199916

- cols: 4

- columns (first 60):

  - id (object), missing=0.00%
  - search_id (object), missing=0.00%
  - base_product_rk (object), missing=0.00%
  - timestamp (datetime64[ns, UTC]), missing=0.00%

### click_final

- rows: 17371

- cols: 4

- columns (first 60):

  - id (object), missing=0.00%
  - shop_id (int64), missing=0.00%
  - base_view_id (object), missing=0.00%
  - timestamp (datetime64[ns, UTC]), missing=0.00%

### products_base

- rows: 1022298

- cols: 8

- columns (first 60):

  - image_url (object), missing=0.33%
  - random_key (object), missing=0.00%
  - category_id (int64), missing=0.00%
  - brand_id (int64), missing=0.00%
  - english_name (object), missing=0.00%
  - persian_name (object), missing=0.00%
  - extra_features (object), missing=0.00%
  - members (object), missing=0.00%

### members

- rows: 1948665

- cols: 4

- columns (first 60):

  - random_key (object), missing=0.00%
  - shop_id (int64), missing=0.00%
  - price (int64), missing=0.00%
  - base_random_key (object), missing=0.00%

### shops

- rows: 23342

- cols: 4

- columns (first 60):

  - id (int64), missing=0.00%
  - city_id (int64), missing=0.00%
  - score (float64), missing=0.00%
  - has_warranty (bool), missing=0.00%

### categories

- rows: 746

- cols: 3

- columns (first 60):

  - id (int64), missing=0.00%
  - title (object), missing=0.00%
  - parent_id (int64), missing=0.00%

### brands

- rows: 2025

- cols: 2

- columns (first 60):

  - id (int64), missing=0.00%
  - title (object), missing=0.00%

### cities

- rows: 651

- cols: 2

- columns (first 60):

  - id (int64), missing=0.00%
  - name (object), missing=0.00%


## Join Map

- members.base_random_key -> products_base.random_key
- views_base.search_id -> searches.id
- click_final.base_view_id -> views_base.id
- products_base.brand_id -> brands.id
- products_base.category_id -> categories.id
- shops.city_id -> cities.id
- categories.parent_id -> categories.id
