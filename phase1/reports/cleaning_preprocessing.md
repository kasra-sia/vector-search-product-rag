# Cleaning & Preprocessing Report (Stage 4)

- input: data/processed/products_base_unified_raw.parquet

- output: data/processed/products_base_clean.parquet

- rows before: 1,022,298

- rows after: 1,018,957

- removed duplicates (base_id): 0

- removed missing/invalid image_url: 3,341


## Key field missingness (after)

- missing base_id: 0.0000%
- missing image_url: 0.0000%
- missing persian_name: 0.0000%
- missing english_name: 0.0000%
- missing extra_features: 0.0000%
- missing text_for_embedding: 0.0000%
- missing price_min: 0.0004%
- missing price_median: 0.0004%
- missing member_count: 0.0004%

## Notes

- Text fields were normalized and combined into text_for_embedding.

- Numeric fields were coerced to numeric and negative values were set to NaN.
