# Retrieval Models (Stage 6)

- device: `mps`

- metric: `cosine`

- top_k: 50


## Text Only

- query: `فرش فیروزه ای`

- returned: 50


## Image Only

- query_image_path: `demo/query_image.jpg`

- returned: 50


## Multimodal (Text+Image)

- fusion: `concat`

- mm_dim: 896

- mm_count: 99561

- returned: 50
