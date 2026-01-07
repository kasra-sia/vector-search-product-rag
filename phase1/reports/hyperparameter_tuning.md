# Hyperparameter Tuning (Stage 7)

- device: `mps`

- metric: `cosine`

- eval_queries: 5000

- objective: `mrr` @k=10

- trials: 25


## Search Space

- top_k: [5, 50]

- alpha: [0.1, 0.9] (recorded)


## Best Params

```json
{
  "top_k": 50,
  "alpha": 0.36531318053598805
}
```

- best_value: 0.009954


## Outputs

- trials: `artifacts/tuning_trials.json`

- best_params: `artifacts/best_params.json`

- convergence_plot: `reports/tuning_convergence.png`

- best_so_far_plot: `reports/tuning_best_so_far.png`
