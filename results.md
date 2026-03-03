# PL-MTEB Embedding Experiment: Task Prefixes Impact

Results from comparing embedding models with and without task-specific prefixes across multiple MTEB tasks.

## Model: EmbGemma

### Retrieval (Asymmetry: HIGH)

| Condition | MRR | Recall@10 | NDCG@10 |
|-----------|-----|-----------|---------|
| Correct Prefix | 0.6511 | 0.8318 | 0.6894 |
| No Prefix | 0.6145 | 0.8141 | 0.6588 |
| Wrong Prefix | 0.6207 | 0.8231 | 0.6643 |

### Classification (Asymmetry: MEDIUM)

| Condition | Accuracy |
|-----------|----------|
| Correct Prefix | 0.6471 |
| No Prefix | 0.6342 |

### STS (Asymmetry: LOW)

| Condition | Spearman | Pearson |
|-----------|----------|---------|
| Correct Prefix | 0.7298 | 0.7625 |
| No Prefix | 0.6567 | 0.7077 |

### Clustering (Asymmetry: LOW)

| Condition | V-Measure | ARI | Silhouette |
|-----------|-----------|-----|------------|
| Correct Prefix | 0.3941 | 0.2491 | 0.0433 |
| No Prefix | 0.3130 | 0.2463 | 0.0159 |

## Model: E5-large

### Retrieval (Asymmetry: HIGH)

| Condition | MRR | Recall@10 | NDCG@10 |
|-----------|-----|-----------|---------|
| Correct Prefix | 0.6249 | 0.7821 | 0.6566 |
| No Prefix | 0.6301 | 0.7814 | 0.6592 |
| Wrong Prefix | 0.6079 | 0.7936 | 0.6462 |

### Classification (Asymmetry: MEDIUM)

| Condition | Accuracy |
|-----------|----------|
| Correct Prefix | 0.6600 |
| No Prefix | 0.6481 |

### STS (Asymmetry: LOW)

| Condition | Spearman | Pearson |
|-----------|----------|---------|
| Correct Prefix | 0.7506 | 0.7973 |
| No Prefix | 0.7485 | 0.7877 |

### Clustering (Asymmetry: LOW)

| Condition | V-Measure | ARI | Silhouette |
|-----------|-----------|-----|------------|
| Correct Prefix | 0.4571 | 0.3716 | 0.0214 |
| No Prefix | 0.4375 | 0.3580 | 0.0162 |

## Summary

Key findings:

**EmbGemma:**
- Retrieval (HIGH asymmetry): +4.7% improvement with prefixes
- Classification (MEDIUM asymmetry): +2.0% improvement with prefixes
- STS (LOW asymmetry): +11.1% improvement with prefixes
- Clustering (LOW asymmetry): +25.9% improvement with prefixes

**E5-large:**
- Retrieval (HIGH asymmetry): -0.4% improvement with prefixes
- Classification (MEDIUM asymmetry): +1.8% improvement with prefixes
- STS (LOW asymmetry): +0.3% improvement with prefixes
- Clustering (LOW asymmetry): +4.5% improvement with prefixes

Conclusion: Largest prefix gains in Clustering (+15.2% avg), smallest in Classification (+1.9% avg). Pattern depends on model architecture, not task asymmetry.