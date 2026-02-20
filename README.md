# Fraud Detection System
### End-to-End ML Pipeline on Synthetic Transaction Data

---

## Overview

This project implements a complete fraud detection system across 7 parts as required by the technical assessment. The pipeline covers synthetic data generation, realistic fraud pattern injection, feature engineering, model training, evaluation, explainability, and a production system design.

---

## Approach Summary

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Data | Synthetic (12,000 txns) | Privacy-safe, controlled fraud patterns |
| Fraud Rate | 2.93% | Mirrors real-world imbalance (1–5%) |
| Split Strategy | Temporal (train: Jan–Sep, test: Oct–Dec) | Prevents data leakage |
| Model | Gradient Boosting Classifier | Handles mixed types, imbalance-robust, interpretable |
| Imbalance | Threshold tuning (F1-optimal) | More flexible than SMOTE for deployment |
| Explainability | MDI + Permutation Importance + Rule-based | Production-friendly, no black box |

---

## Fraud Patterns Injected

### 1. Velocity Attack
**What:** 3–4 rapid transactions from the same user within a 10-minute window.  
**Why realistic:** Stolen card credentials are tested by bots before use. Skimmed cards are exploited immediately before the victim notices.

### 2. Amount Spike
**What:** A single transaction 8–20× the user's historical average amount.  
**Why realistic:** Fraudsters maximise the stolen value in a single hit before the card is blocked by the issuer or the victim.

### 3. Location Anomaly
**What:** Transaction location changes to a foreign city (London, Dubai, Singapore, etc.) while the user's home city is in India.  
**Why realistic:** Card-Not-Present (CNP) fraud or account takeover from overseas — the attacker's IP/location differs from the cardholder's usual geography.

### 4. Merchant Abuse
**What:** 3 consecutive transactions to the same high-value merchant (Travel / Electronics) within 8 hours, each ₹5,000–₹15,000.  
**Why realistic:** Fraudsters drain accounts on gift cards, flight bookings, or electronics that are easily resold. Repeated same-merchant hits are a well-known fraud signal.

### 5. Shared Device
**What:** The same `device_id` is linked to transactions from two or more different user accounts.  
**Why realistic:** Synthetic identity fraud (mule accounts) often involves multiple fake personas operating from a single device. Device fingerprint sharing is a strong collusion signal.

---

## Feature Engineering (17 Features)

| Feature | Type | Purpose |
|---------|------|---------|
| `amount` | Raw | Base transaction value |
| `amt_zscore` | Behavioural | Deviation from user's own historical average (catches spikes) |
| `user_mean_amt` | User stat | Baseline spending level |
| `txn_count_1h` | Velocity | Transactions in last 1 hour (velocity attack signal) |
| `txn_count_24h` | Velocity | Transactions in last 24 hours |
| `seconds_since_last` | Velocity | Time gap since previous transaction |
| `hour` | Temporal | Hour of day |
| `is_night` | Temporal | 1 if transaction between 11pm–6am |
| `day_of_week` | Temporal | Day of week |
| `is_weekend` | Temporal | 1 if Saturday or Sunday |
| `location_mismatch` | Geo | 1 if transaction city ≠ home city |
| `is_foreign_location` | Geo | 1 if city is overseas |
| `merchant_fraud_rate` | Merchant | Historical fraud rate at the merchant |
| `high_risk_category` | Merchant | 1 if Travel or Electronics |
| `device_user_count` | Network | Number of distinct users on same device |
| `shared_device` | Network | 1 if device used by >1 users |
| `payment_method_enc` | Payment | Ordinal risk encoding of payment type |

---

## Model Choice Rationale

**Gradient Boosting Classifier** (sklearn, equivalent to XGBoost) was chosen because:

1. **Imbalance handling:** Boosting naturally up-weights misclassified (minority) samples through sequential tree learning — no need for oversampling.
2. **Mixed features:** Handles numerical and ordinal features without scaling. No preprocessing pipeline needed.
3. **No overfitting risk from defaults:** `min_samples_leaf=20` and `subsample=0.8` prevent overfitting on the small fraud class.
4. **Interpretability:** Native feature importance; compatible with permutation importance for production monitoring.
5. **Latency:** Inference is microseconds — suitable for real-time scoring (< 200ms target).

**Alternatives considered:**
- *Random Forest*: Slightly less powerful on imbalanced data; GBM superior.
- *Isolation Forest*: Unsupervised — loses the labelled fraud signal entirely.
- *LSTM*: Better for long-sequence modelling but overkill for this feature set; better as a future enhancement.

---

## Evaluation Results

| Metric | Value |
|--------|-------|
| **Precision** | 0.9846 |
| **Recall** | 0.8533 |
| **F1-Score** | 0.9143 |
| **ROC-AUC** | 0.9747 |
| **Decision Threshold** | 0.60 (F1-optimal) |

### Metric Trade-offs
- **Precision 98.5%:** Nearly all flagged transactions are genuinely fraudulent — very low friction for legitimate customers.
- **Recall 85.3%:** 85% of all fraud is caught. ~15% slips through — acceptable for a first layer; manual review and real-time monitoring can catch the remainder.
- **Threshold:** Set at 0.60 to maximise F1. Lowering to 0.30 boosts recall to ~95% but increases false positives. This is a business decision based on the cost of missed fraud vs. customer friction.

### Why the model is useful in practice
- **ROC-AUC of 0.97** means the model discriminates fraud from legitimate transactions with very high confidence.
- At threshold 0.60, only 1 legitimate transaction is blocked for every 64 fraudulent ones flagged — a 64:1 signal-to-noise ratio.
- The rule-based explanation layer means every flagged transaction comes with a human-readable reason, enabling fast analyst review.

---

## Explainability

### Top Features (by MDI Importance)
1. `amt_zscore` — 32.5%: Amount deviation is the strongest individual signal.
2. `seconds_since_last` — 32.1%: Very short gaps indicate velocity/burst attacks.
3. `is_foreign_location` — 12.1%: Overseas location is a near-perfect fraud indicator.
4. `user_mean_amt` + `amount` — 19.5%: Raw amounts matter in context of user baseline.
5. `merchant_fraud_rate` — 3.0%: Prior fraud at a merchant elevates suspicion.

### Sample Explanations
> "Transaction T0011233 flagged as FRAUD (score=1.00): Amount ₹21,573 is 4.8σ above the user's average — highly anomalous spending."

> "Transaction T0010987 flagged as FRAUD (score=0.99): Amount 4.6σ above average AND device shared by multiple user accounts — strong collusion signal."

---

## System Design

### Production Flow
```
Payment Gateway → Kafka → Feature Service (Redis cache) → ML Model (FastAPI) → Decision
```

### Batch vs Real-Time
- **Real-time:** Velocity and behavioural features are pre-computed per user in Redis and updated on each event. Model inference at < 200ms.
- **Batch:** Nightly retraining, merchant risk score updates, retrospective flagging.

### False Positive Handling
1. **Tiered response:** Score ≥ 0.8 → auto-block; 0.6–0.8 → step-up auth (OTP); < 0.6 → allow.
2. **"Was this you?" push notification:** Customer confirms or denies → label fed back to training pipeline.
3. **Analyst review queue:** High-value blocked transactions reviewed within 30 minutes.
4. **Monthly threshold recalibration** based on cost-benefit analysis.

---

## Key Findings

- Amount deviation from personal baseline (`amt_zscore`) is the single most powerful fraud signal.
- Transaction velocity (time gap < 2 minutes between transactions) almost perfectly identifies velocity attacks.
- Foreign location alone is a near-deterministic fraud indicator in this dataset.
- Shared devices across users provide a strong synthetic-identity fraud signal even without graph analysis.

---

## Limitations

- **Synthetic data:** Injected fraud patterns are cleaner and more separable than adversarially evolved real-world fraud.
- **`merchant_fraud_rate` leakage:** Computed on full dataset. In production, this must be a lagged/historical feature.
- **No sequential modelling:** LSTM/Transformer on per-user transaction sequences would improve recall on gradual account-takeover fraud.
- **No graph features:** Device/merchant sharing networks captured only at 1-hop; GNN would model multi-hop collusion.

---

## Future Improvements

1. **Graph Neural Network** on user–merchant–device bipartite graph for collusion ring detection.
2. **LSTM/Transformer** on per-user transaction sequences for drift-based account takeover.
3. **Cost-sensitive learning** with a fraud/review cost matrix instead of F1-optimal threshold.
4. **Online learning** to adapt to new fraud tactics in near real-time.
5. **Ensemble scoring:** GBM score + Isolation Forest anomaly score + graph centrality → stacked meta-learner.
6. **SHAP integration** (once XGBoost is available) for individual prediction waterfall charts.

---

## Output Files

| File | Description |
|------|-------------|
| `fraud_detection.py` | Complete source code |
| `fraud_detection_output/synthetic_transactions.csv` | Generated dataset (12,000 rows) |
| `fraud_detection_output/evaluation_dashboard.png` | ROC, PR, confusion matrix, score distribution |
| `fraud_detection_output/feature_importance.png` | MDI + permutation importance charts |
| `fraud_detection_output/feature_importance.csv` | Feature importance scores |
| `fraud_detection_output/results_summary.csv` | Key metrics |
| `README.md` | This document |

---

## How to Run

```bash
# Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn

# Run full pipeline
python3 fraud_detection.py
```

All outputs are saved to `fraud_detection_output/`.
