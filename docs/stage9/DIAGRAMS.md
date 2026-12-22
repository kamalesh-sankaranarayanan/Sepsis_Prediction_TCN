# System diagrams

## Overall architecture

```mermaid
flowchart LR
  A[PhysioNet ICU PSV files] --> B[Patient-level split manifest]
  B --> C[Training-only means and scales]
  C --> D[Missingness-aware preprocessing]
  D --> E[120-channel sequences]
  E --> F[E1 causal TCN]
  F --> G[Hourly scores]
  G --> H[Validation-selected threshold]
  H --> I[Dashboard timeline and explanation]
```

## Preprocessing pipeline

```mermaid
flowchart TD
  A[Raw hourly row] --> B[Numeric coercion]
  B --> C[Original observation mask]
  B --> D[Forward fill within patient]
  D --> E[Leading gaps filled with training means]
  E --> F[Scale with training statistics]
  C --> G[Missingness channel]
  C --> H[Elapsed-time recurrence]
  F --> I[Concatenate 40 + 40 + 40]
  G --> I
  H --> I
```

## E1 model

```mermaid
flowchart LR
  A[Clinical 40] --> D[Concatenate 120 channels]
  B[Observation 40] --> D
  C[Elapsed time 40] --> D
  D --> E[Causal residual TCN: dilation 1]
  E --> F[Causal residual TCN: dilation 2]
  F --> G[Causal residual TCN: dilation 4]
  G --> H[Causal residual TCN: dilation 8]
  H --> I[Hourly logit]
```

## Training and inference

```mermaid
flowchart TD
  A[Train split] --> B[Fit preprocessing statistics]
  B --> C[Train E1 with masked BCE]
  C --> D[Select checkpoint and threshold on validation AP/F1]
  D --> E[Freeze configuration]
  E --> F[Parse uploaded patient]
  F --> G[Load verified checkpoint]
  G --> H[Score causal sequence]
  H --> I[Display score, threshold, availability, explanations]
```

## Dashboard workflow

```mermaid
flowchart LR
  A[Optional password gate] --> B[Upload CSV/PSV]
  B --> C[Validate schema and ICU hours]
  C --> D[Prepare exact saved representation]
  D --> E[Cached model inference]
  E --> F[Timeline and risk summary]
  E --> G[Explainability panels]
```
