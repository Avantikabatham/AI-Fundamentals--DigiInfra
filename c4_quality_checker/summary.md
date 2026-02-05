# One-page summary: Annotation QA on synthetic dataset


Findings:
* Average boundary confidence: 0.879
* Average small regions per image: 0.67
* Average color-bleed confidence: 0.942

Recommendations:
* Re-annotate images with low boundary confidence (look for jagged boundaries and misaligned masks).
* Remove tiny islands or mark them as ignored if they are annotation artifacts.
* Check mask boundaries against image gradients to reduce color bleed errors.