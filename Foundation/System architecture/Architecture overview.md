**Proposed outline:**

Implements [[Problem overview]]. Each component below takes → returns.
**Components,** in the order a run uses them:

|Component|Takes|Returns|
|---|---|---|
|Splitter|market returns + run settings|real fit part, score_real, held-out data|
|Data method ([[Path]])|real fit part + seed + settings|M fit series; fit_1 = real fit part|
|Strategy|parameters + returns|a position per day|
|Simulator|positions + returns|strategy returns (next-day execution, fixed cost)|
|R|strategy returns|one number (version 1: Sharpe after costs)|
|Fitter|strategy type + M fit series|θ̂_k (grid search, highest average R)|
|Scorer|θ̂_k + score_real|score_k|
|Rule|score_1 … score_K|k̂|
|Evaluator|k̂ with θ̂_{k̂} + held-out data|quality|
|Run loop|list of runs|quality per data method per run|
