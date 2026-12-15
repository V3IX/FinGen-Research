path is time series of log daily returns of one asset - either from history, or generated ones
the path will be time series, consisting of daily returns
lenght will depend on run

path is split on fit and score parts - both can be generated, or mixed
fit part is used to train strategies
score path is used to check them after training - score part is always the real score part

split is decided by data rule ([[CPCV]], [[GARCH]], etc) - if its not, each data gneration method gets its own split per run

input: seed, setting, 
output: M paths

rules:
generators are fitted on training data only
score part never contains fit data
same seed gives same paths

Exmples
Score part = the last part of the training data (real), the same for every method.
- plain history: fit = training data before the cut; score = after the cut; M = 1
- CPCV: each split is one path; fit = the N−k train groups (purged, embargoed); score = the k test groups; M = C(N,k)
- bootstrap: fit = resampled blocks of the real fit part; score = the real score part
- generators (GARCH, regime switching, jump diffusion, GAN): generator is fitted on the real fit part; each generated series is one fit part; score = the real score part

## Augmentation
A method's fit parts = the real fit part + G generated fit parts; θ̂_k is fitted jointly on all of them, equal weights.
Open: G (10 / 100 / 1000)? With equal weights the real history counts 1/(G+1).