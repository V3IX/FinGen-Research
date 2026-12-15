path is time series of log daily returns of one asset - either from history, or generated ones
the path will be time series, consisting of daily returns
lenght will depend on run

path will be separated onto

split is decided by data rule ([[CPCV]], [[GARCH]], etc) - if its not, each data gneration method gets its own split per run

input: seed, setting, 
output: M paths

rules:
generators are fitted on train data only
validation never contains train data
same seed gives same paths

Exmples
Validation = the real validation data, the same for every method.
- plain history: train = the real train data; validation = the real validation data; M = 1
- CPCV: each split is one path; train = the N−k CPCV train groups (purged, embargoed); validation = the k CPCV test groups; M = C(N,k)
- bootstrap: train = resampled blocks of the real train data; validation = the real validation data
- generators (GARCH, regime switching, jump diffusion, GAN): generator is fitted on the real train data; each generated series is one train part; validation = the real validation data

## Augmentation
A method's train parts = the real train data + G generated train parts; θ̂_k is fitted jointly on all of them, equal weights.
Open: G (10 / 100 / 1000)? With equal weights the real history counts 1/(G+1).