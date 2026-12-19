Implements [[Problem overview]]. Each component turned into code

from easiest to our

0. cut into train/validation (add real test data if needed)
1. do k times
2. chose k-strategy
3. train strategy on train split (sharpe)

---

1. choose data (generate/real)
2. cut into train/validation/test (add real test data if needed)
3. do k times
	1. chose k-strategy
	2. train strategy on train split (sharpe)
	3. check against overfitting on validation set (score)
4. of all k strategies scores (validation), chose one that scores best

---

1. start run (one market, one time window, one seed)
	1. cut real data into train/validation/test (validation and test always real)
	2. for each data method (plain history, generators):
		1. prep train series from real train only (real + generated)
		2. do k times
			1. chose k-strategy
			2. train strategy on all train series (sharpe)
			3. score it on validation set (used to choose)
		3. of all k strategies scores (validation), chose one that scores best 
		4. calculate its quality by testing it on unseen test data
	3. calculate $\Delta$ of run - quality of strategy performance on trained on generated data vs trained on real one (benchmark)
2. repeat runs over markets, time windows and seeds
3. we end with list of comparisons of strategies trained on generated data to strategies trained on real one

okej jak sie samemu nad czyms pomysli to jest super uczucie


1. jak generowac rozne strategie sensowne
