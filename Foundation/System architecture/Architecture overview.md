Implements [[Problem overview]]. Each component turned into code

from easiest to our

0. cut into train/validation/test (add real test data if needed)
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

1. start run (prep multiple data from generators, and real one)
	1. choose data (generate/real)
	2. cut into train/validation/test (add real test data if needed)
	3. do k times
		1. chose k-strategy
		2. train strategy on train split (sharpe)
		3. check against overfitting on validation set (score)
	4. of all k strategies scores (validation), chose one that scores best 
	5. calculate its quality by testing it on unseen test data
	6. calculate $\Delta$ of run - quality of strategy performance on trained on generated data vs trained on real one (benchmark)
2. we end with list of comparisons of strategies trained on generated data to strategies trained on real one

okej jak sie samemu nad czyms pomysli to jest super uczucie