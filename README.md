## Multinomial Log Regression
In this problem you will implement logistic regression in multiclass setting (specifically with 10 classes). We will use MNIST dataset for this problem.

Start by having a look at file [multinomial_log_regression.py](./multinomial_log_regression.py). You will have to implement `J_loss`, `L_loss`, `accuracy`, `train`, `main` functions. We recommend implementing them in this order, as `J_loss` and `L_loss` are used in the `train` function, which `main` is dependent on all other functions being implemented.

Note that `train` and `main` functions are not unit tested due to their complexity.

To run the problem do: `python homeworks/log_regression_multinomial/multinomial_log_regression.py` from the root directory of provided zip file, and then save and add the plots that you have created to your written submission. Also remember to report the training and testing accuracy for both loss functions.
