# Estimating hydrodynamic parameters from director field movies

As mentioned in the correction overview, we identified two key factors that led to inconsistent and unpredictable behavior.
To fix these issues, we made targeted changes to each contributing factor.
Below, I outline what these factors were, why they caused issues, and how we addressed them.

## Training is inconsistent: network architectures and training protocols collectively enhance stochastic behavior

### Problem

The parameter estimation model contained a CNN layer, an RNN layer, and an FCNN (dense) layer to estimate hydrodynamic parameters. 
The CNN was meant to process spatial structure, the RNN was meant to process temporal structure, and the FCNN used that information to estimate parameters.
The model itself contained over one million parameters, largely concentrated in the RNN.
The reason why the RNN was so wide was because it flattened the CNN output into one giant vector before processing.
By comparison, the CNN and FCNN layers were quite narrow and contained only a few hundred or so tunable weights.

Why did this cause problems?
In *The Principles of Deep Learning Theory*, Roberts, Yaida, and Hanin examined how neural network depth, width, and aspect ratio affect training and inference behavior. 
Excessively narrow or tall networks lead to strongly coupled neurons and sensitive dependence on network weight initialization.
As a result, such models can behave chaotically.
On the other hand, excessively wide networks can lead to uncoupled neurons that simply "memorize". 
They do not learn representations and may exhibit poor generalization performance.
Our original parameter estimation model coupled a narrow CNN to a very wide RNN. 
One thus expects our model to behave unpredictably due to the narrow CNN and perform poorly in general due to the wide RNN.

These problems of unpredictable behavior and overfitting may have been exacerbated by the training procedure. 
Without regularization such as weight decay, there was little barrier to the massive RNN overfitting.
An aggressive learning rate decay may also have enhanced initialization dependence, as it became more difficult to correct weights after the first few epochs. 

In `PlotLossCurves.ipynb`, I plotted the loss curves for 8 trials of models trained to estimate multiple parameters. There was significant variation in training performance across these trials. 
I found less variation in models trained to estimate a single parameter $\alpha$ (or more precisely, the ratio $\alpha / K$). I believe this is because $\alpha / K$ can be estimated solely from spatial fluctuations and does not require any consideration of dynamics. Because of this, the potential problems posed by the RNN layer might be bypassed.

### Solution

If the CNN is too small, then we need to make it bigger. 
To grow the CNN, I made it wider and used [ConvNext](https://arxiv.org/pdf/2201.03545)-style blocks. 
If the RNN is too big, then we need to make it smaller. 
To shrink the RNN, I applied it "convolutionally," i.e. equivalently to each spatial position.
Doing this means it no longer processes dynamics for a giant vector containing the entire input image, but instead analyzes the local temporal behavior near each pixel.
After these changes, the CNN and RNN have nearly equal numbers of weights, see `ArchitectureComparison.ipynb`. 
The entire network, implemented in `parameter_estimator_convnext.py` has shrunk in size by a factor of ~20.

If training a big network without regularization puts the model at risk of overfitting, then we need to add regularization. To do this, I switched from the `Adam` optimizer to the `AdamW` optimizer (AdamW is also recommended for use in the ConvNext paper). 
If an aggressive learning rate decay further enhances initialization dependence, then we need to make the learning rate shrink more slowly to allow parameters to continue to update in later epochs. To do this, I increased the learning rate exponential decay parameter.

I want to emphasize that these changes do not require a larger model with more parameters, or a completely different architecture altogether.
Rather, they allow the neural network parameters and training procedure to work together more effectively rather than against each other as they did before.

## Inference is inconsistent: validation metrics do not accurately indicate generalization performance or overfitting

### Problem

The validation metrics reported the performance of the model on its validation set.
The validation set was obtained by first separating each long director field movie into a series of short sequences, and then selecting 20\% of those sequences.
Because there was no distinct temporal separation between the training and validation sets, and because the validation set only contained parameters observed during training, the validation loss does did describe how well the model would generalize to unseen movies. Instead, it described model performance on sequences similar to those it had seen before.
This is a significant problem because, as noted above, the large RNN and lack of regularization posed a high risk to overfitting.

In `PlotModelPredictions.ipynb`, I plotted model predictions on the validation set and compared them to predictions on a test set of 50 combinations of $(\alpha, K)$ held out during training. The accuracy on the validation set fluctuated across trials, due to the stochastic training discussed above. For each trial, the test accuracy was also lower than the training accuracy. This discrepancy was particularly pronounced for models which had the best validation performance, indicating that there was indeed overfitting.
Because of this, even if one is able to train a model to successfully predict multiple hydrodynamic parameters, that does not guarantee it will perform well when deployed to unseen datasets.

### Solution

If the model performance metrics are flawed due to overlap with the training set, then we need to get performance metrics on an independent dataset. To do this, I modified the `train_parameter_estimator.py` script to create a hold-out set of movies whose parameter combinations had never been seen before. After terminating the training loop, the model generates predictions on this hold-out test set. The accuracy of these predictions represents a more confident estimate of how the model will perform when applied to unseen data.

## Putting it all together

I ran 3 trials using the updated model and training procedure and observed consistent training behavior. The loss curves are shown in `PlotLossCurves.ipynb`. 
The performance on the validation and held-out test datasets is shown in `PlotModelPredictions.ipynb`. The updated protocol produced more consistent predictions in both datasets. There remained some fluctuation in performance on the unseen movies. However, the performance degradation was not as severe, nor does one observe the tradeoff between validation and test accuracies that suggested overfitting in the original protocol.
At the end of the `PlotModelPredictions.ipynb` notebook, I plotted the aggregated test predictions across all trials.
This new average-case performance matches our previous results and more accurately represents the behavior one may expect when applying this framework to new problems.
