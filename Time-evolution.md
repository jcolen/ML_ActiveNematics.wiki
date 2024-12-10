# Forecasting time evolution without a hydrodynamic model

As mentioned in the correction overview, we identified two key factors that led to inconsistent and unpredictable behavior.
To fix these issues, we made targeted changes to each contributing factor.
Below, I outline what these factors were, why they caused issues, and how we addressed them.

## Training is inconsistent: network architectures and training protocols collectively enhance stochastic behavior

### Problem

The time evolution model contained a CNN encoder, and RNN layer, and a CNN decoder in order to forecast the behavior of an active nematic from past sequences of its director field.
The encoder was meant to compress the nematic director into a latent vector, the RNN was meant to forecast that latent vector, and the decoder decompressed the predicted latent vector into a predicted director field.
The model itself contained over 10 million parameters, largely concentrated in the RNN. 
The reason why the RNN was so wide was because it flattened the encoder output into one giant vector before processing. 
By comparison, the encoder and decoder layers were quite narrow and contained only a few hundred or so tunable weights.

Why did this cause problems? 
In *The Principles of Deep Learning Theory*, Roberts, Yaida and Hanin examined how neural network depth, width, and aspect ration affect training and inference behavior.
Excessively narrow or tall networks lead to strongly coupled neurons and sensitive dependence on network weight initialization.
As a result, such models can behave chaotically.
On the other hand, excessively wide networks can lead to uncoupled neurons that simply "memorize".
They do not learn representations and may exhibit poor generalization performance.
Our original time evolution model coupled a narrow encoder and decoder to a very wide RNN.
One thus expects the model to behave unpredictably due to the narrow encoder/decoder and generalize poorly due to the wide RNN.

These problems of unpredictable behavior and overfitting may have been exacerbated by the training procedure. 
Without regularization such as weight decay, there was little barrier to the massive RNN overfitting.
An aggressive learning rate decay may also have enhanced initialization dependence, as it became more difficult to correct weights after the first few epochs. 

In `PlotLossCurves.ipynb`, I plotted the loss curves for 8 trials of models trained to forecast time evolution. There was significant variation in training performance across these trials. Some models seemed to converge to a low loss, while others did not. Training performance was unpredictable and, as will be outlined later, was not necessarily correlated with strong inference performance.

### Solution

If the encoder and decoder are too small, then we need to make them larger.
To grow these modules, I made them wider and used [ConvNext](https://arxiv.org/pdf/2201.03545)-style blocks. 
If the RNN is too big, then we need to make it smaller. 
To shrink the RNN, I applied it "convolutionally," i.e. equivalently to each spatial position.
Doing this means it no longer processes dynamics for a giant latent vector encoded from the spatial inputs, but  instead analyzes the local temporal behavior of a latent parameter field.
After these changes, the encoder, RNN, and decoder have similar numbers of weights, see `ArchitectureComparison.ipynb`. 
The entire network, implemented in `res_ae_convnext.py`, has shrunk in size by a factor of ~70.

If training a big network without regularization puts the model at risk of overfitting, then we need to add regularization. To do this, I switched from the `Adam` optimizer to the `AdamW` optimizer (AdamW is also recommended for use in the ConvNext paper). 
If an aggressive learning rate decay further enhances initialization dependence, then we need to make the learning rate shrink more slowly to allow parameters to continue to update in later epochs. To do this, I increased the learning rate exponential decay parameter.

As in the parameter estimation case, I want to emphasize that these changes do not require a larger model with more parameters or a completely different network architecture altogether.
Rather, they allow the neural network parameters and training procedure to work together more effectively rather than against each other as they did before.

## Inference is inconsistent: validation metrics do not accurately indicate generalization performance or overfitting

### Problem

The validation metrics reported the performance of the neural network at ingesting a sequence of nematic director images from simulations and then predicting the next frame.
This was simply a heuristic and does not represent how the model will perform during inference.
During inference, the model must

1. Separate a large input image sequence into a set of overlapping patch sequences
2. Make predictions on each patch sequence
3. Stitch those overlapping predicted patches into a complete predicted next frame
4. Sharpen that prediction using our physics-inspired sharpening algorithm
5. Predict subsequent frames from the sharpened predicted director field

The validation metrics only captured the first of these steps. To achieve generally good performance, the model does not only need to be good at predicting frames, but it has to interact well with the stitching and sharpening algorithms, and also be able to ingest the resulting outputs and make subsequent predictions.

The stitching and sharpening procedures pose a particularly difficult challenge.
Stitching enabled predictions on larger input fields and sharpening eliminated artifacts due to stitching. 
However, these collectively modified the dynamical behavior that the network learned to predict.
By design, the sharpening algorithm relaxes the nematic director, meaning it applies a dynamical rule that is not "active" -- it serves to counteract the active-nematic behavior.
Because of this, however, a neural network which predicts well for a patch may ultimately yield worse results after the stitching and sharpening procedures are applied. 

In `PlotPredictionStatistics.ipynb`, I plotted the short-term performance measured by error rate and the long-term performance as measured by nematic length and time scales. 
The short-term error rates are largely consistent across trials.
Most models are able to predict short-term behavior, and indeed the examples in `PlotSamplePredictions.ipynb` show that most of them can predict defect nucleations and annihilations as well.
The nematic length scales are also reasonable for most models, largely because the spatial structure is preserved by the sharpening algorithm.
However, the activity-dependent director correlation time fluctuates significantly across trials. 
The quality of this metric also appears to be uncorrelated with the model validation loss. In `PlotPredictionStatistics.ipynb`, I show that a model with a very low validation loss underperforms in long-time predictions compared to one with a higher validation loss. 
Indeed, across all 8 trials, the models which had the "best" long-term performance were those that reached intermediate loss values. This is quite concerning, because it means that selecting a model with low validation loss does not guarantee strong inference performance!


### Solution

If the model performance metrics are flawed because the inference performance depends on additional steps, then we need to find some way of incorporating these steps into the validation procedure.
Because the architecture changes discussed above have already made the model fully convolutional, the stitching step is covered implicitly. 
We also modified our training script to produce performance metrics not by simply predicting a single next frame, but by using that to generate a few (2) subsequent frames. 
To do this, I modified `train_frame_predictor.py` so that the dataset generates 10-frame sequences and the model predicts the next 3 frames after observing the first 7. 
While loss that results from this still does not fully assess long-term predictions, it is much more representative of how well the neural network interacts with the entire forecasting procedure.
This way, we are no longer optimizing for a "wrong" objective.

A note: we have chosen not to incorporate the sharpening algorithm into the training/validation script.
Why? The sharpening algorithm was originally written in C, because a Python implentation would have required a lot of for-loops which would slow prediction speed to a crawl.
However, adding this algorithm to the training/validation script requires it to be differentiable in order to backpropagate, so even a Numba implementation in Python would be insufficient to make that work.
One could in principle further improve things by writing differentiable CUDA kernels for this algorithm, but we found that the minimal changes above were already sufficient to produce more stable performance.

## Putting it all together

I ran 3 trials using the updated model and training procedure and observed consistent training behavior. The loss curves are shown in `PlotLossCurves.ipynb`. 
The short-term model performance is shown in `PlotSamplePredictions.ipynb` and the updated models continue to predict defect nucleations and annihilations.
The short-term error rate and long-term spatio-temporal performance is shown in `PlotPredictionStatistics.ipynb`. 
Not only does the updated model continue to exhibit low error rates over short-term predictions, but it also more consistently reproduces the correct activity-dependent dynamics.
This updated protocol exhibits an average case performance that more accurately represents the behavior one may expect when applying this framework to new problems.