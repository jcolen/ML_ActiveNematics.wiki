Recently, I revisited this code while building a pedagogical "toolbox" of physics-inspired machine learning techniques, and observed stochastic and unpredictable behavior during both training and inference for both model types - the parameter estimator and the time evolution forecaster.
This wikipage contains a more detailed overview of my investigation into what the issues are, why they occurred, and how to fix them. 
The most recent code update addresses and fixes those issues so that the training scripts produce consistent and accurate model behavior. 

In a nutshell, there were two intertwined methodological factors that caused these issues:

- Model training is inconsistent due to the choice of a network architecture and training protocol that collectively enhance dependence on stochastic factors such as initialization
- Model inference is inconsistent due to the choice of validation metrics that do not accurately indicate generalization performance or overfitting

We have now addressed these issues with minimal targeted changes to both the model architecture and training procedure to enable more consistent and accurate behavior. These changes are documented in the `parameter_estimation` and `time_evolution` pages, respectively.

The key scientific conclusions of this work are unchanged.
The parameter estimation models are able to accurately estimate hydrodynamic parameters from the nematic director, and the time evolution models are able to forecast spatio-temporal dynamics from image sequences without knowing an underlying theory.
However, due to the methodological issues we have discovered, the machine learning model performance is subject to stochastic variations. The metrics we reported were not guaranteed to represent average performance across model realizations, which is what a reader may expect when applying this framework to their own work. 
Our updated protocol reduces this stochasticity and produces average-case performance that matches our previous results.
We hope that fixing these issues with a more stable protocol will both further support our scientific results and more crucially better serve future readers who wish to use or build upon this in the future. 
