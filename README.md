# What is this experiment

**Note:** There are multiple experiments as my understanding evolved

Logistic Regression is a binary classifier. Softmax Regression is a multinomial classifier. I adjusted Logistic Regression to be able to handle multiple classes while still using the sigmoid function (Similar to oVr Logistic Regression). Since the sigmoid function returns a probability of a class, I used argmax to choose the class with the highest probability. 

**Purpose:** I wanted to compare the performance drop between the two classifiers to see how one slightly modified binary classifier compares to a multinomial classifier. 

I also re-introduced "SepalWidthCm" as a feature after noticing that it was irrelevant to see how the models reacted to unnecessary features.

## Results:

I conducted two experiments and my results can be summarized in this table:

| **Accuracy**         | Accuracy (no "SepalWidthCm") | Accuracy ("SepalWidthCm") |
|----------------------|------------------------------|---------------------------|
| Softmax Regression   | 0.933                        | 0.9                       |
| Logistic Regression: | 0.733                        | 0.8                       |
|                      |                              |                           |

**Findings:**

Softmax Regression has significantly higher accuracy than Logistic Regression in both cases, which makes sense as it is built for the purpose of multinomial classification.

I was intriguied by the influence of adding "SepalWidthCm". The accuracy of Logistic Regression went up by 6.7%, and the accuracy of Softmax Regression went down by 3.33%.

After researching about why this could be the case, I came to the understanding that this was just a coincidence.

**Outcomes:**

This seemed like a pretty obvious comparison, even to me. I just wanted to see how extreme the performance gap is though, and the results show that the gap is pretty large. 




## Experiment 2:

Seeing the increase in performance when the seemingly irrelevant feature was added in the modified Logistic Regression made me wonder why that happened. I want to test my initial conclusion of it being a coincidence. This time, I use the mobile price classification dataset with several more features. I will test the addition / removal of the features that are irrelevant.

**Outcomes:**

This time, the action of adding an irrelevant feature produced varied results. Some changes made both models increase in accuracy, some made both decrease in accuracy, and some made them have differing actions. Here is an example of each:

**Format:** Feature name: Softmax with feature, logistic with feature / softmax without feature, logistic without feature.

Base: 0.96, 0.81

**Both increase in accuracy:**

three_g:     0.96, 0.81 / 0.965, 0.815

**Both decrease in accuracy:**

mobile_wt:   0.96, 0.81 / 0.9475, 0.8025

**Different actions:**

clock_speed: 0.96, 0.81 / 0.96, 0.8275
m_dep:       0.96, 0.81 / 0.9575, 0.82


Some important takeaways:

- Features with low correlation, such as mobile_wt (-0.03), can have a negative impact when you remove them, suggesting hidden interactions

- Some features increase accuracy or cause different actions, suggesting they were noise

***Important:***

Trying a different random state (4 instead of 1234), produced opposing results for the removal / addition for m_dep: 0.955, 0.8425 / 0.9625, 0.8375. This shows how the previous accuracy tuning I was doing earlier was overfitting, as the opposite effect occurred with a different set of random samples.

The "important takeaways" above still apply, but potentially not in this case (the impact was minimal).

*One-line summary:* Tiny accuracy gains are likely just tweaks to the model for the current subset.

## Experiment 3:

My results from yesterday (different actions with different splits) made me wonder how I could create a standard result through methods like averaging the results. This led me to K Fold Cross Validation (k-fold cv).

K-fold cv is a technique where you split the data into K parts, called folds, and train the model on K-1 parts. You then test the model on the remaining part / fold.

**Experiment:**

Using k-fold cv, determine the base accuracy and accuracy when some seemingly irrelevant features are removed and kept. Use the results form the k-fold cv to determine if the feature is truly irrelevant, or has some sort of hidden interaction, by eliminating the randomness of the split.

**Results**:

*Format:* Feature name: Softmax with feature, logistic with feature / softmax without feature, logistic without feature.

Base (no features dropped): 0.9560 +- 0.0027, 0.8261 +- 0.0041

Now that I have a baseline, I can start dropping features and seeing how they change the results:

- m_dep:        0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.9570 +- 0.0029, 0.8236 +- 0.0034
- touch_screen: 0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.9572 +- 0.0021, 0.8258 +- 0.0040
- clock_speed:  0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.9572 +- 0.0028, 0.8263 +- 0.0043
- mobile_wt:    0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.9449 +- 0.0024, 0.8200 +- 0.0047
- three_g:      0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.9579 +- 0.0023, 0.8288 +- 0.0039
- n_cores:      0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.9567 +- 0.0027, 0.8232 +- 0.0040
- wifi:         0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.9562 +- 0.0027, 0.8262 +- 0.0032

Seemingly important features for comparison:

- ram:                  0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.3202 +- 0.0059, 0.3198 +- 0.0054
- battery_power:        0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.7993 +- 0.0042, 0.7499 +- 0.0038
- px_width:             0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.8984 +- 0.0033, 0.8045 +- 0.0040
- px_height:            0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.8978 +- 0.0033, 0.8055 +- 0.0047
- px_width + px_height: 0.9560 +- 0.0027, 0.8261 +- 0.0041 / 0.8186 =- 0.0039, 0.7649 +- 0.0038

**Outcomes:**

Removing seemingly irrelevant features had little impact on the accuracy, and the little change there was in accuracy almost always fell withing the standard deviation of the baseline. This suggests that these features are noise and don't contribute to the model's performance.

However, when we removed seemingly important features (high correlation), we see large changes to the accuracy. This suggests that these features are indeed important and contribute the the model's performance.

K-fold cv was extremely useful in this case as it allowed me to see the affect of the removal / addition of features over the whole dataset. This removed sampling variation, which affected my earlier results.

One of the largest reasons for removing unnecessary features is to reduce model training time. I wonder how large the impact of removing these unnecessary features is.


## Experiment 4:

I will track the amount of time it takes for the models to output their accuracy ratings when all features are present, when px_height is missing, when px_width is missing, when clock_speed is missing, when touch_screen is missing, when both touch_screen and clock_speed are missing, and when both px_height and px_width are missing. I believe that the models will be fastest when both are missing, and slowest when all features are present.

I chose these features to test because I wanted to test the impact of excluding features that are seemingly important vs seemingly irrelevant.

**Results:**

*Format:* features missing: time in seconds

none:                          397.7182

- px_height:                     351.5083
- px_width:                      398.0644
- px_height, px_width:           387.2044

- touch_screen:                  367.9477
- clock_speed:                   399.7960
- touch_screen, clock_speed:     394.5211

**Outcomes:**

The results are mixed, as in some scenarios removing a feature speeds the code up significantly, such as the removal of px_height. However, in other scenarios, the removal of a feature actually *slows* the code down, which was the case when clock_speed was removed.

These findings go against my hypothesis and underlying understanding. I am intrigued by why removing a helpful feature sped the code up significantly, but removing a feature that only contributed noise slowed it down.

I hypothesize that training and prediction time matters not only on the amount of features present, but also how those features affect the optimization process.