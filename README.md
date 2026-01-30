# What is this experiment

Logistic Regression is a binary classifier. Softmax Regression is a multinomial classifier. I adjusted Logistic Regression to be able to handle multiple classes while still using the sigmoid function. Since the sigmoid function returns a probability of a class, I used argmax to choose the class with the highest probability. 

**Purpose:** I wanted to compare the performance drop between the two classifiers to see how one slightly modified binary classifier compares to a multinomial classifier. 

I also re-introduced "SepalWidthCm" as a feature after noticing that it was irrelevant to see how the models reacted to unnecessary features.

## Results:

I conducted two expirments and my results can be summarized in this table:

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

Seeing the increase in performance in the modified Logistic Regression made me wonder why that happened. I want to test my initial conclusion of it being a coincidence. This time, I use the mobile price classification dataset with several more features. I will test the addition / removal of the features that are irrelevant.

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

*One-line summary:* Tiny accuracy gains are likely just tweaks to the model for the current subset.