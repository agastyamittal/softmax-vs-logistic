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