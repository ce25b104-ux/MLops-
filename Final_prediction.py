import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\srina\Downloads\IOH_data_coord_app.csv")
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

##Location should be the more specified option, thereby it would be city until the city is not specified, in that case it would be the state
df["location"] = df.apply(lambda row: row["city"] if row["city"] != "Other" else row["state"], axis=1)

##The probability vs groupsize is distributed into only 2 categories groupsize<17 and groupsize>17 as any other pattern we observe in this relation is just a pure coincidence and need not repeat in the future
df["groupSizeFeature"] = df["groupSize"].apply(lambda x: 17 if x > 17 else x)

##Splitting the given data set into training and testing datasets with 60% being Training dataset and remaining 40% being Testing dataset
split = int(len(df) * 0.6)
train = df.iloc[:split].copy()
test = df.iloc[split:].copy()

##Replacing each element in each affecting category with the probability of the person attending given that, that particular element is true
category_prob = train.groupby("category")["isPresent"].mean()
location_prob = train.groupby("location")["isPresent"].mean()
groupsize_prob = train.groupby("groupSizeFeature")["isPresent"].mean()

train["category_enc"] = train["category"].map(category_prob)
train["location_enc"] = train["location"].map(location_prob)
train["groupsize_enc"] = train["groupSizeFeature"].map(groupsize_prob)

test["category_enc"] = test["category"].map(category_prob)
test["location_enc"] = test["location"].map(location_prob)
test["groupsize_enc"] = test["groupSizeFeature"].map(groupsize_prob)

test["category_enc"] = test["category_enc"].fillna(0.5)
test["location_enc"] = test["location_enc"].fillna(0.5)
test["groupsize_enc"] = test["groupsize_enc"].fillna(0.5)

##Setting x and y vectors for the training
X_train = train[["category_enc", "location_enc", "groupsize_enc"]].values
y_train = train["isPresent"].values

##Setting x and y vectors for making the predictions
X_test = test[["category_enc", "location_enc", "groupsize_enc"]].values
y_test = test["isPresent"].values

ones = np.ones((X_train.shape[0], 1))
X_train_b = np.hstack([ones, X_train])

ones_test = np.ones((X_test.shape[0], 1))
X_test_b = np.hstack([ones_test, X_test])

##Using the sigmoid function to convert to probability
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

##Loss function for finding loss at any given step
def compute_loss(X, y, weights):
    preds = sigmoid(X @ weights)
    preds = np.clip(preds, 1e-10, 1 - 1e-10)
    loss = -np.mean(y * np.log(preds) + (1 - y) * np.log(1 - preds))
    return loss

##Training function (Logistic Regression)
def train_logistic_regression(X, y, learning_rate=0.2, epochs=2000):
    weights = np.zeros(X.shape[1])
    for epoch in range(epochs):
        preds = sigmoid(X @ weights)
        errors = preds - y
        ##Gradient descent
        gradient = X.T @ errors / len(y)
        weights = weights - learning_rate * gradient
        ##Computing loss function after every 100 epochs
        if epoch % 100 == 0:
            loss = compute_loss(X, y, weights)
            print(f"Epoch {epoch} - Loss: {round(loss, 4)}")
    return weights

print("Training logistic regression from scratch...")
weights = train_logistic_regression(X_train_b, y_train, learning_rate=0.3, epochs=1000)
print("Final weights (bias, category, location, groupsize):")
print(weights)
probs = sigmoid(X_test_b @ weights)
threshold = 0.39
margin = 0.005
##Finding a range wherein the algorithm is not sure whether or not the person will come
lower = threshold - margin
upper = threshold + margin
predictions = []
for i in range(len(probs)):
    prob = probs[i]
    ##Implementing the coin-flip stratergy 
    if lower <= prob <= upper:
        coin_flip = np.random.choice([0, 1], p=[0.5 , 0.5])
        predictions.append(coin_flip)
    elif prob >= threshold:
        predictions.append(1)
    else:
        predictions.append(0)
predictions = np.array(predictions)
actual_1 = test[y_test == 1]
predicted_1 = predictions[y_test == 1]
correct_1 = (predicted_1 == 1).sum()
##Checking the percentage of correct predictions we have madein the Yes category
percentage_correct_1 = correct_1 / len(actual_1) * 100
actual_0 = test[y_test == 0]
predicted_0 = predictions[y_test == 0]
correct_0 = (predicted_0 == 0).sum()
##Checking the percentage of correct predictions we made in the No category
percentage_correct_0 = correct_0 / len(actual_0) * 100
##Total percentage of correct predictions
percentage_correct = (correct_0 + correct_1) / (len(actual_0) + len(actual_1)) * 100
uncertain_count = ((probs >= lower) & (probs <= upper)).sum()
##Predicting the total number of people who would turn up and checking how accurate that count is
predicted_turnout = predictions.sum()
actual_turnout = y_test.sum()
turnout_difference = abs(predicted_turnout - actual_turnout)
turnout_accuracy = (1 - turnout_difference / actual_turnout) * 100
print("Total test samples:", len(test))
print("Samples where actual = 1:", len(actual_1))
print("Samples where actual = 0:", len(actual_0))
print(f"Samples that fell in uncertain zone (coin flipped): {uncertain_count}")
print()
print("Correctly predicted for actual y=1:", correct_1, "out of", len(actual_1))
print("Percentage correct for actual y=1:", round(percentage_correct_1, 2), "%")
print()
print("Correctly predicted for actual y=0:", correct_0, "out of", len(actual_0))
print("Percentage correct for actual y=0:", round(percentage_correct_0, 2), "%")
print()
print("Overall percentage correct:", round(percentage_correct, 2), "%")
print()
print("Actual number of people who turned up:", int(actual_turnout))
print("Predicted number of people who will turn up:", int(predicted_turnout))
print("Difference:", int(turnout_difference))
print("Turnout count accuracy:", round(turnout_accuracy, 2), "%")