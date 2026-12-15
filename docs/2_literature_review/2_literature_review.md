# 2. Literature Review: Improvements

In the DEPI project documentation, this section covers the problems we found during the project, how we fixed them, and what can be improved in the future.

## 2.1 Suggested Improvements

### Improvements made during the project

| Problem found | Improvement | Section |
|---|---|---|
| Logistic Regression with balanced class weights predicted "fatal" for most crashes | Used lighter custom class weights and tuned the model | BR-02 |
| The Decision Tree overfit the training data | Limited the depth of the tree | BR-03 |
| Team members had different scikit-learn versions | One shared environment with fixed versions | BR-01 |
| A psychiatric center was recommended as an emergency hospital | Kept only hospitals with an emergency department | BR-05 |

### Future improvements

| Area | Suggested improvement |
|---|---|
| Fatal crashes | Train a two-class model (injury or no injury), or add more years of data to get more fatal examples |
| Crash prediction | Add traffic volume data and places and times without crashes, so the system can estimate whether a crash will happen and not only its severity |
| Seasons | Train on more than one year of data, or remove `crash_month`, because October to December never appear in the training data |
| Emergency routing | Use live traffic and hospital capacity, and calculate a route for any crash location instead of one sample route |
| Coverage | Add more years and other cities |
| Quality | Run the automated tests on every change (for example with GitHub Actions) |
