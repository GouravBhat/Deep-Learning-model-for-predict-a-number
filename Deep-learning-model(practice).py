import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense , Input
from sklearn.model_selection import StratifiedShuffleSplit
from tensorflow.keras.utils import to_categorical

df=pd.read_csv('mnist_train.csv')

print(df['label'].value_counts())



split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)    
for train_index, test_index in split.split(df,df['label']):
    strat_train_set = df.loc[train_index] #training set
    strat_test_set = df.loc[test_index] #testing set






x_train=strat_train_set.drop('label',axis=1)
y_train=strat_train_set['label'].copy()

y=y_train.value_counts()
print(y)

# plt.bar(y.index,y.values)
# plt.xlabel('Labels')
# plt.ylabel('Number of examples')
# plt.title('Distribution of labels in training set')
# plt.show()



x_test=strat_test_set.drop('label',axis=1)
y_test=strat_test_set['label'].copy()

y_test_counts=y_test.value_counts()
print(y_test_counts)

# plt.bar(y_test_counts.index,y_test_counts.values)
# plt.xlabel('Labels')
# plt.ylabel('Number of examples')
# plt.title('Distribution of labels in training set')
# plt.show()




# x_train=x_train/255.0
# y_train=to_categorical(y_train,num_classes=10)

# x_test=x_test/255.0
# y_test=to_categorical(y_test,num_classes=10)

# model=Sequential([
#     Input(shape=(784,)),
#     Dense(128,activation='relu'),
#     Dense(10,activation='softmax')
# ])


# model.compile(
#     optimizer="adam",
#     loss="categorical_crossentropy",
#     metrics=["accuracy"]
# )
# new_test_data=pd.read_csv("mnist_test.csv")
# test_data=new_test_data.drop('label',axis=1)

# test_data_labels=new_test_data['label'].copy()

# test_data=test_data/255.0
# test_data_labels=to_categorical(test_data_labels,num_classes=10)

# model.fit(x_train,y_train,epochs=5,batch_size=64)

# loss,accuracy=model.evaluate(test_data,test_data_labels)

# print(f"Loss: {loss}")
# print(f"Accuracy: {accuracy}")

# # predictions=model.predict(test_data)



# # predicted_labels = np.argmax(predictions, axis=1)

# # prediction=pd.read_csv('mnist_test.csv')

# # prediction['prediction-label']=predicted_labels

# # prediction.to_csv("mnist_test_prediction.csv",index=False)












