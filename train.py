import bentoml

from sklearn import svm
from sklearn import datasets

iris = datasets.load_iris()
X, y = iris.data, iris.target

# Train the model
clf = svm.SVC(gamma='scale')
clf.fit(X, y)

# Save model to BentoMl model store
saved_model= bentoml.sklearn.save_model("iris_svc_model", clf)
print(f"Model saved: {saved_model}")

#Model(tag="iris_svc_model:4lsxfrvu5whna4wv")