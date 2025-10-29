import bentoml

iris_clf_runner = bentoml.sklearn.get("iris_svc_model").to_runner()
iris_clf_runner.init_local()
print(iris_clf_runner.predict.run([[5.9, 3.0,5.1 , 1.8]]))
