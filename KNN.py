from sklearn.neighbors import KNeighborsClassifier

def nearest_neighbor_classify(train_image_feats, train_labels, test_image_feats, k=5):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(train_image_feats, train_labels)
    return knn.predict(test_image_feats)