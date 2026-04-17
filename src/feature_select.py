from sklearn.feature_selection import SelectFromModel


def select_features(model, x_train, x_test):
    # Drop features whose |coefficient| falls below the median — keeps signal, cuts noise
    selector = SelectFromModel(model, prefit=True, threshold="median")
    selected_cols = x_train.columns[selector.get_support()].tolist()
    print(f"Feature selection: kept {len(selected_cols)}/{len(x_train.columns)} features")
    return x_train[selected_cols], x_test[selected_cols]
