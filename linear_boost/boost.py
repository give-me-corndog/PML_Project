from copy import deepcopy
import numpy as np


class LinearBoost():
    def __init__(self, *, learning_rate=1e-2, iterations=1000, early_stopping_iters=10) -> None:
        # Hyper Params
        self.lr = learning_rate
        self.max_i = iterations
        self.early_stopping = early_stopping_iters


    def _copy_2_class(self, **kw):
        for attr, val in kw.items():
            setattr(self, attr, deepcopy(val))


    def standardize(self, training_data, validation_data, mean, std):
        training_data -= mean

        if validation_data:
            validation_data -= mean

        std_data = np.std(training_data)
        training_data /= std

        if validation_data:
            validation_data /= std

        return training_data, validation_data

    def standardize_x(self):
        self.standardize(self.x_train, self.x_validation, self.x_mean, self.x_std)

    def standardize_y(self):
        self.standardize(self.y_train, self.y_validation, self.y_mean, self.y_std)

    def fit(self,x_train, y_train, *, validate=True, x_validation, y_validation):
        self._copy_2_class(x_train=x_train, y_train=y_train, x_validation=x_validation, y_validation=y_validation)

        self.x_mean = np.mean(self.x_train)
        self.x_std = np.std(self.x_train)

        self.y_mean = np.mean(self.y_train)
        self.y_std = np.std(self.y_train)

        self.standardize_x()
        self.standardize_y()


        c_iter = 0
        early_stop_iter = 0

        self.th = np.zeroes((x_train.shape[1], 1))
        y_train_pred = 0 * y_train
        y_validation_pred = 0 * y_validation
        
        eta = y_train - y_train_pred
        mse = [
            np.var(y_validation - y_validation_pred)
        ]

        while early_stop_iter < self.early_stopping and c_iter < self.max_i:
            c_iter += 1
            corr_cf = np.mean(x_train * eta, axis=0)
            index_best = np.argmax(np.abs(corr_cf))
            self.th[index_best] += self.lr * corr_cf[index_best]
            y_train_pred += self.lr * corr_cf[index_best] * x_train[:, [index_best]]
            c_mse = np.var(y_validation - y_validation_pred)
            if c_mse > np.min(mse):
                early_stop_iter += 1
            else:
                early_stop_iter = 0
            mse.append(c_mse)

    def predict(self, x_test):
        self._copy_2_class(x_test=x_test)
        self.x_test, _ = self.standardize(self.x_test, None, np.mean(self.x_test), np.std(self.x_test))
        return self.y_mean + self.y_std * np.dot(x_test, self.th)










