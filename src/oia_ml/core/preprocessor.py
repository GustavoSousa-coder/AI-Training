from abc import ABC, abstractmethod

class BasePreprocessor(ABC):

    @abstractmethod
    def fit(self, X):
        pass

    @abstractmethod
    def transform(self, X):
        pass