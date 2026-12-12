import pandas as pd
import numpy as np

from rapidfuzz.distance import Levenshtein

from sklearn.base import BaseEstimator, TransformerMixin

############################################################################################################################


class DistanceLevenshtaine(BaseEstimator, TransformerMixin):

    '''Данный класс создает признак levenshtein_distance'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        df_fillna = df.fillna({'query': '', 'title': ''})

        df_fillna_query = df_fillna['query'].str.lower().str.strip()
        df_fillna_title = df_fillna['title'].str.lower().str.strip()

        df_fillna['distance_levenshtaine'] = [Levenshtein.normalized_distance(a, b) if a and b else np.nan for a, b in zip(df_fillna_query, df_fillna_title) ]

        return df_fillna
    
    
class ProportionOfMatches(BaseEstimator, TransformerMixin):

    '''Данный класс создает признак proportion_of_matches'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()
        
        df_fillna = df.fillna({'query': '', 'title': ''})

        df_fillna_query = df_fillna['query'].str.lower().str.split().apply(set)
        df_fillna_title = df_fillna['title'].str.lower().str.split().apply(set)

        df_fillna['proportion_of_matches'] = [len(query.intersection(title))/len(query) if query and title else np.nan for query, title in zip(df_fillna_query, df_fillna_title)]

        return df_fillna
    

class RankPrice(BaseEstimator, TransformerMixin):

    '''Данный класс создает ранги внутри группы search_id по price'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        rank_price = df.groupby('search_id')['price'].rank(pct=True)
        df['price_rank'] = rank_price

        return df
    

class RankPCTR(BaseEstimator, TransformerMixin):

    '''Данный класс создает ранги внутри группы search_id по pctr'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        rank_pctr = df.groupby('search_id')['pctr'].rank(pct=True, ascending=False)
        df['pctr_rank'] = rank_pctr

        return df
    

class RankItemAgeDays(BaseEstimator, TransformerMixin):

    '''Данный класс создает ранги внутри группы search_id по item_age_days'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        rank_item_age_days = df.groupby('search_id')['item_age_days'].rank(pct=True)
        df['item_age_days_rank'] = rank_item_age_days

        return df


class MinMaxPrice(BaseEstimator, TransformerMixin):

    '''Данный класс нормализует price внутри окна search_id'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        df_max = df.groupby('search_id')['price'].transform('max')
        df_min = df.groupby('search_id')['price'].transform('min')

        df['price_minmax'] = ((df['price'] - df_min)/(df_max- df_min).replace(0, np.nan))
        
        return df


class MinMaxPCTR(BaseEstimator, TransformerMixin):

    '''Данный класс нормализует pctr внутри окна search_id'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        df_max = df.groupby('search_id')['pctr'].transform('max')
        df_min = df.groupby('search_id')['pctr'].transform('min')

        df['pctr_minmax'] = ((df['pctr'] - df_min)/(df_max- df_min).replace(0, np.nan))
        
        return df
    

class MinMaxItemAgeDays(BaseEstimator, TransformerMixin):

    '''Данный класс нормализует item_age_days внутри окна search_id'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        df_max = df.groupby('search_id')['item_age_days'].transform('max')
        df_min = df.groupby('search_id')['item_age_days'].transform('min')

        df['item_age_days_minmax'] = ((df['item_age_days'] - df_min)/(df_max- df_min).replace(0, np.nan))
        
        return df
    

class ItemIDTargetOne(BaseEstimator, TransformerMixin):

    '''Данный класс считает долю target=1 по окну item_id, со скользящим day'''

    def fit(self, X, y=None):
        self.history_ = X[['day', 'item_id']].copy()
        self.history_['target'] = np.asarray(y)

        return self
    
    def transform(self, X):
        df = X.copy()

        df['target_1_proportion_in_item_id'] = np.nan

        for day in df['day'].unique():
            history = self.history_[self.history_['day'] <= day -2]
            prop_siries = (history['target'] == 1).groupby(history['item_id']).mean()
            where = df['day'] == day
            df.loc[where, 'target_1_proportion_in_item_id'] = (df.loc[where, 'item_id'].map(prop_siries))

        return df
    

class ItemIDTargetThree(BaseEstimator, TransformerMixin):

    '''Данный класс считает долю target=3 по окну item_id, со скользящим day'''
    
    def fit(self, X, y=None):
        self.history_ = X[['day', 'item_id']].copy()
        self.history_['target'] = np.asarray(y)

        return self
    
    def transform(self, X):
        df = X.copy()

        df['target_3_proportion_in_item_id'] = np.nan

        for day in df['day'].unique():
            history = self.history_[self.history_['day'] <= day -2]
            prop_siries = (history['target'] == 3).groupby(history['item_id']).mean()
            where = df['day'] == day
            df.loc[where, 'target_3_proportion_in_item_id'] = (df.loc[where, 'item_id'].map(prop_siries))

        return df


class ItemIDTargetCount(BaseEstimator, TransformerMixin):

    '''Данный класс считает долю target=3 с условием day'''
    
    def fit(self, X, y=None):
        self.history_ = X[['day', 'item_id']].copy()

        return self
    
    def transform(self, X):
        df = X.copy()

        df['count_item_id'] = 0

        for day in df['day'].unique():
            history = self.history_[self.history_['day'] <= day -2]
            prop_siries = history.groupby(history['item_id']).size()
            where = df['day'] == day
            df.loc[where, 'count_item_id'] = (df.loc[where, 'item_id'].map(prop_siries).fillna(0))

        return df


class ItemIDWithQueryTargetOne(BaseEstimator, TransformerMixin):

    '''Данный класс считает долю target=1 в окне search_id and query со скользящим day'''
    
    def fit(self, X, y=None):
        self.history_ = X[['day', 'item_id', 'query']].copy()
        self.history_['target'] = np.asarray(y)

        return self
    
    def transform(self, X):
        df = X.copy()

        df['target_1_proportion_in_item_id_query'] = np.nan

        for day in df['day'].unique():
            history = self.history_[self.history_['day'] <= day -2]
            prop_siries = (history['target'] == 1).groupby([history['item_id'], history['query']]).mean()
            where = df['day'] == day
            keys = pd.Series(zip(df.loc[where, 'item_id'], df.loc[where, 'query']), index=df.index[where])
            df.loc[where, 'target_1_proportion_in_item_id_query'] = (keys.map(prop_siries))

        return df
    
class ItemIDWithQueryTargetThree(BaseEstimator, TransformerMixin):

    '''Данный класс считает долю target=3 в окне search_id and query со скользящим day'''
    
    def fit(self, X, y=None):
        self.history_ = X[['day', 'item_id', 'query']].copy()
        self.history_['target'] = np.asarray(y)

        return self
    
    def transform(self, X):
        df = X.copy()

        df['target_3_proportion_in_item_id_query'] = np.nan

        for day in df['day'].unique():
            history = self.history_[self.history_['day'] <= day -2]
            prop_siries = (history['target'] == 3).groupby([history['item_id'], history['query']]).mean()
            where = df['day'] == day
            keys = pd.Series(zip(df.loc[where, 'item_id'], df.loc[where, 'query']), index=df.index[where])
            df.loc[where, 'target_3_proportion_in_item_id_query'] = (keys.map(prop_siries))

        return df
    
class DropColumns(BaseEstimator, TransformerMixin):

    '''Универсальный класс который удаляет столбцы'''

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        return df.drop(columns=self.columns)
    

class UserPriceDistance(BaseEstimator, TransformerMixin):

    '''Данный класс берет модуль от признака price_vs_user_logcat_median_7d'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        df ['user_price_distance'] = df['price_vs_user_logcat_median_7d'].abs()
        return df
    

class RankUserPriceDistance(BaseEstimator, TransformerMixin):

    '''Данный класс берет ранг в окне search_id по user_price_distance'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        rank_user_price_distance = df.groupby('search_id')['user_price_distance'].rank(pct=True)
        df['rank_user_price_distance'] = rank_user_price_distance

        return df
    

class UserItemViews7dUserItemHoursSinceView(BaseEstimator, TransformerMixin):

    '''Данный класс определяет заинтересованность пользователя в объявлении
        отношением количествов просмотров за 7 дней и последним пего просмотром'''

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()

        df['user_fixation'] = df['user_item_views_7d']/(1+df['user_item_hours_since_view'])
        df.loc[df['user_item_views_7d'] == 0, 'user_fixation'] = 0
        return df