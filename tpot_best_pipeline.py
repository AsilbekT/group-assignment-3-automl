# Auto-generated pipeline from TPOT (structure only)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.neighbors import KNeighborsClassifier
# NOTE: Some custom wrapper classes in TPOT may be shown by name only.
pipeline = Pipeline(steps=[('normalizer', Normalizer(norm=np.str_('l2'))),
                ('selectfwe', SelectFwe(alpha=0.0143651256227)),
                ('featureunion-1',
                 FeatureUnion(transformer_list=[('skiptransformer',
                                                 SkipTransformer()),
                                                ('passthrough',
                                                 Passthrough())])),
                ('featureunion-2',
                 FeatureUnion(transformer_list=[('skiptransformer',
                                                 SkipTransformer()),
                                                ('passthrough',
                                                 Passthrough())])),
                ('kneighborsclassifier',
                 KNeighborsClassifier(n_jobs=1, n_neighbors=1, p=3,
                                      weights=np.str_('uniform')))])
