import nltk
import os
if not os.path.exists(os.path.expanduser('~/nltk_data')):
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)