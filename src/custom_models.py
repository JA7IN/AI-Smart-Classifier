import re
import math
import numpy as np
import pandas as pd

# ==========================================
# 1. Stratified Train-Test Split & Metrics
# ==========================================

def custom_train_test_split(X, y, test_size=0.20, random_state=42):
    """
    Splits the data into train and test sets, stratified by category.
    """
    np.random.seed(random_state)
    
    # Convert inputs to numpy arrays/pandas series
    X = np.array(X)
    y = np.array(y)
    
    unique_classes, class_counts = np.unique(y, return_counts=True)
    
    train_indices = []
    test_indices = []
    
    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0]
        np.random.shuffle(cls_indices)
        
        split_idx = int(len(cls_indices) * (1 - test_size))
        
        train_indices.extend(cls_indices[:split_idx])
        test_indices.extend(cls_indices[split_idx:])
        
    # Shuffle the final train and test indices
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def custom_accuracy_score(y_true, y_pred):
    return np.mean(y_true == y_pred)


def custom_confusion_matrix(y_true, y_pred, labels):
    """
    Generates a confusion matrix.
    """
    label_to_idx = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    
    for true, pred in zip(y_true, y_pred):
        if true in label_to_idx and pred in label_to_idx:
            cm[label_to_idx[true], label_to_idx[pred]] += 1
            
    return cm


def custom_classification_report(y_true, y_pred):
    """
    Computes precision, recall, f1-score, and support for each class.
    """
    unique_classes = sorted(list(set(y_true)))
    report = []
    
    report.append(f"{'Class':<25} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    report.append("-" * 70)
    
    for cls in unique_classes:
        true_mask = (y_true == cls)
        pred_mask = (y_pred == cls)
        
        tp = np.sum(true_mask & pred_mask)
        fp = np.sum(~true_mask & pred_mask)
        fn = np.sum(true_mask & ~pred_mask)
        support = np.sum(true_mask)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        report.append(f"{cls:<25} {precision:<10.4f} {recall:<10.4f} {f1:<10.4f} {support:<10d}")
        
    return "\n".join(report)


# ==========================================
# 2. Custom TF-IDF Vectorizer
# ==========================================

# Standard set of English stop words
ENGLISH_STOP_WORDS = {
    "a", "about", "above", "across", "after", "afterwards", "again", "against", "all", "almost", "alone", 
    "along", "already", "also", "although", "always", "am", "among", "amongst", "amoungst", "amount", 
    "an", "and", "another", "any", "anyhow", "anyone", "anything", "anyway", "anywhere", "are", "around", 
    "as", "at", "back", "be", "became", "because", "become", "becomes", "becoming", "been", "before", 
    "beforehand", "behind", "being", "below", "beside", "besides", "between", "beyond", "bill", "both", 
    "bottom", "but", "by", "call", "can", "cannot", "cant", "co", "con", "could", "couldnt", "cry", "de", 
    "describe", "detail", "do", "done", "down", "due", "during", "each", "eg", "eight", "either", "eleven", 
    "else", "elsewhere", "empty", "enough", "etc", "even", "ever", "every", "everyone", "everything", 
    "everywhere", "except", "few", "fifteen", "fifty", "fill", "find", "fire", "first", "five", "for", 
    "former", "formerly", "forty", "found", "four", "from", "front", "full", "further", "get", "give", 
    "go", "had", "has", "hasnt", "have", "he", "hence", "her", "here", "hereafter", "hereby", "herein", 
    "hereupon", "hers", "herself", "him", "himself", "his", "how", "however", "hundred", "i", "ie", "if", 
    "in", "inc", "indeed", "interest", "into", "is", "it", "its", "itself", "keep", "last", "latter", 
    "latterly", "least", "less", "ltd", "made", "many", "may", "me", "meanwhile", "might", "mill", "mine", 
    "more", "moreover", "most", "mostly", "move", "much", "must", "my", "myself", "name", "namely", 
    "neither", "never", "nevertheless", "next", "nine", "no", "nobody", "none", "noone", "nor", "not", 
    "nothing", "now", "nowhere", "of", "off", "often", "on", "once", "one", "only", "onto", "or", "other", 
    "others", "otherwise", "our", "ours", "ourselves", "out", "over", "own", "part", "per", "perhaps", 
    "please", "put", "rather", "re", "same", "see", "seem", "seemed", "seeming", "seems", "serious", 
    "several", "she", "should", "show", "side", "since", "sincere", "six", "sixty", "so", "some", 
    "somehow", "someone", "something", "sometime", "sometimes", "somewhere", "still", "such", "system", 
    "take", "ten", "than", "that", "the", "their", "them", "themselves", "then", "thence", "there", 
    "thereafter", "thereby", "therein", "thereupon", "these", "they", "thick", "thin", "third", "this", 
    "those", "though", "three", "through", "throughout", "thru", "thus", "to", "together", "too", "top", 
    "toward", "towards", "twelve", "twenty", "two", "un", "under", "until", "up", "upon", "us", "very", 
    "via", "was", "we", "well", "were", "what", "whatever", "when", "whence", "whenever", "where", 
    "whereafter", "whereas", "whereby", "wherein", "whereupon", "wherever", "whether", "which", "while", 
    "whither", "who", "whoever", "whole", "whom", "whose", "why", "will", "with", "within", "without", 
    "would", "yet", "you", "your", "yours", "yourself", "yourselves"
}

class CustomTfidfVectorizer:
    def __init__(self, ngram_range=(1, 2), max_features=1000, sublinear_tf=True, stop_words='english'):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.stop_words = ENGLISH_STOP_WORDS if stop_words == 'english' else set()
        self.vocabulary_ = {}
        self.idf_ = {}
        self.feature_names_ = []
        
    def _tokenize(self, text):
        """
        Splits clean text into words.
        """
        if not isinstance(text, str):
            return []
        # Find all alphanumeric sequences of length 2 or more
        words = re.findall(r'\b\w\w+\b', text.lower())
        return words
        
    def _get_ngrams(self, words):
        """
        Generates n-grams (unigrams and bigrams), filtering out stop words.
        """
        # Filter stop words first
        filtered_words = [w for w in words if w not in self.stop_words]
        
        ngrams = []
        n_words = len(filtered_words)
        
        # Unigrams
        if self.ngram_range[0] <= 1 <= self.ngram_range[1]:
            ngrams.extend(filtered_words)
            
        # Bigrams
        if self.ngram_range[0] <= 2 <= self.ngram_range[1] and n_words >= 2:
            for i in range(n_words - 1):
                ngrams.append(f"{filtered_words[i]} {filtered_words[i+1]}")
                
        return ngrams

    def fit(self, raw_documents):
        """
        Fits vocabulary and computes IDFs.
        """
        n_samples = len(raw_documents)
        doc_counts = {}  # term -> number of docs containing term
        term_freqs_all = {}  # term -> total occurrences (for max_features selection)
        
        for doc in raw_documents:
            words = self._tokenize(doc)
            ngrams = self._get_ngrams(words)
            
            # Unique terms in this document
            unique_terms = set(ngrams)
            for term in unique_terms:
                doc_counts[term] = doc_counts.get(term, 0) + 1
                
            for term in ngrams:
                term_freqs_all[term] = term_freqs_all.get(term, 0) + 1
                
        # Select top max_features by total frequency
        sorted_terms = sorted(term_freqs_all.items(), key=lambda x: x[1], reverse=True)
        top_terms = [term for term, freq in sorted_terms[:self.max_features]]
        
        # Build vocabulary mapping
        self.vocabulary_ = {term: idx for idx, term in enumerate(top_terms)}
        self.feature_names_ = top_terms
        
        # Compute IDF
        for term in top_terms:
            df = doc_counts.get(term, 0)
            # Standard TF-IDF formula: idf = log((1 + n_samples) / (1 + df)) + 1
            self.idf_[term] = math.log((1 + n_samples) / (1 + df)) + 1.0
            
        return self

    def transform(self, raw_documents):
        """
        Transforms raw documents to dense TF-IDF matrix.
        """
        n_samples = len(raw_documents)
        n_features = len(self.vocabulary_)
        
        # Initialize dense matrix
        tfidf_matrix = np.zeros((n_samples, n_features))
        
        for doc_idx, doc in enumerate(raw_documents):
            words = self._tokenize(doc)
            ngrams = self._get_ngrams(words)
            
            if not ngrams:
                continue
                
            # Compute raw Term Frequencies (TF)
            tf_counts = {}
            for term in ngrams:
                if term in self.vocabulary_:
                    tf_counts[term] = tf_counts.get(term, 0) + 1
                    
            for term, count in tf_counts.items():
                col_idx = self.vocabulary_[term]
                tf = count
                if self.sublinear_tf:
                    tf = 1.0 + math.log(tf)
                
                tfidf_matrix[doc_idx, col_idx] = tf * self.idf_[term]
                
            # L2 Normalization for each document vector
            row_norm = np.linalg.norm(tfidf_matrix[doc_idx])
            if row_norm > 0:
                tfidf_matrix[doc_idx] /= row_norm
                
        return tfidf_matrix

    def fit_transform(self, raw_documents):
        return self.fit(raw_documents).transform(raw_documents)

    def get_feature_names_out(self):
        return np.array(self.feature_names_)


# ==========================================
# 3. Custom Logistic Regression (OVR)
# ==========================================

class BinaryLogisticRegression:
    def __init__(self, alpha=0.1, C_reg=0.01, epochs=100):
        self.alpha = alpha       # learning rate
        self.C_reg = C_reg       # regularization parameter (L2 penalty)
        self.epochs = epochs
        self.w = None
        self.b = 0.0
        
    def _sigmoid(self, z):
        # Clip to prevent overflow
        z = np.clip(z, -50, 50)
        return 1.0 / (1.0 + np.exp(-z))
        
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0
        
        for _ in range(self.epochs):
            # Sigmoid activation on linear combination
            z = np.dot(X, self.w) + self.b
            p = self._sigmoid(z)
            
            # Gradients with L2 regularization
            dw = (np.dot(X.T, (p - y)) / n_samples) + (self.C_reg * self.w)
            db = np.sum(p - y) / n_samples
            
            # Gradient update
            self.w -= self.alpha * dw
            self.b -= self.alpha * db
            
    def predict_proba(self, X):
        z = np.dot(X, self.w) + self.b
        return self._sigmoid(z)


class CustomLogisticRegression:
    def __init__(self, alpha=0.5, C_reg=0.001, epochs=150):
        self.alpha = alpha
        self.C_reg = C_reg
        self.epochs = epochs
        self.classifiers_ = {}
        self.classes_ = None
        
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        
        for cls in self.classes_:
            # One-vs-Rest target label: 1 for current class, 0 otherwise
            y_binary = np.where(y == cls, 1, 0)
            
            clf = BinaryLogisticRegression(alpha=self.alpha, C_reg=self.C_reg, epochs=self.epochs)
            clf.fit(X, y_binary)
            self.classifiers_[cls] = clf
            
        return self
        
    def predict_proba(self, X):
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        prob_matrix = np.zeros((n_samples, n_classes))
        
        for idx, cls in enumerate(self.classes_):
            prob_matrix[:, idx] = self.classifiers_[cls].predict_proba(X)
            
        # Normalize probabilities across classes
        row_sums = prob_matrix.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        prob_matrix /= row_sums
        
        return prob_matrix
        
    def predict(self, X):
        probs = self.predict_proba(X)
        best_class_indices = np.argmax(probs, axis=1)
        return self.classes_[best_class_indices]


# ==========================================
# 4. Custom Decision Tree & Random Forest
# ==========================================

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # Only present for leaf nodes

    def is_leaf(self):
        return self.value is not None


class CustomDecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.classes_ = None
        
    def _gini(self, y):
        n = len(y)
        if n == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        return 1.0 - np.sum((counts / n) ** 2)
        
    def _best_split(self, X, y, feature_indices):
        best_gain = -1.0
        split_idx, split_thresh = None, None
        
        n_samples = X.shape[0]
        current_gini = self._gini(y)
        
        for feat in feature_indices:
            feat_values = X[:, feat]
            
            # Select up to 10 quantiles/values as thresholds to speed up search significantly
            if len(feat_values) > 10:
                thresholds = np.unique(np.percentile(feat_values, np.linspace(10, 90, 10)))
            else:
                thresholds = np.unique(feat_values)
                
            for thresh in thresholds:
                left_mask = feat_values <= thresh
                right_mask = ~left_mask
                
                n_left, n_right = np.sum(left_mask), np.sum(right_mask)
                if n_left == 0 or n_right == 0:
                    continue
                    
                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                
                # Weighted Gini Impurity after split
                weighted_gini = (n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right
                gain = current_gini - weighted_gini
                
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat
                    split_thresh = thresh
                    
        return split_idx, split_thresh

    def _build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        unique_classes, counts = np.unique(y, return_counts=True)
        
        # Base cases: pure node, max depth, or too few samples
        if len(unique_classes) == 1:
            return Node(value=unique_classes[0])
            
        if depth >= self.max_depth or n_samples < self.min_samples_split:
            majority_class = unique_classes[np.argmax(counts)]
            return Node(value=majority_class)
            
        # Select subset of features randomly (square root of total features for Random Forest)
        n_subfeatures = max(1, int(math.sqrt(n_features)))
        feature_indices = np.random.choice(n_features, n_subfeatures, replace=False)
        
        # Find best split
        feat_idx, threshold = self._best_split(X, y, feature_indices)
        
        if feat_idx is None:
            majority_class = unique_classes[np.argmax(counts)]
            return Node(value=majority_class)
            
        # Recurse
        left_mask = X[:, feat_idx] <= threshold
        left_node = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_node = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)
        
        return Node(feature=feat_idx, threshold=threshold, left=left_node, right=right_node)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.root = self._build_tree(X, y)
        return self
        
    def _predict_row(self, node, row):
        if node.is_leaf():
            return node.value
        if row[node.feature] <= node.threshold:
            return self._predict_row(node.left, row)
        return self._predict_row(node.right, row)
        
    def predict(self, X):
        return np.array([self._predict_row(self.root, row) for row in X])


class CustomRandomForest:
    def __init__(self, n_estimators=5, max_depth=6, min_samples_split=2):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []
        self.classes_ = None
        
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.trees = []
        
        n_samples = X.shape[0]
        
        print(f"  Training Random Forest with {self.n_estimators} trees (max_depth={self.max_depth})...")
        for i in range(self.n_estimators):
            # Bootstrap sample: sample with replacement
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[indices], y[indices]
            
            tree = CustomDecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
            print(f"    - Tree {i+1}/{self.n_estimators} trained.")
            
        return self
        
    def predict_proba(self, X):
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        class_to_idx = {cls: idx for idx, cls in enumerate(self.classes_)}
        
        # Accumulate votes from all trees
        votes = np.zeros((n_samples, n_classes))
        
        for tree in self.trees:
            preds = tree.predict(X)
            for doc_idx, pred in enumerate(preds):
                cls_idx = class_to_idx[pred]
                votes[doc_idx, cls_idx] += 1
                
        # Normalize to probability
        return votes / self.n_estimators
        
    def predict(self, X):
        probs = self.predict_proba(X)
        best_idx = np.argmax(probs, axis=1)
        return self.classes_[best_idx]
