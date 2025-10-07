"""
Evasion-Based Adversarial Attacks on Machine Learning Models 
for Network Intrusion Detection in IIoT Systems

This implementation evaluates the robustness of ML-based intrusion detection
systems against adversarial attacks using the NSL-KDD dataset.

"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_curve, auc, confusion_matrix)
import tensorflow as tf
from lime.lime_tabular import LimeTabularExplainer
import time
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Configuration parameters
CONFIG = {
    'test_size': 0.3,
    'train_subset_size': 0.1,
    'epsilon': 0.3,  # Standard epsilon for bounded perturbations
    'pgd_alpha': 0.01,
    'pgd_iterations': 40,
    'hsj_max_queries': 100,
    'num_test_samples': 100,  # Increased for statistical significance
    'top_features_ratio': 0.2,
    'random_seed': RANDOM_SEED
}


class NSLKDDDataLoader:
    """Handler for loading and preprocessing NSL-KDD dataset."""
    
    COLUMN_NAMES = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 
        'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
        'dst_host_serror_rate', 'dst_host_srv_serror_rate', 
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate',
        'class', 'difficulty_level'
    ]
    
    @staticmethod
    def load_and_preprocess(filepath, test_size=0.3, random_state=42):
        """
        Load and preprocess NSL-KDD dataset.
        
        Args:
            filepath: Path to the training data file
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test, feature_names, scaler)
        """
        logger.info(f"Loading dataset from {filepath}")
        
        # Load data
        data = pd.read_csv(filepath, header=None)
        data.columns = NSLKDDDataLoader.COLUMN_NAMES
        
        # One-hot encode categorical features
        categorical_cols = ['protocol_type', 'service', 'flag']
        data = pd.get_dummies(data, columns=categorical_cols)
        
        # Binary classification: normal vs. attack
        data['class'] = (data['class'] != 'normal').astype(int)
        
        # Drop difficulty level (not a feature)
        if 'difficulty_level' in data.columns:
            data = data.drop('difficulty_level', axis=1)
        
        # Separate features and labels
        X = data.drop('class', axis=1)
        y = data['class']
        
        feature_names = X.columns.tolist()
        
        # Normalize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Dataset loaded: {len(X_train)} training samples, {len(X_test)} test samples")
        logger.info(f"Attack ratio - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test, feature_names, scaler


class AdversarialAttacks:
    """Implementation of various adversarial attack methods."""
    
    @staticmethod
    def fgsm_attack(model, X, y, epsilon=0.3, feature_mask=None):
        """
        Fast Gradient Sign Method (FGSM) attack.
        
        Args:
            model: TensorFlow model
            X: Input samples
            y: True labels
            epsilon: Perturbation magnitude
            feature_mask: Boolean mask for important features
            
        Returns:
            Adversarial examples
        """
        X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
        y_tensor = tf.convert_to_tensor(y.reshape(-1, 1), dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            tape.watch(X_tensor)
            predictions = model(X_tensor, training=False)
            loss = tf.keras.losses.binary_crossentropy(y_tensor, predictions)
        
        gradients = tape.gradient(loss, X_tensor)
        signed_grad = tf.sign(gradients)
        
        if feature_mask is not None:
            mask_tensor = tf.convert_to_tensor(feature_mask, dtype=tf.float32)
            signed_grad = signed_grad * mask_tensor
        
        perturbation = epsilon * signed_grad
        X_adv = X_tensor + perturbation
        
        return X_adv.numpy()
    
    @staticmethod
    def pgd_attack(model, X, y, epsilon=0.3, alpha=0.01, num_iter=40, feature_mask=None):
        """
        Projected Gradient Descent (PGD) attack.
        
        Args:
            model: TensorFlow model
            X: Input samples
            y: True labels
            epsilon: Maximum perturbation bound
            alpha: Step size
            num_iter: Number of iterations
            feature_mask: Boolean mask for important features
            
        Returns:
            Adversarial examples
        """
        X_tensor = tf.Variable(X, dtype=tf.float32)
        y_tensor = tf.convert_to_tensor(y.reshape(-1, 1), dtype=tf.float32)
        X_orig = tf.constant(X, dtype=tf.float32)
        
        for i in range(num_iter):
            with tf.GradientTape() as tape:
                predictions = model(X_tensor, training=False)
                loss = tf.keras.losses.binary_crossentropy(y_tensor, predictions)
            
            gradients = tape.gradient(loss, X_tensor)
            
            if feature_mask is not None:
                mask_tensor = tf.convert_to_tensor(feature_mask, dtype=tf.float32)
                gradients = gradients * mask_tensor
            
            perturbation = alpha * tf.sign(gradients)
            X_tensor.assign_add(perturbation)
            
            # Project back to epsilon ball
            delta = X_tensor - X_orig
            delta = tf.clip_by_value(delta, -epsilon, epsilon)
            X_tensor.assign(X_orig + delta)
        
        return X_tensor.numpy()
    
    @staticmethod
    def boundary_attack(model, X, epsilon=0.3, feature_mask=None):
        """
        Boundary attack (decision-based black-box).
        
        Args:
            model: Sklearn model with predict method
            X: Input samples
            epsilon: Perturbation magnitude
            feature_mask: Boolean mask for important features
            
        Returns:
            Adversarial examples
        """
        perturbation = np.random.randn(*X.shape) * epsilon
        
        if feature_mask is not None:
            perturbation = perturbation * feature_mask
        
        X_adv = X + perturbation
        return X_adv
    
    @staticmethod
    def hopskipjump_attack(model, X, epsilon=0.3, max_queries=100, feature_mask=None):
        """
        HopSkipJump attack (decision-based black-box).
        
        Args:
            model: Sklearn model with predict method
            X: Input samples
            epsilon: Perturbation magnitude
            max_queries: Maximum number of queries
            feature_mask: Boolean mask for important features
            
        Returns:
            Adversarial examples
        """
        X_adv = X.copy()
        original_pred = model.predict(X)
        
        for query in range(max_queries):
            perturbation = np.random.randn(*X.shape) * epsilon
            
            if feature_mask is not None:
                perturbation = perturbation * feature_mask
            
            X_candidate = X + perturbation
            new_pred = model.predict(X_candidate)
            
            # Accept if prediction changes
            changed = (new_pred != original_pred)
            X_adv[changed] = X_candidate[changed]
            
            if changed.all():
                break
        
        return X_adv


class ModelEvaluator:
    """Evaluation framework for ML models under adversarial attacks."""
    
    def __init__(self, models, feature_names):
        """
        Initialize evaluator.
        
        Args:
            models: Dictionary of model name to sklearn model
            feature_names: List of feature names
        """
        self.models = models
        self.feature_names = feature_names
        self.results = {}
        
    def train_models(self, X_train, y_train):
        """Train all models."""
        logger.info("Training models...")
        
        for name, model in self.models.items():
            start_time = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - start_time
            logger.info(f"{name} trained in {train_time:.2f}s")
    
    def evaluate_clean(self, X_test, y_test):
        """Evaluate models on clean data."""
        logger.info("Evaluating on clean data...")
        
        clean_results = {}
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            
            clean_results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0)
            }
            
        self.results['clean'] = clean_results
        return clean_results
    
    def evaluate_adversarial(self, X_test, y_test, attack_name, X_adv):
        """Evaluate models on adversarial examples."""
        adv_results = {}
        
        for name, model in self.models.items():
            y_pred = model.predict(X_adv)
            
            adv_results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0)
            }
        
        if attack_name not in self.results:
            self.results[attack_name] = {}
        self.results[attack_name] = adv_results
        
        return adv_results
    
    def generate_saliency_maps(self, X_train, X_test, num_samples=10):
        """Generate saliency maps using LIME."""
        logger.info("Generating saliency maps with LIME...")
        
        explainer = LimeTabularExplainer(
            X_train, 
            feature_names=self.feature_names,
            class_names=['Normal', 'Attack'],
            mode='classification',
            random_state=CONFIG['random_seed']
        )
        
        saliency_maps = {}
        for name, model in self.models.items():
            maps = []
            for i in range(min(num_samples, len(X_test))):
                exp = explainer.explain_instance(
                    X_test[i], 
                    model.predict_proba if hasattr(model, 'predict_proba') else lambda x: np.column_stack([1-model.predict(x), model.predict(x)]),
                    num_features=len(self.feature_names)
                )
                maps.append(exp.as_list())
            saliency_maps[name] = maps
            
        return saliency_maps
    
    def create_feature_mask(self, saliency_map, top_ratio=0.2):
        """Create feature importance mask from saliency map."""
        feature_importance = np.zeros(len(self.feature_names))
        
        for feature_name, importance in saliency_map:
            # Find feature index
            for idx, fname in enumerate(self.feature_names):
                if fname in feature_name:
                    feature_importance[idx] = abs(importance)
                    break
        
        # Select top features
        num_top = max(1, int(len(feature_importance) * top_ratio))
        top_indices = np.argsort(feature_importance)[-num_top:]
        
        mask = np.zeros(len(feature_importance), dtype=bool)
        mask[top_indices] = True
        
        return mask
    
    def print_results_table(self):
        """Print formatted results table."""
        print("\n" + "="*80)
        print("EVALUATION RESULTS")
        print("="*80)
        
        for scenario, models_results in self.results.items():
            print(f"\n{scenario.upper()} DATA:")
            print("-"*80)
            print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
            print("-"*80)
            
            for model_name, metrics in models_results.items():
                print(f"{model_name:<25} {metrics['accuracy']:<12.4f} "
                      f"{metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
                      f"{metrics['f1']:<12.4f}")


class VisualizationManager:
    """Handle all visualization tasks."""
    
    @staticmethod
    def plot_metrics_comparison(results, save_path=None):
        """Plot comparison of metrics across scenarios."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            
            scenarios = list(results.keys())
            models = list(results[scenarios[0]].keys())
            
            x = np.arange(len(models))
            width = 0.15
            
            for i, scenario in enumerate(scenarios):
                values = [results[scenario][model][metric] for model in models]
                offset = (i - len(scenarios)/2) * width
                ax.bar(x + offset, values, width, label=scenario.capitalize(), alpha=0.8)
            
            ax.set_xlabel('Model', fontsize=11)
            ax.set_ylabel(metric.capitalize(), fontsize=11)
            ax.set_title(f'{metric.capitalize()} Comparison', fontsize=12, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([m.replace(' ', '\n') for m in models], fontsize=9)
            ax.legend(fontsize=9)
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_attack_effectiveness(results, save_path=None):
        """Plot attack effectiveness (accuracy drop)."""
        models = list(results['clean'].keys())
        attacks = [k for k in results.keys() if k != 'clean']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(models))
        width = 0.15
        
        clean_acc = [results['clean'][m]['accuracy'] for m in models]
        ax.bar(x - len(attacks) * width / 2, clean_acc, width, 
               label='Clean', color='green', alpha=0.8)
        
        for i, attack in enumerate(attacks):
            attack_acc = [results[attack][m]['accuracy'] for m in models]
            offset = (i - len(attacks)/2 + 0.5) * width
            ax.bar(x + offset, attack_acc, width, 
                   label=attack.capitalize(), alpha=0.7)
        
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Model Performance Under Different Attacks', 
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_roc_curves(models, X_test, y_test, save_path=None):
        """Plot ROC curves for all models."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for name, model in models.items():
            if hasattr(model, 'predict_proba'):
                y_score = model.predict_proba(X_test)[:, 1]
            else:
                y_score = model.decision_function(X_test)
            
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves - Clean Data', fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def create_tensorflow_surrogate(X_train, y_train, input_dim):
    """Create TensorFlow surrogate model for gradient-based attacks."""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_dim=input_dim),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    model.fit(X_train, y_train, epochs=10, batch_size=64, 
              validation_split=0.2, verbose=0)
    
    return model


def main():
    """Main execution function."""
    
    # 1. Load and preprocess data
    X_train, X_test, y_train, y_test, feature_names, scaler = NSLKDDDataLoader.load_and_preprocess(
        'nsl-kdd/KDDTrain+.txt',
        test_size=CONFIG['test_size'],
        random_state=CONFIG['random_seed']
    )
    
    # Limit test set for computational efficiency
    X_test = X_test[:CONFIG['num_test_samples']]
    y_test = y_test[:CONFIG['num_test_samples']]
    
    # 2. Initialize models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=CONFIG['random_seed']),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=CONFIG['random_seed']),
        'Multi-Layer Perceptron': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=CONFIG['random_seed'])
    }
    
    # 3. Train and evaluate models
    evaluator = ModelEvaluator(models, feature_names)
    evaluator.train_models(X_train, y_train)
    evaluator.evaluate_clean(X_test, y_test)
    
    # 4. Generate saliency maps
    saliency_maps = evaluator.generate_saliency_maps(X_train, X_test, num_samples=10)
    
    # 5. Create TensorFlow surrogate for gradient-based attacks
    tf_surrogate = create_tensorflow_surrogate(X_train, y_train, X_train.shape[1])
    
    # 6. Perform adversarial attacks
    attacks_config = {
        'FGSM': lambda X, y, mask: AdversarialAttacks.fgsm_attack(
            tf_surrogate, X, y, epsilon=CONFIG['epsilon'], feature_mask=mask
        ),
        'PGD': lambda X, y, mask: AdversarialAttacks.pgd_attack(
            tf_surrogate, X, y, epsilon=CONFIG['epsilon'], 
            alpha=CONFIG['pgd_alpha'], num_iter=CONFIG['pgd_iterations'], 
            feature_mask=mask
        ),
        'Boundary': lambda X, y, mask: AdversarialAttacks.boundary_attack(
            models['Random Forest'], X, epsilon=CONFIG['epsilon'], feature_mask=mask
        ),
        'HopSkipJump': lambda X, y, mask: AdversarialAttacks.hopskipjump_attack(
            models['Random Forest'], X, epsilon=CONFIG['epsilon'], 
            max_queries=CONFIG['hsj_max_queries'], feature_mask=mask
        )
    }
    
    logger.info("Performing adversarial attacks...")
    for attack_name, attack_func in attacks_config.items():
        logger.info(f"Executing {attack_name} attack...")
        
        # Use saliency from Random Forest as representative
        feature_mask = evaluator.create_feature_mask(
            saliency_maps['Random Forest'][0], 
            top_ratio=CONFIG['top_features_ratio']
        )
        
        X_adv = attack_func(X_test, y_test.values, feature_mask)
        evaluator.evaluate_adversarial(X_test, y_test, attack_name, X_adv)
    
    # 7. Display results
    evaluator.print_results_table()
    
    # 8. Generate visualizations
    viz = VisualizationManager()
    viz.plot_metrics_comparison(evaluator.results, save_path='results_comparison.png')
    viz.plot_attack_effectiveness(evaluator.results, save_path='attack_effectiveness.png')
    viz.plot_roc_curves(models, X_test, y_test, save_path='roc_curves.png')
    
    logger.info("Evaluation complete!")
    
    return evaluator.results


if __name__ == "__main__":
    results = main()