"""
Training pipeline — single model, multi-model comparative, and k-fold CV.
Author: Kartik
"""

import os
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger,
)
from sklearn.model_selection import StratifiedKFold

import config
from models import get_model, compile_model


def set_seeds(seed=config.RANDOM_SEED):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set to {seed}")


def _safe_name(model_name):
    return model_name.replace(" ", "_").replace("(", "").replace(")", "")


def get_callbacks(model_name):
    sn = _safe_name(model_name)
    return [
        EarlyStopping(monitor="val_loss", patience=config.EARLY_STOPPING_PATIENCE,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=config.REDUCE_LR_FACTOR,
                          patience=config.REDUCE_LR_PATIENCE,
                          min_lr=config.MIN_LR, verbose=1),
        ModelCheckpoint(os.path.join(config.MODELS_DIR, f"{sn}_best.keras"),
                        monitor="val_loss", save_best_only=True, verbose=0),
        CSVLogger(os.path.join(config.RESULTS_DIR, f"{sn}_training_log.csv")),
    ]


def train_model(model_name, X_train, y_train, X_val, y_val,
                vocab_size=config.MAX_VOCAB_SIZE):
    print(f"\n{'='*60}\nTRAINING: {model_name}\n{'='*60}")

    model = compile_model(get_model(model_name, vocab_size=vocab_size))
    model.summary()

    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=get_callbacks(model_name),
        verbose=1,
    )
    elapsed = time.time() - t0

    print(f"\nDone in {elapsed:.1f}s  |  "
          f"best val_loss={min(history.history['val_loss']):.4f}  "
          f"best val_acc={max(history.history['val_accuracy']):.4f}")

    return model, history, elapsed


def train_all_models(X_train, y_train, X_val, y_val,
                     vocab_size=config.MAX_VOCAB_SIZE, model_names=None):
    """Train every model, return dict of {name: {model, history, train_time}}."""
    if model_names is None:
        model_names = config.MODEL_NAMES

    results = {}
    for i, name in enumerate(model_names, 1):
        print(f"\n[{i}/{len(model_names)}] {name}")
        model, history, t = train_model(name, X_train, y_train, X_val, y_val,
                                        vocab_size)
        results[name] = {"model": model, "history": history, "train_time": t}
        # NOTE: we intentionally do NOT call clear_session() here because
        # that would invalidate the model objects we just stored.

    _save_training_summary(results)
    return results


def _save_training_summary(results):
    summary = {}
    for name, r in results.items():
        h = r["history"].history
        summary[name] = {
            "train_time_s": round(r["train_time"], 2),
            "epochs_trained": len(h["loss"]),
            "best_val_loss": round(min(h["val_loss"]), 4),
            "best_val_acc": round(max(h["val_accuracy"]), 4),
            "final_train_acc": round(h["accuracy"][-1], 4),
            "final_val_acc": round(h["val_accuracy"][-1], 4),
        }
    path = os.path.join(config.RESULTS_DIR, "training_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Training summary -> {path}")


def cross_validate_model(model_name, X, y, n_folds=5,
                         vocab_size=config.MAX_VOCAB_SIZE):
    """Stratified k-fold CV. Returns fold accuracies/losses + means."""
    print(f"\n{'='*60}\nCROSS-VALIDATION: {model_name} ({n_folds}-fold)\n{'='*60}")

    kf = StratifiedKFold(n_splits=n_folds, shuffle=True,
                         random_state=config.RANDOM_SEED)
    accs, losses = [], []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y), 1):
        print(f"\n--- Fold {fold}/{n_folds} ---")
        model = compile_model(get_model(model_name, vocab_size=vocab_size))
        model.fit(X[tr_idx], y[tr_idx],
                  validation_data=(X[va_idx], y[va_idx]),
                  epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                  callbacks=[EarlyStopping(monitor="val_loss", patience=3,
                                           restore_best_weights=True, verbose=0)],
                  verbose=0)
        loss, acc = model.evaluate(X[va_idx], y[va_idx], verbose=0)
        accs.append(acc)
        losses.append(loss)
        print(f"  acc={acc:.4f}  loss={loss:.4f}")
        tf.keras.backend.clear_session()   # safe here; model is not reused

    res = {
        "fold_accuracies": accs, "fold_losses": losses,
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "mean_loss": float(np.mean(losses)),
    }
    print(f"\nMean accuracy: {res['mean_accuracy']:.4f} "
          f"(+/- {res['std_accuracy']:.4f})")
    return res


if __name__ == "__main__":
    set_seeds()
    print("Training module ready.")
