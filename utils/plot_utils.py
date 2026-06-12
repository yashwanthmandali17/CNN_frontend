import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

P = {
    "primary":   "#a855f7",
    "secondary": "#22d3ee",
    "accent":    "#f59e0b",
    "success":   "#10b981",
    "danger":    "#ef4444",
    "bg":        "#0f172a",
    "card":      "#1e293b",
    "text":      "#e2e8f0",
    "muted":     "#64748b",
}

def _base(title="", h=400):
    return dict(
        title=dict(text=title, font=dict(color=P["text"], size=16)),
        paper_bgcolor=P["card"], plot_bgcolor=P["card"],
        font=dict(color=P["text"]),
        margin=dict(l=40, r=20, t=50, b=40),
        height=h,
        xaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
        yaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
    )


# ── Training history ──────────────────────────────────────────────────────────
def plot_history(history: dict):
    epochs = list(range(1, len(history["loss"]) + 1))
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Loss", "Accuracy"])

    for col, (train_key, val_key, label) in enumerate(
        [("loss", "val_loss", "Loss"), ("accuracy", "val_accuracy", "Accuracy")], 1
    ):
        fig.add_trace(go.Scatter(x=epochs, y=history[train_key],
                                 name=f"Train {label}",
                                 line=dict(color=P["primary"], width=2)), row=1, col=col)
        fig.add_trace(go.Scatter(x=epochs, y=history[val_key],
                                 name=f"Val {label}",
                                 line=dict(color=P["secondary"], width=2, dash="dash")), row=1, col=col)

    layout = _base("Training History", h=360)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="#334155", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#334155", zerolinecolor="#334155")
    return fig


# ── Confusion matrix ──────────────────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray, class_names):
    # Normalise rows to percentage
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig = go.Figure(go.Heatmap(
        z=cm_norm,
        x=class_names, y=class_names,
        colorscale=[[0, P["card"]], [0.5, "#4c1d95"], [1, P["primary"]]],
        text=cm, texttemplate="%{text}",
        showscale=True,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{text}<br>Rate: %{z:.1f}%<extra></extra>",
    ))
    layout = _base("Confusion Matrix  (row-normalised %)", h=480)
    layout["xaxis"]["title"] = "Predicted"
    layout["yaxis"]["title"] = "Actual"
    fig.update_layout(**layout)
    return fig


# ── Per-class metrics bar chart ───────────────────────────────────────────────
def plot_class_metrics(report: dict, class_names):
    rows = []
    for cls in class_names:
        d = report.get(cls, {})
        rows.append({"Class": cls,
                     "Precision": d.get("precision", 0),
                     "Recall":    d.get("recall", 0),
                     "F1-Score":  d.get("f1-score", 0)})
    df = pd.DataFrame(rows)

    fig = go.Figure()
    colors = [P["primary"], P["secondary"], P["accent"]]
    for metric, color in zip(["Precision", "Recall", "F1-Score"], colors):
        fig.add_trace(go.Bar(name=metric, x=df["Class"], y=df[metric],
                             marker_color=color))

    layout = _base("Per-Class Metrics", h=380)
    layout["barmode"] = "group"
    layout["xaxis"]["title"] = "Digit Class"
    layout["yaxis"]["title"] = "Score"
    layout["yaxis"]["range"] = [0, 1.05]
    fig.update_layout(**layout)
    return fig


# ── Sample images grid ────────────────────────────────────────────────────────
def plot_sample_grid(X, y, n=40):
    """Show n random sample images as a matplotlib figure."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    idx = np.random.choice(len(X), n, replace=False)
    cols = 10
    rows = n // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 1.5))
    fig.patch.set_facecolor("#0f172a")
    for ax, i in zip(axes.flatten(), idx):
        ax.imshow(X[i].squeeze(), cmap="gray")
        ax.set_title(str(y[i]), color="#a855f7", fontsize=9, pad=2)
        ax.axis("off")
    plt.tight_layout(pad=0.4)
    return fig


# ── Prediction probability bar ────────────────────────────────────────────────
def plot_prediction_bar(probs: np.ndarray, class_names):
    colors = [P["danger"] if i != int(np.argmax(probs)) else P["success"]
              for i in range(len(probs))]
    fig = go.Figure(go.Bar(
        x=class_names, y=probs * 100,
        marker_color=colors,
        text=[f"{p*100:.1f}%" for p in probs],
        textposition="outside",
    ))
    layout = _base("Prediction Confidence", h=320)
    layout["xaxis"]["title"] = "Digit"
    layout["yaxis"]["title"] = "Confidence %"
    layout["yaxis"]["range"] = [0, 110]
    fig.update_layout(**layout)
    return fig


# ── Misclassified examples ────────────────────────────────────────────────────
def plot_misclassified(X_test, y_true, y_pred, n=20):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    wrong = np.where(y_true != y_pred)[0]
    idx   = wrong[:n]
    cols  = 10
    rows  = max(1, (len(idx) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 1.6))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flatten():
        ax.axis("off")
    for ax, i in zip(axes.flatten(), idx):
        ax.imshow(X_test[i].squeeze(), cmap="gray")
        ax.set_title(f"T:{y_true[i]} P:{y_pred[i]}",
                     color="#ef4444", fontsize=8, pad=2)
        ax.axis("off")
    plt.tight_layout(pad=0.4)
    return fig


# ── Conv filter visualisation ─────────────────────────────────────────────────
def plot_conv_filters(model):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    # Find first Conv2D layer
    conv_layer = next(
        (l for l in model.layers if "conv2d" in l.name.lower()), None
    )
    if conv_layer is None:
        return None

    weights = conv_layer.get_weights()[0]  # (kH, kW, in_ch, out_ch)
    n_filters = min(weights.shape[-1], 32)
    cols = 8
    rows = (n_filters + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 1.8))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flatten():
        ax.axis("off")
    for i, ax in enumerate(axes.flatten()[:n_filters]):
        f = weights[:, :, 0, i]
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)
        ax.imshow(f, cmap="viridis")
        ax.set_title(f"F{i}", color="#94a3b8", fontsize=7, pad=1)
        ax.axis("off")
    plt.tight_layout(pad=0.3)
    return fig


# ── Feature maps (activation maps) ───────────────────────────────────────────
def plot_feature_maps(model, sample_img: np.ndarray):
    """
    sample_img: shape (1, 28, 28, 1)
    Returns a matplotlib figure of the first conv block's activations.
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    try:
        import keras as _k
    except ImportError:
        from tensorflow import keras as _k

    conv_layers = [l for l in model.layers if "conv2d" in l.name.lower()]
    if not conv_layers:
        return None

    activation_model = _k.Model(
        inputs=model.input,
        outputs=conv_layers[0].output
    )
    activations = activation_model.predict(sample_img, verbose=0)  # (1,H,W,filters)

    n = min(activations.shape[-1], 16)
    cols = 8
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 1.8))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flatten():
        ax.axis("off")
    for i, ax in enumerate(axes.flatten()[:n]):
        ax.imshow(activations[0, :, :, i], cmap="inferno")
        ax.set_title(f"Ch{i}", color="#94a3b8", fontsize=7, pad=1)
        ax.axis("off")
    plt.tight_layout(pad=0.3)
    return fig
